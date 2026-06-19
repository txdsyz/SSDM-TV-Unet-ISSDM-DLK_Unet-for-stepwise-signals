import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import matplotlib.pyplot as plt
from collections import Counter
from collections import defaultdict
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from diffusion import DiffusionUNetLegacy
import random

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# Dataset
class SingleMoleculeTraceDataset(Dataset):
    def __init__(self, root_dir, selected_ids=None, transform=None):
        self.samples = []
        if selected_ids is None:
            selected_ids = list(range(1, 101))
            
        for subfolder in os.listdir(root_dir):
            if subfolder == '__pycache__':
                continue
            subfolder_path = os.path.join(root_dir, subfolder)
            if not os.path.isdir(subfolder_path):
                continue
                
            noise_free_files = [
                os.path.join(subfolder_path, f)
                for f in os.listdir(subfolder_path)
                if f.startswith('clean_sample_') and f.endswith('.csv')
            ]
            
            for noise_free_path in noise_free_files:
                try:
                    file_num = int(os.path.basename(noise_free_path).split('_')[-1].split('.')[0])
                except ValueError:
                    continue
                    
                if file_num in selected_ids:
                    noisy_path = os.path.join(subfolder_path, f'noisy_clean_sample_{file_num}.csv')
                    if os.path.exists(noisy_path):
                        noise_free_df = pd.read_csv(noise_free_path, header=None)
                        noisy_df = pd.read_csv(noisy_path, header=None)
                        noise_free_trace = torch.tensor(noise_free_df.iloc[:, 0].values, dtype=torch.float32)
                        noisy_trace = torch.tensor(noisy_df.iloc[:, 0].values, dtype=torch.float32)
                        self.samples.append((noise_free_trace, noisy_trace, noisy_path))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        noise_free, noisy, path = self.samples[idx]
        noise_free = noise_free.unsqueeze(0)  # [1, L]
        noisy = noisy.unsqueeze(0)
        return noisy, noise_free, path


# Loss function (SmoothL1 + Total Variation) - TV-UNet
def compute_loss(pred_noise_free, gt_noise_free, tv_weight=1.0):
    smooth_l1 = F.smooth_l1_loss(pred_noise_free, gt_noise_free)
    tv = torch.mean(torch.abs(pred_noise_free[:, :, 1:] - pred_noise_free[:, :, :-1]))
    return smooth_l1 + tv_weight * tv


# Inference (Single-step direct prediction of noise-free signal)
def denoise(model, noisy_tensor, device):
    model.eval()
    with torch.no_grad():
        t = torch.zeros(noisy_tensor.shape[0], dtype=torch.long, device=device)
        pred_noise_free, _ = model(noisy_tensor.to(device), t)
        return pred_noise_free.cpu()


# Transition point detection
def get_threshold_from_path(file_path):
    folder_name = os.path.basename(os.path.dirname(file_path))
    if '2-state' in folder_name.lower():
        return 0.5
    elif '3-state' in folder_name.lower():
        return [0.25, 0.75]
    elif '4-state' in folder_name.lower():
        return [0.165, 0.5, 0.83]
    else:
        return 0.5


def detect_transition_points_with_state(signal, threshold, min_state_len=10):
    transition_points = []
    transition_states = []
    
    if not isinstance(threshold, list):
        def get_state(val):
            if isinstance(val, (np.ndarray, torch.Tensor)):
                return 1 if (val > threshold).any() else 0
            else:
                return 1 if val > threshold else 0
    else:
        def get_state(val):
            state = 0
            for t in threshold:
                if isinstance(val, (np.ndarray, torch.Tensor)):
                    if (val > t).any():
                        state += 1
                else:
                    if val > t:
                        state += 1
            return state
            
    states = [get_state(val) for val in signal]
    prev_state = states[0]
    segment_start = 0
    
    for i in range(1, len(states)):
        if states[i] != prev_state:
            segment_len = i - segment_start
            if segment_len >= min_state_len:
                transition_points.append(i)
                transition_states.append(states[i])
                segment_start = i
                prev_state = states[i]
                
    return np.array(transition_points), np.array(transition_states)


def improved_transition_point_match(gt_points, pred_points, window_size=2):
    matches = []
    used_pred = set()
    
    for i, gt_pos in enumerate(gt_points):
        best_match = None
        min_distance = float('inf')
        for j, pred_pos in enumerate(pred_points):
            if j in used_pred:
                continue
            distance = abs(pred_pos - gt_pos)
            if distance <= window_size and distance < min_distance:
                min_distance = distance
                best_match = j
                
        if best_match is not None:
            matches.append((i, best_match))
            used_pred.add(best_match)
            
    return {
        'matches': [(gt_points[i], pred_points[j]) for i, j in matches],
        'unmatched_gt': [gt_points[i] for i in range(len(gt_points)) if i not in [m[0] for m in matches]],
        'unmatched_pred': [pred_points[j] for j in range(len(pred_points)) if j not in used_pred]
    }


class TransitionPointEvaluator:
    def __init__(self, tolerance=2):
        self.tolerance = tolerance
        self.all_results = []

    def evaluate_transition_points(self, gt_points, pred_points, signal_gt, signal_pred):
        match_result = improved_transition_point_match(gt_points, pred_points, self.tolerance)
        matches = match_result['matches']
        unmatched_gt = match_result['unmatched_gt']
        unmatched_pred = match_result['unmatched_pred']
        
        tp = len(matches)
        fp = len(unmatched_pred)
        fn = len(unmatched_gt)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        if matches:
            time_errors = [abs(gt_pos - pred_pos) for gt_pos, pred_pos in matches]
            avg_time_error = np.mean(time_errors)
            value_errors = [abs(signal_gt[gt_pos] - signal_pred[pred_pos]) for gt_pos, pred_pos in matches]
            avg_value_error = np.mean(value_errors)
        else:
            avg_time_error = float('inf') if len(pred_points) > 0 else 0
            avg_value_error = float('inf') if len(pred_points) > 0 else 0
            
        return {
            'precision': precision, 'recall': recall, 'f1': f1,
            'tp': tp, 'fp': fp, 'fn': fn,
            'avg_time_error': avg_time_error, 'avg_value_error': avg_value_error,
            'matches': matches, 'unmatched_gt': unmatched_gt, 'unmatched_pred': unmatched_pred
        }

    def add_sample_result(self, gt_transition_points, denoised_transition_points, gt_signal, denoised_signal):
        result = self.evaluate_transition_points(gt_transition_points, denoised_transition_points, gt_signal, denoised_signal)
        self.all_results.append(result)
        return result

    def summarize_results(self):
        if not self.all_results:
            return None
            
        precision_list = [res['precision'] for res in self.all_results]
        recall_list = [res['recall'] for res in self.all_results]
        f1_list = [res['f1'] for res in self.all_results]
        time_error_list = [res['avg_time_error'] for res in self.all_results if res['avg_time_error'] != float('inf')]
        value_error_list = [res['avg_value_error'] for res in self.all_results if res['avg_value_error'] != float('inf')]
        
        return {
            'num_samples': len(self.all_results),
            'performance': {
                'avg_precision': np.mean(precision_list),
                'avg_recall': np.mean(recall_list),
                'avg_f1': np.mean(f1_list),
                'avg_time_error': np.mean(time_error_list) if time_error_list else float('inf'),
                'std_time_error': np.std(time_error_list) if time_error_list else 0,
                'avg_value_error': np.mean(value_error_list) if value_error_list else float('inf'),
                'std_value_error': np.std(value_error_list) if value_error_list else 0,
            }
        }


# Evaluation (Returns metrics for each folder)
def evaluate_model(model, test_dataset, device):
    mse_list = []
    score_total_list = []
    evaluator = TransitionPointEvaluator(tolerance=2)
    folder_results = defaultdict(list)
    folder_mse = defaultdict(list)

    for sample_idx in range(len(test_dataset)):
        sample = test_dataset[sample_idx]
        if len(sample) == 3:
            noisy_tensor, noise_free_tensor, path = sample
        else:
            noisy_tensor, noise_free_tensor = sample
            path = None

        if noisy_tensor.dim() == 1:
            noisy_tensor_input = noisy_tensor.unsqueeze(0).unsqueeze(0).to(device)
            noise_free_tensor_input = noise_free_tensor.unsqueeze(0).unsqueeze(0).to(device)
        elif noisy_tensor.dim() == 2:
            noisy_tensor_input = noisy_tensor.unsqueeze(0).to(device)
            noise_free_tensor_input = noise_free_tensor.unsqueeze(0).to(device)
        else:
            noisy_tensor_input = noisy_tensor.to(device)
            noise_free_tensor_input = noise_free_tensor.to(device)

        try:
            denoised = denoise(model, noisy_tensor_input, device)
        except RuntimeError:
            continue

        gt_signal = noise_free_tensor_input.squeeze().cpu().numpy()
        denoised_signal = denoised.squeeze().cpu().numpy()

        threshold = get_threshold_from_path(path) if path else 0.5
        gt_transition_points, _ = detect_transition_points_with_state(gt_signal, threshold, min_state_len=10)
        denoised_transition_points, _ = detect_transition_points_with_state(denoised_signal, threshold, min_state_len=10)

        mse = np.mean((denoised_signal - gt_signal) ** 2)
        mse_list.append(mse)

        result = evaluator.add_sample_result(gt_transition_points, denoised_transition_points, gt_signal, denoised_signal)
        if path:
            folder_name = os.path.basename(os.path.dirname(path))
            folder_results[folder_name].append(result)
            folder_mse[folder_name].append(mse)

    summary = evaluator.summarize_results()

    # Calculate average metrics per folder
    folder_rows = []
    for folder, results in folder_results.items():
        if not results:
            continue
        precision = np.mean([r['precision'] for r in results])
        recall    = np.mean([r['recall'] for r in results])
        f1        = np.mean([r['f1'] for r in results])
        f1_std    = np.std([r['f1'] for r in results])
        valid_te  = [r['avg_time_error'] for r in results if r['avg_time_error'] != float('inf')]
        time_err  = np.mean(valid_te) if valid_te else float('inf')
        mse_avg   = np.mean(folder_mse[folder]) if folder_mse[folder] else float('inf')
        mse_std   = np.std(folder_mse[folder]) if folder_mse[folder] else 0.0
        score_total = np.log(max(f1 / mse_avg, 1e-8))
        
        folder_rows.append({
            'folder': folder,
            'n_samples': len(results),
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'f1_std': f1_std,
            'mse': mse_avg,
            'mse_std': mse_std,
            'avg_time_error': time_err,
            'score': score_total,
        })

    for mse in mse_list:
        f1 = summary['performance']['avg_f1'] if summary else 0
        ratio = f1 / mse
        score_total_list.append(np.log(max(ratio, 1e-8)))

    return np.mean(mse_list), np.mean(score_total_list), summary, mse_list, folder_rows


def save_folder_metrics(folder_rows, output_dir, tag="TVUNet_192"):
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(folder_rows).sort_values('folder').reset_index(drop=True)
    out_csv = os.path.join(output_dir, f"{tag}_folder_metrics.csv")
    df.to_csv(out_csv, index=False, float_format='%.6f')
    return df


# Load model for evaluation
def load_trained_model(model_path, device):
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    config = checkpoint['config']
    model = DiffusionUNetLegacy(
        name='unet', dims=1, n_in_channels=1,
        n_base_channels=config['n_base_channels'],
        n_emb_dim=256, n_enc_blocks=4, n_dec_blocks=4,
        n_groups=16, n_heads=4, actv=nn.SiLU(),
        kernel_size=3, padding=1,
        use_attention=True, skip_connection=True,
        chnnel_multiples=(1, 2, 4, 8),
        updown_rates=(1, 2, 2, 2),
        use_scale_shift_norm=True,
        device=device,
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model, config


# Training, Evaluation, and Saving
def run_final_training_and_testing(best_config):
    train_data_root = "path"  # Change this to your desired path
    test_data_root  = "path"  # Change this to your desired path
    full_train_ids = list(range(1, 1000))
    test_ids = list(range(1, 1000))

    train_dataset = SingleMoleculeTraceDataset(train_data_root, selected_ids=full_train_ids)
    test_dataset  = SingleMoleculeTraceDataset(test_data_root,  selected_ids=test_ids)

    model = DiffusionUNetLegacy(
        name='unet', dims=1, n_in_channels=1,
        n_base_channels=best_config['n_base_channels'],
        n_emb_dim=256, n_enc_blocks=4, n_dec_blocks=4,
        n_groups=16, n_heads=4, actv=nn.SiLU(),
        kernel_size=3, padding=1,
        use_attention=True, skip_connection=True,
        chnnel_multiples=(1, 2, 4, 8),
        updown_rates=(1, 2, 2, 2),
        use_scale_shift_norm=True,
        device=device,
    ).to(device)

    optimizer = torch.optim.AdamW(
        params=model.parameters(),
        lr=best_config['lr'],
        weight_decay=1e-4,
        betas=(0.9, 0.999),
        eps=1e-8
    )
    batch_size = best_config['batch_size']
    num_epochs = best_config['epochs']
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

    model.train()
    
    for epoch in range(num_epochs):
        epoch_losses = []
        for batch_idx, batch in enumerate(train_loader):
            try:
                noisy_batch, noise_free_batch, _ = batch
                if noise_free_batch.dim() == 2:
                    x_0_batch = noise_free_batch.unsqueeze(1).to(device)
                elif noise_free_batch.dim() == 3:
                    x_0_batch = noise_free_batch.to(device)
                else:
                    raise ValueError(f"Unexpected noise_free_batch dim: {noise_free_batch.shape}")
                    
                t = torch.zeros(x_0_batch.size(0), dtype=torch.long, device=device)
                
                if noisy_batch.dim() == 2:
                    noisy_batch = noisy_batch.unsqueeze(1).to(device)
                else:
                    noisy_batch = noisy_batch.to(device)
                    
                pred_noise_free, _ = model(noisy_batch, t)
                loss = compute_loss(pred_noise_free, x_0_batch)
                
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                optimizer.step()
                epoch_losses.append(loss.item())
            except Exception:
                continue
                
        scheduler.step()
        avg_epoch_loss = np.mean(epoch_losses) if epoch_losses else float('inf')
        print(f"Epoch {epoch + 1}/{num_epochs}, Average Loss: {avg_epoch_loss:.6f}")

    # Training set evaluation
    train_mse, train_score_total, train_summary, train_mse_list, train_folder_rows = evaluate_model(model, train_dataset, device)
    print("\nTraining completed.")
    print(f"Final training MSE: {train_mse:.4f}")
    
    if train_summary:
        print(f"F1: {train_summary['performance']['avg_f1']:.4f}")
        print(f"Total Score: {train_score_total:.4f}")

    # Test set evaluation
    test_mse, test_score_total, test_summary, test_mse_list, test_folder_rows = evaluate_model(model, test_dataset, device)
    print(f"Final test MSE: {test_mse:.4f}")
    
    if test_summary:
        print(f"F1: {test_summary['performance']['avg_f1']:.4f}")
        print(f"Total Score: {test_score_total:.4f}")

    # Save model
    save_dir = "path"  # Change this to your desired path
    os.makedirs(save_dir, exist_ok=True)
    model_save_path = os.path.join(save_dir, "TVUNet_192.pth")
    torch.save({'model_state_dict': model.state_dict(), 'config': best_config}, model_save_path)
    print(f"Model saved to: {model_save_path}")

    # Save folder metrics (Training and Test sets)
    result_dir = "path"  # Change this to your desired path
    save_folder_metrics(train_folder_rows, result_dir, tag="TVUNet_192_train")
    save_folder_metrics(test_folder_rows,  result_dir, tag="TVUNet_192_test")

    return model, train_mse, train_score_total, train_summary, test_mse, test_score_total, test_summary


# Main entry point: Train 192-channel TV-UNet
if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    best_config = {
        'n_base_channels': 192,
        'lr': 0.0001,
        'batch_size': 16,
        'epochs': 100,
    }

    run_final_training_and_testing(best_config)
    print("\nAll tasks finished!")
