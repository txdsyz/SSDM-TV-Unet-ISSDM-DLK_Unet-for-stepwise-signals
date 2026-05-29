Here is the
cleaned - up, fully
refactored
version
of
your
script.

I
have
removed
the
broad
`
try...except` blocks and debug `print` statements to make the flow much cleaner.All paths have been abstracted into variables for you to easily edit, every comment and string has been translated to clear English, and all terminology has been updated to use "transition point" instead of "change point".

```python
import os
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import matplotlib.pyplot as plt
from collections import Counter, defaultdict
import glob
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
import random

from util import (
    print_model_parameters,
    gp_sampler,
    get_torch_size_string,
    plot_1xN_torch_traj_tensor,
    periodic_step,
    plot_ddpm_1d_result,
)
from diffusion import (
    get_ddpm_constants,
    plot_ddpm_constants,
    DiffusionUNetLegacy,
    forward_sample,
    eval_ddpm_1d,
)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(42)

# DDPM Constants
dc = get_ddpm_constants(
    schedule_name='cosine',
    T=1000,
    np_type=np.float32,
)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")


class SingleMoleculeTraceDataset(Dataset):
    def __init__(self, root_dir, selected_ids=None):
        self.samples = []  # Each sample is a tuple: (clean_trace, noisy_trace, path)

        if selected_ids is None:
            selected_ids = list(range(1, 101))  # Select file IDs

        all_subfolders = [f for f in os.listdir(root_dir) if
                          os.path.isdir(os.path.join(root_dir, f)) and f != '__pycache__']
        print(f"Found {len(all_subfolders)} valid subfolders in total.")

        total_expected = 0
        total_found = 0

        for subfolder in os.listdir(root_dir):
            if subfolder == '__pycache__':
                continue

            subfolder_path = os.path.join(root_dir, subfolder)
            if not os.path.isdir(subfolder_path):
                continue

            print(f"Processing folder: {subfolder}")

            # Only process clean_sample_[number].csv format
            clean_files = [
                os.path.join(subfolder_path, f)
                for f in os.listdir(subfolder_path)
                if f.startswith('clean_sample_') and f.endswith('.csv')
            ]

            for clean_path in clean_files:
                file_num_str = os.path.basename(clean_path).split('_')[-1].split('.')[0]

                if file_num_str.isdigit():
                    file_num = int(file_num_str)

                    if file_num in selected_ids:
                        total_expected += 1

                        noisy_path = os.path.join(subfolder_path, f'noisy_clean_sample_{file_num}.csv')
                        if os.path.exists(noisy_path):
                            clean_df = pd.read_csv(clean_path, header=None)
                            noisy_df = pd.read_csv(noisy_path, header=None)

                            # Maintain 1D data format
                            clean_trace = torch.tensor(clean_df.iloc[:, 0].values, dtype=torch.float32)
                            noisy_trace = torch.tensor(noisy_df.iloc[:, 0].values, dtype=torch.float32)

                            self.samples.append((clean_trace, noisy_trace, noisy_path))
                            total_found += 1
                        else:
                            print(f" Missing: {noisy_path} (file not found)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        clean, noisy, path = self.samples[idx]
        clean = clean.unsqueeze(0)  # Add channel dimension, becomes [1, L]
        noisy = noisy.unsqueeze(0)
        return noisy, clean, path


# Enhanced Loss Function
def compute_enhanced_loss(noise_pred, noise, x_0_batch, amp_factor, edge_factor):
    # Base MSE loss (Smooth L1 Loss)
    mse_loss = F.smooth_l1_loss(noise_pred, noise, reduction='none')

    # Amplitude weight
    amp_weights = 1.0 + amp_factor * torch.abs(noise)

    # Edge weight
    grad_x = torch.abs(torch.diff(x_0_batch, dim=2, append=x_0_batch[:, :, -1:]))  # First-order difference
    grad2_x = torch.abs(torch.diff(grad_x, dim=2, append=grad_x[:, :, -1:]))  # Second-order difference

    # Use a 1D convolution to implement a moving average of size 3
    conv = torch.nn.Conv1d(in_channels=1, out_channels=1, kernel_size=3, padding=1, bias=False).to(x_0_batch.device)
    conv.weight.data.fill_(1.0 / 3.0)
    conv.requires_grad_(False)

    conv_grad = conv(grad_x + 0.5 * grad2_x)

    # Create the final edge weight map
    edge_weights = 1.0 + edge_factor * conv_grad
    total_weights = amp_weights * edge_weights

    weighted_loss = (total_weights * mse_loss).mean()

    return weighted_loss


# Timestep sampling: Focus more on early timesteps during training
def sample_timesteps(batch_size, device, strategy='importance'):
    if strategy == 'importance':
        probs = np.exp(-np.linspace(0, 3, dc['T']))
        probs = probs / probs.sum()
        steps = np.random.choice(dc['T'], size=batch_size, p=probs)
        return torch.tensor(steps, device=device).long()
    else:
        # Standard uniform sampling
        return torch.randint(0, dc['T'], (batch_size,), device=device).long()


# DDPM Function (Denoising process, inference stage)
def multi_step_denoise(model, dc, noisy_tensor, device, num_steps=1000):
    model.eval()
    with torch.no_grad():
        x_t = noisy_tensor.to(device)

        timesteps_num = int(dc['timesteps'][0]) if isinstance(dc['timesteps'], (np.ndarray, list)) else int(
            dc['timesteps'])
        timesteps = torch.linspace(timesteps_num - 1, 0, num_steps).long().to(device)

        for t in timesteps:
            step_batch = torch.tensor([t], dtype=torch.long, device=device)
            pred_noise, _ = model(x_t, step_batch)

            # DDPM Theoretical formula:
            alpha_t = torch.tensor(dc['alphas'][t], dtype=torch.float32, device=device)
            alpha_bar_t = torch.tensor(dc['alphas_bar'][t], dtype=torch.float32, device=device)

            x0_pred = (x_t - (1 - alpha_bar_t).sqrt() * pred_noise) / alpha_bar_t.sqrt()

            if t > 0:
                noise = torch.randn_like(x_t)
                x_t = alpha_t.sqrt() * x0_pred + (1 - alpha_t).sqrt() * noise
            else:
                x_t = x0_pred

        return x_t.cpu()

    # Standard DDPM sampling (for comparison test)


def multi_step_denoise_standard(model, dc, noisy_tensor, device, num_steps=1000):
    model.eval()
    with torch.no_grad():
        x_t = noisy_tensor.to(device)

        timesteps_num = int(dc['timesteps'][0]) if isinstance(dc['timesteps'], (np.ndarray, list)) else int(
            dc['timesteps'])
        timesteps = torch.linspace(timesteps_num - 1, 0, num_steps).long().to(device)

        for t in timesteps:
            step_batch = torch.tensor([t], dtype=torch.long, device=device)
            pred_noise, _ = model(x_t, step_batch)

            alpha_t = torch.tensor(dc['alphas'][t], dtype=torch.float32, device=device)
            alpha_bar_t = torch.tensor(dc['alphas_bar'][t], dtype=torch.float32, device=device)
            beta_t = torch.tensor(dc['betas'][t], dtype=torch.float32, device=device)

            # Standard DDPM ancestral sampling (Ho et al. 2020)
            mean = (1.0 / alpha_t.sqrt()) * (x_t - (beta_t / (1 - alpha_bar_t).sqrt()) * pred_noise)

            if t > 0:
                noise = torch.randn_like(x_t)
                x_t = mean + beta_t.sqrt() * noise
            else:
                x_t = mean

        return x_t.cpu()


# Determine threshold for transition point identification
def get_threshold_from_path(file_path):
    folder_name = os.path.basename(os.path.dirname(file_path))

    if '2-state' in folder_name.lower():
        return 0.5
    elif '3-state' in folder_name.lower():
        return [0.25, 0.75]
    elif '4-state' in folder_name.lower():
        return [0.165, 0.5, 0.83]
    else:
        print(f"Warning: Cannot determine state from folder name '{folder_name}', using default threshold 0.5")
        return 0.5


# Transition Point Detection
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


# Transition Point Matching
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
        'unmatched_gt': [gt_points[i] for i in range(len(gt_points))
                         if i not in [m[0] for m in matches]],
        'unmatched_pred': [pred_points[j] for j in range(len(pred_points))
                           if j not in used_pred]
    }


class TransitionPointEvaluator:
    def __init__(self, tolerance=2):
        self.tolerance = tolerance
        self.all_results = []

    def evaluate_transition_points(self, gt_points, pred_points, signal_gt, signal_pred):
        """Evaluate transition point detection performance"""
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
            value_errors = [abs(signal_gt[gt_pos] - signal_pred[pred_pos])
                            for gt_pos, pred_pos in matches]
            avg_value_error = np.mean(value_errors)
        else:
            avg_time_error = float('inf') if len(pred_points) > 0 else 0
            avg_value_error = float('inf') if len(pred_points) > 0 else 0

        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'avg_time_error': avg_time_error,
            'avg_value_error': avg_value_error,
            'matches': matches,
            'unmatched_gt': unmatched_gt,
            'unmatched_pred': unmatched_pred
        }

    def add_sample_result(self, gt_transition_points, denoised_transition_points,
                          gt_signal, denoised_signal):
        """Evaluation result for a single sample"""
        result = self.evaluate_transition_points(gt_transition_points, denoised_transition_points,
                                                 gt_signal, denoised_signal)
        self.all_results.append(result)
        return result

    def summarize_results(self):
        """Summarize evaluation results for all samples"""
        if not self.all_results:
            return None

        total_tp = sum(res['tp'] for res in self.all_results)
        total_fp = sum(res['fp'] for res in self.all_results)
        total_fn = sum(res['fn'] for res in self.all_results)

        precision_list = [res['precision'] for res in self.all_results]
        recall_list = [res['recall'] for res in self.all_results]
        f1_list = [res['f1'] for res in self.all_results]

        time_error_list = [res['avg_time_error'] for res in self.all_results
                           if res['avg_time_error'] != float('inf')]
        value_error_list = [res['avg_value_error'] for res in self.all_results
                            if res['avg_value_error'] != float('inf')]

        return {
            'num_samples': len(self.all_results),
            'total_tp': total_tp,
            'total_fp': total_fp,
            'total_fn': total_fn,
            'performance': {
                'avg_precision': np.mean(precision_list),
                'avg_recall': np.mean(recall_list),
                'avg_f1': np.mean(f1_list),
                'avg_time_error': np.mean(time_error_list) if time_error_list else float('inf'),
                'std_time_error': np.std(time_error_list) if time_error_list else 0,
                'avg_value_error': np.mean(value_error_list) if value_error_list else float('inf'),
                'std_value_error': np.std(value_error_list) if value_error_list else 0,
                'samples_with_valid_matches': len(time_error_list)
            }
        }


# Evaluation Function (Evaluating accuracy of transition point identification)
def evaluate_model(model, dc, test_dataset, device, num_steps=1000):
    mse_list = []
    score_total_list = []

    evaluator = TransitionPointEvaluator(tolerance=2)
    folder_results = defaultdict(list)
    folder_mse = defaultdict(list)

    for sample_idx in range(len(test_dataset)):
        sample = test_dataset[sample_idx]
        if len(sample) == 3:
            noisy_tensor, clean_tensor, path = sample
        else:
            noisy_tensor, clean_tensor = sample
            path = None

        # Ensure tensors have correct dimensions
        if noisy_tensor.dim() == 1:
            noisy_tensor_input = noisy_tensor.unsqueeze(0).unsqueeze(0).to(device)
            clean_tensor_input = clean_tensor.unsqueeze(0).unsqueeze(0).to(device)
        elif noisy_tensor.dim() == 2:
            noisy_tensor_input = noisy_tensor.unsqueeze(0).to(device)
            clean_tensor_input = clean_tensor.unsqueeze(0).to(device)
        else:
            noisy_tensor_input = noisy_tensor.to(device)
            clean_tensor_input = clean_tensor.to(device)

        denoised = multi_step_denoise_standard(model, dc, noisy_tensor_input, device, num_steps=num_steps)

        # Convert back to numpy for evaluation
        gt_signal = clean_tensor_input.squeeze().cpu().numpy()
        denoised_signal = denoised.squeeze().cpu().numpy()

        # Detect transition points
        threshold = get_threshold_from_path(path) if path else 0.5
        gt_transition_points, _ = detect_transition_points_with_state(gt_signal, threshold, min_state_len=10)
        denoised_transition_points, _ = detect_transition_points_with_state(denoised_signal, threshold,
                                                                            min_state_len=10)

        # Calculate MSE
        mse = np.mean((denoised_signal - gt_signal) ** 2)
        mse_list.append(mse)

        # Evaluate transition point detection performance
        result = evaluator.add_sample_result(gt_transition_points, denoised_transition_points, gt_signal,
                                             denoised_signal)

        if path:
            folder_name = os.path.basename(os.path.dirname(path))
            folder_results[folder_name].append(result)
            folder_mse[folder_name].append(mse)

    summary = evaluator.summarize_results()

    # Calculate average metrics per folder
    print("\n Folder Results")
    for folder, results in folder_results.items():
        if not results:
            continue
        precision = np.mean([r['precision'] for r in results])
        recall = np.mean([r['recall'] for r in results])
        f1 = np.mean([r['f1'] for r in results])
        time_err = np.mean([r['avg_time_error'] for r in results if r['avg_time_error'] != float('inf')])
        mse_avg = np.mean(folder_mse[folder]) if folder_mse[folder] else float('inf')
        score_total = np.log(max(f1 / mse_avg, 1e-8))
        print(f"Folder: {folder:20s} | Recall={recall:.4f}, F1={f1:.4f}, MSE={mse_avg:.4f}, Score={score_total:.4f}")

    # Add comprehensive evaluation index score
    for mse in mse_list:
        f1 = summary['performance']['avg_f1'] if summary else 0
        ratio = f1 / mse
        score_total = np.log(max(ratio, 1e-8))
        score_total_list.append(score_total)

    return np.mean(mse_list), np.mean(score_total_list), summary, mse_list


# Load Model
def load_trained_model(model_path, device):
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    config = checkpoint['config']

    # Recreate the model using saved configuration
    model = DiffusionUNetLegacy(
        name='unet',
        dims=1,
        n_in_channels=1,
        n_base_channels=config['n_base_channels'],
        n_emb_dim=256,
        n_enc_blocks=4,
        n_dec_blocks=4,
        n_groups=16,
        n_heads=4,
        actv=nn.SiLU(),
        kernel_size=3,
        padding=1,
        use_attention=True,
        skip_connection=True,
        chnnel_multiples=(1, 2, 4, 8),
        updown_rates=(1, 2, 2, 2),
        use_scale_shift_norm=True,
        device=device,
    ).to(device)

    # Load model weights
    model.load_state_dict(checkpoint['model_state_dict'])
    return model, config


# Function for visualizing results
def visualize_denoising_results(model, dc, test_dataset, device, test_data_root, num_samples=None):
    if num_samples is None:
        num_samples = len(test_dataset)

    if not test_dataset:
        print("Error: test_dataset is empty in visualize_denoising_results.")
        return

    test_set_name = os.path.basename(test_data_root)
    output_dir = rf"/path/to/your/output/SSDM_{test_set_name}"
    os.makedirs(output_dir, exist_ok=True)

    model.eval()
    evaluator = TransitionPointEvaluator(tolerance=2)

    for i in range(min(num_samples, len(test_dataset))):
        raw_noisy_tensor, raw_clean_tensor, path = test_dataset[i]
        noisy_tensor = raw_noisy_tensor.squeeze()
        clean_tensor = raw_clean_tensor.squeeze()
        folder_name = os.path.basename(os.path.dirname(path))

        noisy_input = noisy_tensor.unsqueeze(0).unsqueeze(0).to(device)
        denoised = multi_step_denoise_standard(model, dc, noisy_input, device)

        gt_signal = clean_tensor.numpy()
        denoised_signal = denoised.squeeze().cpu().numpy()
        noisy_signal = noisy_tensor.numpy()

        threshold = get_threshold_from_path(path)
        gt_tps, _ = detect_transition_points_with_state(gt_signal, threshold)
        pred_tps, _ = detect_transition_points_with_state(denoised_signal, threshold)

        result = evaluator.evaluate_transition_points(gt_tps, pred_tps, gt_signal, denoised_signal)

        x = np.arange(len(gt_signal))
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Left plot: Signal Comparison
        plt.suptitle(f'Folder: {folder_name} - Sample {i + 1} - Signal Comparison')
        axes[0].plot(x, noisy_signal, 'r:', label='Noisy', alpha=0.6)
        axes[0].plot(x, denoised_signal, 'b--', label='Denoised', alpha=0.8)
        axes[0].plot(x, gt_signal, 'g-', label='Ground Truth', linewidth=2)
        axes[0].set_title(f"Sample {i + 1} - Signal Comparison")
        axes[0].legend()
        axes[0].grid(True)

        # Right plot: Transition Point Comparison
        axes[1].plot(x, denoised_signal, 'b-', label='Denoised')
        axes[1].plot(x, gt_signal, 'g-', label='GT')

        for tp in gt_tps:
            axes[1].axvline(tp, color='red', linestyle='-', alpha=0.7, label='GT TP' if tp == gt_tps[0] else "")

        for tp in pred_tps:
            axes[1].axvline(tp, color='orange', linestyle='--', alpha=0.7, label='Pred TP' if tp == pred_tps[0] else "")

        matches = result.get('matches', [])
        for j, (gt, pred) in enumerate(matches):
            if not (isinstance(gt, (int, np.integer)) and isinstance(pred, (int, np.integer))):
                continue
            if gt < 0 or gt >= len(gt_signal) or pred < 0 or pred >= len(denoised_signal):
                continue

            x_data = [gt, pred]
            y_data = [gt_signal[gt], denoised_signal[pred]]

            axes[1].plot(x_data, y_data, 'purple', marker='o', label='Matched' if j == 0 else "")

        axes[1].set_title(f"Sample {i + 1} - Transition Points")
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()

        save_path = os.path.join(output_dir, f"visual_sample_{i + 1}.png")
        plt.savefig(save_path)
        plt.close(fig)

        assert noisy_tensor.shape == clean_tensor.shape and \
               noisy_tensor.shape == denoised.squeeze().cpu().shape, \
            f"Signal length mismatch at sample {i + 1}"


# Train with the best parameters
def run_final_training_and_testing(best_config):
    # Modify data directories as needed
    train_data_root = r"/path/to/your/train_data"
    test_data_root = r"/path/to/your/test_data"

    full_train_ids = list(range(1, 1001))  # All data IDs for final training
    test_ids = list(range(1, 1000))  # Independent data IDs for final testing

    train_dataset = SingleMoleculeTraceDataset(train_data_root, selected_ids=full_train_ids)
    test_dataset = SingleMoleculeTraceDataset(test_data_root, selected_ids=test_ids)

    print(f"Final training samples: {len(train_dataset)}, Testing samples: {len(test_dataset)}")

    model = DiffusionUNetLegacy(
        name='unet',
        dims=1,
        n_in_channels=1,
        n_base_channels=best_config['n_base_channels'],
        n_emb_dim=256,
        n_enc_blocks=4,
        n_dec_blocks=4,
        n_groups=16,
        n_heads=4,
        actv=nn.SiLU(),
        kernel_size=3,
        padding=1,
        use_attention=True,
        skip_connection=True,
        chnnel_multiples=(1, 2, 4, 8),
        updown_rates=(1, 2, 2, 2),
        use_scale_shift_norm=True,
        device=device,
    ).to(device)

    # Optimizer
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
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)  # Learning rate scheduler

    # Training
    model.train()
    print(f"Starting model training with optimal parameters for {num_epochs} Epochs...")
    for epoch in range(num_epochs):
        epoch_losses = []
        for batch_idx, batch in enumerate(train_loader):
            noisy_batch, clean_batch, _ = batch
            if clean_batch.dim() == 2:
                x_0_batch = clean_batch.unsqueeze(1).to(device)  # [B, 1, L]
            elif clean_batch.dim() == 3:
                x_0_batch = clean_batch.to(device)  # Already 3D
            else:
                raise ValueError(f"Unexpected clean_batch dim: {clean_batch.shape}")

            step_batch = sample_timesteps(x_0_batch.size(0), device, 'importance')
            x_t_batch, noise = forward_sample(x_0_batch, step_batch, dc)
            noise_pred, _ = model(x_t_batch, step_batch)
            loss = compute_enhanced_loss(noise_pred, noise, x_0_batch, amp_factor=best_config['amp_factor'],
                                         edge_factor=best_config['edge_factor'])

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()

            epoch_losses.append(loss.item())

        scheduler.step()

        avg_epoch_loss = np.mean(epoch_losses) if epoch_losses else float('inf')
        print(f"  Epoch {epoch + 1}/{num_epochs}, Average loss: {avg_epoch_loss:.6f}")

    # Evaluate on the test set
    train_mse, train_score_total, train_summary, train_mse_list = evaluate_model(model, dc, train_dataset, device,
                                                                                 num_steps=1000)
    print("\nTraining completed")
    print(f"Final training result: MSE={train_mse:.4f}")
    if train_summary:
        print(f"F1: {train_summary['performance']['avg_f1']:.4f}")
        print(f"Precision: {train_summary['performance']['avg_precision']:.4f}")
        print(f"Recall: {train_summary['performance']['avg_recall']:.4f}")
        print(f"Time Error: {train_summary['performance']['avg_time_error']:.4f}")
        print(f"Total Score={train_score_total:.4f}")

    test_mse, test_score_total, test_summary, test_mse_list = evaluate_model(model, dc, test_dataset, device,
                                                                             num_steps=1000)

    # Plot test set loss curve
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(test_mse_list) + 1), test_mse_list, marker='o', label='Test Loss (MSE)')
    plt.xlabel("Test Sample Index")
    plt.ylabel("MSE Loss")
    plt.title("Test Set Loss Curve")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.close()

    print(f"Final test result: MSE={test_mse:.4f}")
    if test_summary:
        print(f"F1: {test_summary['performance']['avg_f1']:.4f}")
        print(f"Precision: {test_summary['performance']['avg_precision']:.4f}")
        print(f"Recall: {test_summary['performance']['avg_recall']:.4f}")
        print(f"Time Error: {test_summary['performance']['avg_time_error']:.4f}")
        print(f"Total Score={test_score_total:.4f}")

    return model, train_mse, train_score_total, train_summary, test_mse, test_score_total, test_summary


if __name__ == "__main__":

    # Define directories (Modify according to your needs)
    model_path = r"/path/to/your/trained_model.pth"
    test_data_root = r"/path/to/your/test_data"
    output_dir = r"/path/to/your/output_data/SSDM_review_test"

    # Load trained model
    trained_model, model_config = load_trained_model(model_path, device)

    test_ids = list(range(1, 21))  # Adjust test set selection
    test_dataset = SingleMoleculeTraceDataset(test_data_root, selected_ids=test_ids)

    print(f"Test samples count: {len(test_dataset)}")

    if len(test_dataset) == 0:
        print("Error: Test set is empty")
    else:
        print("\nStarting inference, saving denoised data, and calculating metrics...")

        os.makedirs(output_dir, exist_ok=True)

        evaluator = TransitionPointEvaluator(tolerance=2)
        metrics_list = []
        mse_list = []

        trained_model.eval()

        for i in range(len(test_dataset)):
            raw_noisy_tensor, raw_clean_tensor, path = test_dataset[i]
            noisy_tensor = raw_noisy_tensor.squeeze()
            clean_tensor = raw_clean_tensor.squeeze()

            folder_name = os.path.basename(os.path.dirname(path))
            file_name = os.path.basename(path)

            # 1. Denoising inference
            noisy_input = noisy_tensor.unsqueeze(0).unsqueeze(0).to(device)
            denoised = multi_step_denoise_standard(trained_model, dc, noisy_input, device)

            # Convert to numpy
            noisy_signal = noisy_tensor.numpy()
            gt_signal = clean_tensor.numpy()
            denoised_signal = denoised.squeeze().cpu().numpy()

            # 2. Saving TXT data
            folder_output_dir = os.path.join(output_dir, folder_name)
            os.makedirs(folder_output_dir, exist_ok=True)
            sample_name = f"sample_{i + 1}"
            np.savetxt(os.path.join(folder_output_dir, f"{sample_name}_noisy.txt"), noisy_signal, fmt='%.6f')
            np.savetxt(os.path.join(folder_output_dir, f"{sample_name}_clean.txt"), gt_signal, fmt='%.6f')
            np.savetxt(os.path.join(folder_output_dir, f"{sample_name}_denoised.txt"), denoised_signal, fmt='%.6f')

            # 3. Calculate evaluation metrics for the current file
            threshold = get_threshold_from_path(path) if path else 0.5
            gt_tps, _ = detect_transition_points_with_state(gt_signal, threshold, min_state_len=10)
            pred_tps, _ = detect_transition_points_with_state(denoised_signal, threshold, min_state_len=10)

            # Calculate MSE
            mse = np.mean((denoised_signal - gt_signal) ** 2)
            mse_list.append(mse)

            # Use evaluator to compute and record transition point metrics
            result = evaluator.add_sample_result(gt_tps, pred_tps, gt_signal, denoised_signal)

            # Compute total score
            f1 = result['f1']
            score_total = np.log(max(f1 / mse, 1e-8)) if mse > 0 else 0

            # Collect metrics into dictionary for CSV
            metrics_list.append({
                'Folder': folder_name,
                'File_Name': file_name,
                'MSE': mse,
                'Precision': result['precision'],
                'Recall': result['recall'],
                'F1': result['f1'],
                'Avg_Time_Error': result['avg_time_error'],
                'Score_Total': score_total,
                'True_TPs_Count': len(gt_tps),
                'Pred_TPs_Count': len(pred_tps)
            })

            if (i + 1) % 100 == 0:
                print(f"Processed and saved {i + 1}/{len(test_dataset)} samples")

        # 4. Save detailed metrics to CSV
        df_metrics = pd.DataFrame(metrics_list)
        csv_path = os.path.join(output_dir, "per_file_metrics.csv")
        df_metrics.to_csv(csv_path, index=False)

        print(f"\nAll txt data saved to: {output_dir}")
        print(f"Detailed metrics for each file saved to: {csv_path}")

        # 5. Print overall summary
        test_summary = evaluator.summarize_results()
        mean_mse = np.mean(mse_list)
        mean_f1 = test_summary['performance']['avg_f1'] if test_summary else 0
        mean_score_total = np.log(max(mean_f1 / mean_mse, 1e-8)) if mean_mse > 0 else 0

        print(f"\nOverall evaluation results for the new test set:")
        print(f"  Average MSE: {mean_mse:.4f}")
        if test_summary:
            print(f"  F1 Score: {test_summary['performance']['avg_f1']:.4f}")
            print(f"  Precision: {test_summary['performance']['avg_precision']:.4f}")
            print(f"  Recall: {test_summary['performance']['avg_recall']:.4f}")
            print(f"  Time Error: {test_summary['performance']['avg_time_error']:.4f}")
            print(f"  Total Score: {mean_score_total:.4f}")

        print("\n=== Inference Time Benchmark ===")

        # Benchmarking on the first 10 samples
        time_list = []
        warmup_runs = 2  # Skip first 2 runs for GPU warmup
        n_runs = 10

        for i in range(min(n_runs + warmup_runs, len(test_dataset))):
            raw_noisy_tensor, _, _ = test_dataset[i]
            noisy_tensor = raw_noisy_tensor.squeeze()
            noisy_input = noisy_tensor.unsqueeze(0).unsqueeze(0).to(device)

            # GPU synchronization for accurate timing
            if device == 'cuda':
                torch.cuda.synchronize()

            start = time.time()
            _ = multi_step_denoise_standard(trained_model, dc, noisy_input, device)

            if device == 'cuda':
                torch.cuda.synchronize()

            elapsed = time.time() - start

            # Skip warmup
            if i >= warmup_runs:
                time_list.append(elapsed)
                print(f"  Sample {i + 1}: {elapsed:.3f} s")

        mean_time = np.mean(time_list)
        std_time = np.std(time_list)
        print(f"\n>>> Average inference time per signal: {mean_time:.3f} ± {std_time:.3f} seconds")
        print(f">>> (averaged over {len(time_list)} runs, after {warmup_runs} warmup runs)")

```