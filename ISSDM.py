import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support
from scipy.stats import skew, mode
from collections import Counter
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
    T=200,
    np_type=np.float32,
)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")


class SingleMoleculeTraceDataset(Dataset):
    def __init__(self, root_dir, selected_ids=None):
        self.samples = []  # Each sample is a tuple: (clean_trace, noisy_trace, path)

        if selected_ids is None:
            selected_ids = list(range(1, 101))

        all_subfolders = [f for f in os.listdir(root_dir) if
                          os.path.isdir(os.path.join(root_dir, f)) and f != '__pycache__']
        print(f"Found {len(all_subfolders)} valid subfolders.")

        for subfolder in os.listdir(root_dir):
            if subfolder == '__pycache__':
                continue

            subfolder_path = os.path.join(root_dir, subfolder)
            if not os.path.isdir(subfolder_path):
                continue

            clean_files = [
                os.path.join(subfolder_path, f)
                for f in os.listdir(subfolder_path)
                if f.startswith('clean_') and f.endswith('.txt')
            ]

            for clean_path in clean_files:
                file_num = int(os.path.basename(clean_path).split('_')[-1].split('.')[0])

                if file_num in selected_ids:
                    noisy_path = os.path.join(subfolder_path, f'noisy_{file_num:02d}.txt')
                    if os.path.exists(noisy_path):
                        clean_data = pd.read_csv(clean_path, sep='\\s+', header=None)
                        noisy_data = pd.read_csv(noisy_path, sep='\\s+', header=None)

                        clean_value = clean_data.values.flatten()
                        noisy_value = noisy_data.values.flatten()

                        # Maintain 1D data format
                        clean_trace = torch.tensor(clean_value, dtype=torch.float32)
                        noisy_trace = torch.tensor(noisy_value, dtype=torch.float32)

                        self.samples.append((clean_trace, noisy_trace, noisy_path))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        clean, noisy, path = self.samples[idx]

        # Mapping to [-1, 1]
        global_max = 2.0
        clean_norm = (clean / global_max) * 2.0 - 1.0
        noisy_norm = (noisy / global_max) * 2.0 - 1.0

        clean_norm = torch.clamp(clean_norm, -1.0, 1.0)
        noisy_norm = torch.clamp(noisy_norm, -1.0, 1.0)

        if clean_norm.dim() == 1:
            clean_norm = clean_norm.unsqueeze(0)
        if noisy_norm.dim() == 1:
            noisy_norm = noisy_norm.unsqueeze(0)

        return noisy_norm, clean_norm, path


# Enhanced loss function (Joint loss)
def compute_enhanced_loss(noise_pred, noise):
    return F.smooth_l1_loss(noise_pred, noise, beta=0.2)


# Sample timesteps: Higher focus on early timesteps during training
def sample_timesteps(batch_size, device, strategy='importance', precomputed_probs=None):
    if strategy == 'importance' and precomputed_probs is not None:
        steps = np.random.choice(dc['T'], size=batch_size, p=precomputed_probs)
        return torch.tensor(steps, device=device).long()
    else:
        # Fallback to uniform sampling
        return torch.randint(0, dc['T'], (batch_size,), device=device).long()


# Multi-step denoise logic (Inference phase)
def multi_step_denoise(model, dc, noisy_tensor, device, num_steps=200):
    model.eval()
    with torch.no_grad():
        original_obs = noisy_tensor.to(device)
        x_t = torch.randn_like(original_obs).to(device)

        timesteps_num = int(dc['timesteps'][0]) if isinstance(dc['timesteps'], (np.ndarray, list)) else int(
            dc['timesteps'])
        timesteps = torch.linspace(timesteps_num - 1, 0, num_steps).long().to(device)

        for t in timesteps:
            step_batch = torch.tensor([t], dtype=torch.long, device=device)
            current_input = torch.cat([x_t, original_obs], dim=1)
            pred_noise, _ = model(current_input, step_batch)
            pred_noise = pred_noise[:, :1, :]

            # DDPM formula
            alpha_t = torch.tensor(dc['alphas'][t], dtype=torch.float32, device=device)
            alpha_bar_t = torch.tensor(dc['alphas_bar'][t], dtype=torch.float32, device=device)

            x0_pred = (x_t - (1 - alpha_bar_t).sqrt() * pred_noise) / alpha_bar_t.sqrt()
            x0_pred = torch.clamp(x0_pred, -1.2, 1.2)

            if t > 0:
                noise = torch.randn_like(x_t)
                x_t = alpha_t.sqrt() * x0_pred + (1 - alpha_t).sqrt() * noise
            else:
                x_t = x0_pred

        return x_t.cpu()


def multi_step_denoise_batch(model, dc, noisy_batch, device, num_steps=200):
    """
    Returns: [B, 1, L] CPU tensor
    """
    model.eval()
    with torch.no_grad():
        original_obs = noisy_batch.to(device)
        x_t = torch.randn_like(original_obs).to(device)

        timesteps_num = int(dc['timesteps'][0]) if isinstance(dc['timesteps'], (np.ndarray, list)) else int(
            dc['timesteps'])
        timesteps = torch.linspace(timesteps_num - 1, 0, num_steps).long().to(device)

        for t in timesteps:
            step_batch = torch.full((original_obs.size(0),), t, device=device, dtype=torch.long)
            current_input = torch.cat([x_t, original_obs], dim=1)
            pred_noise, _ = model(current_input, step_batch)
            pred_noise = pred_noise[:, :1, :]

            alpha_t = torch.tensor(dc['alphas'][t], dtype=torch.float32, device=device)
            alpha_bar_t = torch.tensor(dc['alphas_bar'][t], dtype=torch.float32, device=device)

            x0_pred = (x_t - (1 - alpha_bar_t).sqrt() * pred_noise) / alpha_bar_t.sqrt()

            if t > 0:
                noise = torch.randn_like(x_t)
                x_t = alpha_t.sqrt() * x0_pred + (1 - alpha_t).sqrt() * noise
            else:
                x_t = x0_pred

        return x_t.cpu()


# Transition point threshold definition
def get_threshold_from_path(file_path):
    return 0.2


# Detect transition points based on states
def detect_transition_points_with_state(signal, threshold, min_state_len=10):
    if isinstance(signal, torch.Tensor):
        signal = signal.cpu().numpy().flatten()

    sig_range = np.max(signal) - np.min(signal)
    if sig_range == 0:
        return np.array([]), np.array([])

    abs_threshold = sig_range * threshold
    side_window = 5
    diffs = []

    for i in range(side_window, len(signal) - side_window):
        mean_before = np.mean(signal[i - side_window: i])
        mean_after = np.mean(signal[i: i + side_window])
        diffs.append(abs(mean_after - mean_before))

    diffs = np.array(diffs)
    raw_tps = []

    for i in range(1, len(diffs) - 1):
        if diffs[i] > abs_threshold and diffs[i] == np.max(diffs[i - 1:i + 2]):
            raw_tps.append(i + side_window)

    if len(raw_tps) <= 1:
        return np.array(raw_tps), np.zeros_like(raw_tps)

    filtered_tps = [raw_tps[0]]
    for i in range(1, len(raw_tps)):
        if raw_tps[i] - filtered_tps[-1] >= min_state_len:
            filtered_tps.append(raw_tps[i])

    return np.array(filtered_tps), np.zeros_like(filtered_tps)


# Match identified transition points to ground truth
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

    def add_sample_result(self, gt_transition_points, denoised_transition_points, signal_gt, signal_pred):
        result = self.evaluate_transition_points(gt_transition_points, denoised_transition_points, signal_gt,
                                                 signal_pred)
        self.all_results.append(result)
        return result

    def summarize_results(self):
        if not self.all_results:
            return None

        total_tp = sum(res['tp'] for res in self.all_results)
        total_fp = sum(res['fp'] for res in self.all_results)
        total_fn = sum(res['fn'] for res in self.all_results)

        precision_list = [res['precision'] for res in self.all_results]
        recall_list = [res['recall'] for res in self.all_results]
        f1_list = [res['f1'] for res in self.all_results]

        time_error_list = [res['avg_time_error'] for res in self.all_results if res['avg_time_error'] != float('inf')]
        value_error_list = [res['avg_value_error'] for res in self.all_results if
                            res['avg_value_error'] != float('inf')]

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


# Model evaluation for transition point accuracy
def evaluate_model(model, dc, dataset, device, num_steps=200, eval_batch_size=64):
    mse_list = []
    score_total_list = []
    sample_metrics = []
    evaluator = TransitionPointEvaluator(tolerance=2)
    denoised_cache = []
    scale = 2.0

    def collate_fn(batch):
        noisys, cleans, paths = zip(*batch)
        return torch.stack(noisys), torch.stack(cleans), list(paths)

    loader = DataLoader(dataset, batch_size=eval_batch_size, shuffle=False, collate_fn=collate_fn)
    global_idx = 0

    for noisy_batch, clean_batch, paths in loader:
        if noisy_batch.dim() == 3:
            noisy_batch = noisy_batch.squeeze(2) if noisy_batch.dim() == 4 else noisy_batch
            clean_batch = clean_batch.squeeze(2) if clean_batch.dim() == 4 else clean_batch

        denoised_batch = multi_step_denoise_batch(model, dc, noisy_batch, device, num_steps=num_steps)

        B = noisy_batch.size(0)
        for b in range(B):
            path = paths[b]
            folder_name = os.path.basename(os.path.dirname(path))

            # Reverse normalization for original space evaluation
            gt_signal = ((clean_batch[b].squeeze().numpy() + 1.0) / 2.0) * scale
            denoised_signal = ((denoised_batch[b].squeeze().numpy() + 1.0) / 2.0) * scale
            noisy_signal = ((noisy_batch[b].squeeze().numpy() + 1.0) / 2.0) * scale

            denoised_cache.append({
                'path': path,
                'folder_name': folder_name,
                'gt_signal': gt_signal,
                'denoised_signal': denoised_signal,
                'noisy_signal': noisy_signal,
            })

            threshold = get_threshold_from_path(path)
            gt_tps, _ = detect_transition_points_with_state(gt_signal, threshold, min_state_len=10)
            pred_tps, _ = detect_transition_points_with_state(denoised_signal, threshold, min_state_len=10)

            mse = np.mean((denoised_signal - gt_signal) ** 2)
            mse_list.append(mse)

            result = evaluator.add_sample_result(gt_tps, pred_tps, gt_signal, denoised_signal)

            sample_metrics.append({
                'sample_idx': global_idx,
                'folder_name': folder_name,
                'file_name': os.path.basename(path),
                'file_path': path,
                'mse': mse,
                'precision': result['precision'],
                'recall': result['recall'],
                'f1': result['f1'],
                'tp': result['tp'],
                'fp': result['fp'],
                'fn': result['fn'],
                'avg_time_error': result['avg_time_error'],
                'avg_value_error': result['avg_value_error'],
                'gt_n_transition_points': len(gt_tps),
                'pred_n_transition_points': len(pred_tps),
                'score': float(np.log(max(result['f1'] / mse, 1e-8))),
            })
            global_idx += 1

        print(f"Evaluated {global_idx}/{len(dataset)} samples", end='\r')

    print()
    summary = evaluator.summarize_results()

    for mse in mse_list:
        f1 = summary['performance']['avg_f1'] if summary else 0
        ratio = f1 / mse
        score_total_list.append(np.log(max(ratio, 1e-8)))

    return np.mean(mse_list), np.mean(score_total_list), summary, mse_list, sample_metrics, denoised_cache


# Visualizations
def visualize_from_cache(test_cache, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    evaluator = TransitionPointEvaluator(tolerance=2)

    for i, cache in enumerate(test_cache):
        path = cache['path']
        folder_name = cache['folder_name']
        gt_signal = cache['gt_signal']
        denoised_signal = cache['denoised_signal']
        noisy_signal = cache['noisy_signal']

        threshold = get_threshold_from_path(path)
        gt_tps, _ = detect_transition_points_with_state(gt_signal, threshold)
        pred_tps, _ = detect_transition_points_with_state(denoised_signal, threshold)
        result = evaluator.evaluate_transition_points(gt_tps, pred_tps, gt_signal, denoised_signal)

        x = np.arange(len(gt_signal))
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        plt.suptitle(f'Folder: {folder_name} - Sample {i + 1}')

        axes[0].plot(x, noisy_signal, 'r:', label='Noisy', alpha=0.6)
        axes[0].plot(x, denoised_signal, 'b--', label='Denoised', alpha=0.8)
        axes[0].plot(x, gt_signal, 'g-', label='Ground Truth', linewidth=2)
        axes[0].set_title(f"Sample {i + 1} - Signal Comparison")
        axes[0].legend()
        axes[0].grid(True)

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
            axes[1].plot([gt, pred], [gt_signal[gt], denoised_signal[pred]], 'purple', marker='o',
                         label='Matched' if j == 0 else "")

        axes[1].set_title(f"Sample {i + 1} - Transition Points")
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()
        save_path = os.path.join(output_dir, f"visual_sample_{i + 1}.png")
        plt.savefig(save_path)
        plt.close(fig)


# Training Execution Block
def run_final_training_and_testing(best_config, train_data_path, test_data_path, model_save_path):
    full_train_ids = list(range(1, 1000))
    test_ids = list(range(1, 1000))

    train_dataset = SingleMoleculeTraceDataset(train_data_path, selected_ids=full_train_ids)
    test_dataset = SingleMoleculeTraceDataset(test_data_path, selected_ids=test_ids)

    print(f"Final training samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")

    if len(train_dataset) == 0 or len(test_dataset) == 0:
        print("Error: Training or testing set is empty.")
        return None, None, None, None, None, None

    model = DiffusionUNetLegacy(
        name='unet',
        dims=1,
        n_in_channels=2,
        n_base_channels=best_config['n_base_channels'],
        n_emb_dim=256,
        n_enc_blocks=4,
        n_dec_blocks=4,
        n_groups=16,
        n_heads=4,
        actv=nn.SiLU(),
        kernel_size=best_config['kernel_size'],
        padding=None,
        use_attention=True,
        skip_connection=True,
        chnnel_multiples=(1, 2, 4, 8),
        updown_rates=best_config['updown_rates'],
        dilation=best_config['dilation'],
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
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)
    importance_probs = np.exp(-np.linspace(0, 3, dc['T']))
    importance_probs = importance_probs / importance_probs.sum()

    print(f"Starting training with optimized config for {num_epochs} Epochs")
    for epoch in range(num_epochs):
        model.train()
        epoch_losses = []

        for batch_idx, batch in enumerate(train_loader):
            noisy_batch, clean_batch, _ = batch
            x_0_batch = clean_batch.to(device) if clean_batch.dim() == 3 else clean_batch.unsqueeze(1).to(device)

            step_batch = sample_timesteps(x_0_batch.size(0), device, 'importance', precomputed_probs=importance_probs)
            x_t_batch, noise = forward_sample(x_0_batch, step_batch, dc)

            model_input = torch.cat([x_t_batch, noisy_batch.to(device)], dim=1)
            noise_pred, _ = model(model_input, step_batch)
            noise_pred = noise_pred[:, :1, :]

            alphas_bar_t = torch.tensor(dc['alphas_bar'], device=device)[step_batch].view(-1, 1, 1)
            x0_recon = (x_t_batch - (1 - alphas_bar_t).sqrt() * noise_pred) / alphas_bar_t.sqrt()
            x0_recon = torch.clamp(x0_recon, -1.2, 1.2)

            loss = compute_enhanced_loss(noise_pred, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())

        if len(epoch_losses) > 0:
            scheduler.step()
            avg_epoch_loss = np.mean(epoch_losses)
            print(f"  Epoch {epoch + 1}/{num_epochs}, Average Loss: {avg_epoch_loss:.6f}")

    test_mse, test_score_total, test_summary, test_mse_list, test_sample_metrics, test_cache = evaluate_model(model, dc,
                                                                                                              test_dataset,
                                                                                                              device,
                                                                                                              num_steps=200)

    print("Final Test Results:")
    if test_summary:
        print(f"F1 Score: {test_summary['performance']['avg_f1']:.4f}")
        print(f"Precision: {test_summary['performance']['avg_precision']:.4f}")
        print(f"Recall: {test_summary['performance']['avg_recall']:.4f}")
        print(f"Time Error: {test_summary['performance']['avg_time_error']:.4f}")
        print(f"Total Score = {test_score_total:.4f}")

    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': best_config,
        'test_mse': test_mse,
    }, model_save_path)
    print(f"Model saved to: {model_save_path}")

    return model, test_mse, test_score_total, test_summary, test_sample_metrics, test_cache


if __name__ == "__main__":
    # ── Edit these paths based on your system configuration ──
    TRAIN_DATA_PATH = r"/path/to/your/train_data_folder"
    TEST_DATA_PATH = r"/path/to/your/test_data_folder"
    OUTPUT_DIR = r"/path/to/your/output_data_directory"
    VISUAL_OUTPUT_DIR = r"/path/to/your/visual_output_directory"
    MODEL_SAVE_PATH = r"/path/to/your/model_save_directory/model_final.pth"

    best_config_from_wandb = {
        'n_base_channels': 256,
        'kernel_size': 7,
        'updown_rates': (1, 2, 2, 2),
        'dilation': 2,
        'lr': 0.00035062,
        'epochs': 150,
        'batch_size': 64
    }

    print("Starting final model training and testing...")
    results = run_final_training_and_testing(
        best_config_from_wandb,
        TRAIN_DATA_PATH,
        TEST_DATA_PATH,
        MODEL_SAVE_PATH
    )

    if results[0] is not None:
        final_model, test_mse, test_score_total, test_summary, test_sample_metrics, test_cache = results
        print("\nModel training and testing complete. Beginning data export...")

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        visualize_from_cache(test_cache, VISUAL_OUTPUT_DIR)

        for i, cache in enumerate(test_cache):
            folder_output_dir = os.path.join(OUTPUT_DIR, cache['folder_name'])
            os.makedirs(folder_output_dir, exist_ok=True)
            sample_name = f"sample_{i + 1}"
            np.savetxt(os.path.join(folder_output_dir, f"{sample_name}_noisy.txt"), cache['noisy_signal'], fmt='%.6f')
            np.savetxt(os.path.join(folder_output_dir, f"{sample_name}_clean.txt"), cache['gt_signal'], fmt='%.6f')
            np.savetxt(os.path.join(folder_output_dir, f"{sample_name}_denoised.txt"), cache['denoised_signal'],
                       fmt='%.6f')

        test_metrics_df = (
            pd.DataFrame(test_sample_metrics)
            .sort_values(['folder_name', 'file_name'])
            .reset_index(drop=True)
        )
        metrics_csv = os.path.join(OUTPUT_DIR, "test_sample_metrics.csv")
        test_metrics_df.to_csv(metrics_csv, index=False, float_format='%.6f')

        print("\n── Folder Summary ─────────────────────────────────────────────────")
        for folder, grp in test_metrics_df.groupby('folder_name'):
            valid_te = grp.loc[grp['avg_time_error'] != float('inf'), 'avg_time_error']
            te_str = f"{valid_te.mean():.4f}" if len(valid_te) else "inf"
            avg_f1 = grp['f1'].mean()
            avg_mse = grp['mse'].mean()

            print(f"  {folder:25s} | n={len(grp):4d}  "
                  f"Precision={grp['precision'].mean():.4f}  "
                  f"Recall={grp['recall'].mean():.4f}  "
                  f"F1={avg_f1:.4f}  "
                  f"MSE={avg_mse:.4f}  "
                  f"AvgTimeErr={te_str}  "
                  f"Score={np.log(max(avg_f1 / avg_mse, 1e-8)):.4f}")

        overall_metrics = {
            'test_mse': test_mse,
            'test_score_total': test_score_total,
            'test_f1': test_summary['performance']['avg_f1'] if test_summary else 0,
            'test_precision': test_summary['performance']['avg_precision'] if test_summary else 0,
            'test_recall': test_summary['performance']['avg_recall'] if test_summary else 0,
        }
        overall_df = pd.DataFrame([overall_metrics])
        overall_df.to_csv(os.path.join(OUTPUT_DIR, "overall_metrics.csv"), index=False)

        print(f"\nAll data has been saved to: {OUTPUT_DIR}")

        print("\nFinal Test Evaluation Metrics:")
        if test_summary:
            print(f"  F1 Score: {test_summary['performance']['avg_f1']:.4f}")
            print(f"  Precision: {test_summary['performance']['avg_precision']:.4f}")
            print(f"  Recall: {test_summary['performance']['avg_recall']:.4f}")
            print(f"  Time Error: {test_summary['performance']['avg_time_error']:.4f}")
            if 'mse' in test_summary['performance']:
                print(f"  MSE: {test_summary['performance']['mse']:.6f}")
            print(f"  Total Score: {test_score_total:.4f}")
    else:
        print("\nFailed to train and evaluate the model.")