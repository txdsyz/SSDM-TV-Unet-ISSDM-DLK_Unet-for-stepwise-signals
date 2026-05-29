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
"AI-like"
broad
`
try...except` blocks and debug print statements to make the code cleaner and more robust.All hardcoded paths have been abstracted into placeholder variables for you to modify, every comment and print string has been translated to English, and all terminology regarding "change point" has been updated to "transition point".

```python
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from collections import defaultdict

from diffusion import DiffusionUNetLegacy

# --- Path Configuration (Modify according to your needs) ---
MODEL_PATH = r"/path/to/your/trained_model.pth"
TEST_DATA_ROOT = r"/path/to/your/test_data_directory"
OUTPUT_DIR = r"/path/to/your/output_directory"
TEST_IDS = list(range(1, 1000))
# -----------------------------------------------------------

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")


# ==============================================================================
# 1. Dataset Initialization
# ==============================================================================
class SingleMoleculeTraceDataset(Dataset):
    def __init__(self, root_dir, selected_ids=None):
        self.samples = []
        if selected_ids is None:
            selected_ids = list(range(1, 1001))

        all_subfolders = [f for f in os.listdir(root_dir) if
                          os.path.isdir(os.path.join(root_dir, f)) and f != '__pycache__']
        print(f"Found {len(all_subfolders)} valid subfolders.")

        for subfolder in sorted(os.listdir(root_dir)):
            if subfolder == '__pycache__':
                continue

            subfolder_path = os.path.join(root_dir, subfolder)
            if not os.path.isdir(subfolder_path):
                continue

            # Process files starting with 'clean_' and ending with '.txt'
            clean_files = [
                f for f in sorted(os.listdir(subfolder_path))
                if f.startswith('clean_') and f.endswith('.txt')
            ]

            for f in clean_files:
                file_num_str = f.split('_')[-1].split('.')[0]

                if not file_num_str.isdigit():
                    continue

                file_num = int(file_num_str)

                if file_num not in selected_ids:
                    continue

                clean_path = os.path.join(subfolder_path, f)
                noisy_path = os.path.join(subfolder_path, f'noisy_{file_num:02d}.txt')

                if not os.path.exists(noisy_path):
                    continue

                # Read txt files separated by whitespace
                clean_data = pd.read_csv(clean_path, sep='\\s+', header=None)
                noisy_data = pd.read_csv(noisy_path, sep='\\s+', header=None)

                # Flatten to 1D array
                clean_value = clean_data.values.flatten()
                noisy_value = noisy_data.values.flatten()

                # Convert to Tensor
                clean_trace = torch.tensor(clean_value, dtype=torch.float32)
                noisy_trace = torch.tensor(noisy_value, dtype=torch.float32)

                self.samples.append((clean_trace, noisy_trace, subfolder, file_num))

        print(f"Loaded {len(self.samples)} samples.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        clean, noisy, subfolder, file_num = self.samples[idx]
        # Add channel dimension, changing shape to [1, L]
        return noisy.unsqueeze(0), clean.unsqueeze(0), subfolder, file_num


# ==============================================================================
# Model Loading
# ==============================================================================
def load_trained_model(model_path, device):
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    cfg = checkpoint['config']
    model = DiffusionUNetLegacy(
        name='unet', dims=1, n_in_channels=1,
        n_base_channels=cfg['n_base_channels'],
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
    model.eval()
    return model, cfg


# ==============================================================================
# Inference (Direct one-step clean signal prediction via UNet)
# ==============================================================================
@torch.no_grad()
def denoise(model, noisy_tensor, device):
    t = torch.zeros(noisy_tensor.shape[0], dtype=torch.long, device=device)
    pred_clean, _ = model(noisy_tensor.to(device), t)
    return pred_clean.cpu()


# ==============================================================================
# 2. Transition Point Detection (Moving average window algorithm)
# ==============================================================================
def get_threshold(folder_name):
    # Fixed fluctuation threshold at 20%
    return 0.2


def detect_transition_points(signal, threshold, min_state_len=10):
    if isinstance(signal, torch.Tensor):
        signal = signal.cpu().numpy().flatten()
    elif isinstance(signal, np.ndarray):
        signal = signal.flatten()

    # Calculate full range
    sig_range = np.max(signal) - np.min(signal)
    if sig_range == 0:
        return np.array([])

    # Absolute threshold
    abs_threshold = sig_range * threshold

    side_window = 5  # Compare 5 points before and after
    diffs = []

    for i in range(side_window, len(signal) - side_window):
        mean_before = np.mean(signal[i - side_window: i])
        mean_after = np.mean(signal[i: i + side_window])
        diffs.append(abs(mean_after - mean_before))

    diffs = np.array(diffs)

    # Find all initial candidate points
    raw_tps = []
    for i in range(1, len(diffs) - 1):
        if diffs[i] > abs_threshold and diffs[i] == np.max(diffs[i - 1:i + 2]):
            raw_tps.append(i + side_window)

    # Filter by minimum interval
    if len(raw_tps) <= 1:
        return np.array(raw_tps)

    filtered_tps = [raw_tps[0]]
    for i in range(1, len(raw_tps)):
        if raw_tps[i] - filtered_tps[-1] >= min_state_len:
            filtered_tps.append(raw_tps[i])

    # Return 1D coordinate array
    return np.array(filtered_tps)


def compute_tp_metrics(gt_tps, pred_tps, gt_sig, pred_sig, window=5):
    used, matches = set(), []

    for gt in gt_tps:
        best_j, best_d = None, float('inf')
        for j, pred in enumerate(pred_tps):
            if j in used:
                continue
            d = abs(int(pred) - int(gt))
            if d <= window and d < best_d:
                best_d, best_j = d, j

        if best_j is not None:
            matches.append((int(gt), int(pred_tps[best_j])))
            used.add(best_j)

    tp = len(matches)
    fp = len(pred_tps) - tp
    fn = len(gt_tps) - tp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    avg_time_error = float(np.mean([abs(g - p) for g, p in matches])) if matches else float('inf')
    avg_value_error = float(
        np.mean([abs(float(gt_sig[g]) - float(pred_sig[p])) for g, p in matches])) if matches else float('inf')

    return dict(precision=precision, recall=recall, f1=f1,
                tp=tp, fp=fp, fn=fn,
                avg_time_error=avg_time_error,
                avg_value_error=avg_value_error)


# ==============================================================================
# 3. Evaluation and Data Saving
# ==============================================================================
def evaluate(model, dataset, device, output_dir, tp_window=5):
    records = []
    print(f"Starting inference and saving data for {len(dataset)} samples...")

    for idx in range(len(dataset)):
        noisy_t, clean_t, folder, file_num = dataset[idx]

        # noisy_t is [1, L]. Add batch dimension to [1, 1, L] for inference
        denoised = denoise(model, noisy_t.unsqueeze(0), device).squeeze().numpy()

        gt = clean_t.squeeze().numpy()
        noisy_signal = noisy_t.squeeze().numpy()

        thresh = get_threshold(folder)

        gt_tps = detect_transition_points(gt, thresh)
        pred_tps = detect_transition_points(denoised, thresh)

        mse = float(np.mean((denoised - gt) ** 2))
        metrics = compute_tp_metrics(gt_tps, pred_tps, gt, denoised, window=tp_window)
        score = float(np.log(max(metrics['f1'] / mse, 1e-8))) if mse > 0 else 0.0

        records.append(dict(
            folder=folder,
            file_num=file_num,
            mse=mse,
            precision=metrics['precision'],
            recall=metrics['recall'],
            f1=metrics['f1'],
            tp=metrics['tp'],
            fp=metrics['fp'],
            fn=metrics['fn'],
            avg_time_error=metrics['avg_time_error'],
            avg_value_error=metrics['avg_value_error'],
            gt_n_transition_points=len(gt_tps),
            pred_n_transition_points=len(pred_tps),
            score=score,
        ))

        # Save pre/post denoised txt data
        folder_output_dir = os.path.join(output_dir, folder)
        os.makedirs(folder_output_dir, exist_ok=True)

        sample_name = f"sample_{file_num}"
        np.savetxt(os.path.join(folder_output_dir, f"{sample_name}_noisy.txt"), noisy_signal, fmt='%.6f')
        np.savetxt(os.path.join(folder_output_dir, f"{sample_name}_clean.txt"), gt, fmt='%.6f')
        np.savetxt(os.path.join(folder_output_dir, f"{sample_name}_denoised.txt"), denoised, fmt='%.6f')

        if (idx + 1) % 100 == 0:
            print(f"  Processed and saved {idx + 1}/{len(dataset)} samples.")

    return records


# ==============================================================================
# Export and Print Summaries
# ==============================================================================
def save_and_print(records, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(records).sort_values(['folder', 'file_num']).reset_index(drop=True)

    # Export a single CSV tracking sources via folder + file_num columns
    out_csv = os.path.join(output_dir, "all_file_metrics.csv")
    df.to_csv(out_csv, index=False, float_format='%.6f')
    print(f"\nFile-level metrics saved -> {out_csv} ({len(df)} rows)")

    # Print summary by folder
    print("\n--- Folder Summary ------------------------------------------------")
    for folder, grp in df.groupby('folder'):
        valid_te = grp.loc[grp['avg_time_error'] != float('inf'), 'avg_time_error']
        avg_f1 = grp['f1'].mean()
        avg_mse = grp['mse'].mean()
        te_str = f"{valid_te.mean():.4f}" if len(valid_te) else "inf"

        print(f"  {folder:25s} | n={len(grp):4d}  "
              f"Precision={grp['precision'].mean():.4f}  "
              f"Recall={grp['recall'].mean():.4f}  "
              f"F1={avg_f1:.4f}  "
              f"MSE={avg_mse:.4f}  "
              f"AvgTimeErr={te_str}  "
              f"Score={np.log(max(avg_f1 / avg_mse, 1e-8)):.4f}")

    # Global summary
    valid_te_all = df.loc[df['avg_time_error'] != float('inf'), 'avg_time_error']
    print("\n--- Global Summary ------------------------------------------------")
    print(f"  Total Files   : {len(df)}")
    print(f"  Avg MSE       : {df['mse'].mean():.6f}")
    print(f"  Avg Precision : {df['precision'].mean():.4f}")
    print(f"  Avg Recall    : {df['recall'].mean():.4f}")
    print(f"  Avg F1        : {df['f1'].mean():.4f}")
    te_str = f"{valid_te_all.mean():.4f}" if len(valid_te_all) else "inf"
    print(f"  Avg TimeError : {te_str}")
    print(f"  Avg Score     : {df['score'].mean():.4f}")


# ==============================================================================
# Main Execution
# ==============================================================================
if __name__ == "__main__":
    print(f"Loading model: {MODEL_PATH}")
    model, cfg = load_trained_model(MODEL_PATH, device)

    print(f"\nLoading test set: {TEST_DATA_ROOT}")
    test_dataset = SingleMoleculeTraceDataset(TEST_DATA_ROOT, selected_ids=TEST_IDS)

    if len(test_dataset) == 0:
        print("Error: Test set is empty. Please check the paths and TEST_IDS parameters.")
    else:
        print("\nStarting inference and evaluation...")
        records = evaluate(model, test_dataset, device, OUTPUT_DIR)

        save_and_print(records, OUTPUT_DIR)
        print("\nDone!")

```