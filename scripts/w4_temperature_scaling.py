#!/usr/bin/env python3
"""W4: Temperature Scaling for Arousal Distribution.

Post-hoc calibration: scale arousal predictions to match true distribution.
No retraining needed - just rescale predictions at inference time.
"""
import json
import sys
from pathlib import Path
import numpy as np


def load_predictions(pred_file):
    """Load predictions from jsonl."""
    preds = []
    with open(pred_file) as f:
        for line in f:
            obj = json.loads(line)
            for asp in obj["Aspect_VA"]:
                v, a = map(float, asp["VA"].split("#"))
                preds.append({"v": v, "a": a})
    return preds


def load_ground_truth(data_file):
    """Load ground truth from jsonl."""
    truth = []
    with open(data_file) as f:
        for line in f:
            obj = json.loads(line)
            for asp in obj["Aspect_VA"]:
                v, a = map(float, asp["VA"].split("#"))
                truth.append({"v": v, "a": a})
    return truth


def apply_temperature(preds, temperature, dim="a"):
    """Apply temperature scaling to predictions."""
    values = np.array([p[dim] for p in preds])
    mean = values.mean()
    centered = values - mean
    scaled = mean + temperature * centered

    # Clip to valid range [1.0, 9.0]
    scaled = np.clip(scaled, 1.0, 9.0)

    result = []
    for i, p in enumerate(preds):
        new_p = p.copy()
        new_p[dim] = float(scaled[i])
        result.append(new_p)
    return result


def compute_rmse(preds, truth, dim="a"):
    """Compute RMSE for a dimension."""
    pred_vals = np.array([p[dim] for p in preds])
    true_vals = np.array([t[dim] for t in truth])
    return float(np.sqrt(np.mean((pred_vals - true_vals) ** 2)))


def compute_rmse_va(preds, truth):
    """Compute joint VA RMSE."""
    pred_v = np.array([p["v"] for p in preds])
    pred_a = np.array([p["a"] for p in preds])
    true_v = np.array([t["v"] for t in truth])
    true_a = np.array([t["a"] for t in truth])

    diff_v = pred_v - true_v
    diff_a = pred_a - true_a
    return float(np.sqrt(np.mean(diff_v**2 + diff_a**2)))


def search_temperature(pred_file, truth_file, temps=None):
    """Search for best temperature on dev set."""
    if temps is None:
        temps = np.arange(0.8, 2.1, 0.05)

    preds = load_predictions(pred_file)
    truth = load_ground_truth(truth_file)

    best_temp = 1.0
    best_rmse = float('inf')

    print(f"Searching {len(temps)} temperatures...")
    for temp in temps:
        scaled_preds = apply_temperature(preds, temp, dim="a")
        rmse_va = compute_rmse_va(scaled_preds, truth)
        if rmse_va < best_rmse:
            best_rmse = rmse_va
            best_temp = temp

    return best_temp, best_rmse


def main():
    if len(sys.argv) < 2:
        print("Usage: python w4_temperature_scaling.py <run_dir>")
        sys.exit(1)

    run_dir = Path(sys.argv[1])
    dev_pred = run_dir / "predictions_dev.jsonl"
    test_pred = run_dir / "predictions_test.jsonl"

    # Find data files
    config_file = run_dir / "config.yaml"
    import yaml
    with open(config_file) as f:
        cfg = yaml.safe_load(f)

    data_dir = Path(cfg["data_dir"])
    dev_file = data_dir / cfg["dev_file"]
    test_file = data_dir / cfg["test_file"]

    # Search on dev
    print(f"Searching temperature on dev set...")
    best_temp, dev_rmse = search_temperature(dev_pred, dev_file)
    print(f"Best temperature: {best_temp:.2f}, dev RMSE_VA: {dev_rmse:.4f}")

    # Apply to test
    print(f"\nApplying temperature {best_temp:.2f} to test set...")
    test_preds = load_predictions(test_pred)
    test_truth = load_ground_truth(test_file)

    # Baseline (no scaling)
    baseline_rmse = compute_rmse_va(test_preds, test_truth)
    print(f"Baseline test RMSE_VA: {baseline_rmse:.4f}")

    # With temperature scaling
    scaled_preds = apply_temperature(test_preds, best_temp, dim="a")
    scaled_rmse = compute_rmse_va(scaled_preds, test_truth)
    print(f"Scaled test RMSE_VA: {scaled_rmse:.4f}")
    print(f"Improvement: {baseline_rmse - scaled_rmse:.4f} ({(baseline_rmse - scaled_rmse) / baseline_rmse * 100:.2f}%)")


if __name__ == "__main__":
    main()
