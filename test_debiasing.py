#!/usr/bin/env python3
"""Test debiasing calibrator on existing W1+W2 results."""
import sys
sys.path.insert(0, '/home/zolihkmu/proposal/project')

import json
import numpy as np
from pathlib import Path
from src.train.debiasing_calibrator import DebiasingCalibrator


def load_predictions(run_dir: Path, split: str = "test"):
    """Load predictions from a run directory."""
    pred_file = run_dir / f"predictions_{split}.jsonl"

    pred_a_list = []
    true_a_list = []

    with open(pred_file) as f:
        for line in f:
            data = json.loads(line)
            pred_a_list.append(data["a_pred"])
            true_a_list.append(data["a_true"])

    return np.array(pred_a_list), np.array(true_a_list)


def compute_metrics(pred_a, true_a):
    """Compute arousal metrics."""
    rmse_a = np.sqrt(np.mean((pred_a - true_a) ** 2))

    # Pearson correlation
    pred_centered = pred_a - pred_a.mean()
    true_centered = true_a - true_a.mean()
    pcc_a = (pred_centered * true_centered).sum() / (
        np.sqrt((pred_centered ** 2).sum()) * np.sqrt((true_centered ** 2).sum())
    )

    # Std gap
    std_gap_a = abs(pred_a.std() - true_a.std()) / true_a.std()

    return {"rmse_a": rmse_a, "pcc_a": pcc_a, "std_gap_a": std_gap_a}


def test_debiasing(base_run_dir: str, target: str):
    """Test debiasing on a specific target."""
    run_dir = Path(base_run_dir)

    print(f"\n{'='*80}")
    print(f"Testing Debiasing Calibrator on {target}")
    print(f"{'='*80}\n")

    # Load dev and test predictions
    dev_pred_a, dev_true_a = load_predictions(run_dir, "dev")
    test_pred_a, test_true_a = load_predictions(run_dir, "test")

    # Baseline metrics
    print("Baseline (no calibration):")
    baseline_metrics = compute_metrics(test_pred_a, test_true_a)
    for k, v in baseline_metrics.items():
        print(f"  {k}: {v:.4f}")

    # Test spline method
    print("\nDebiasing (spline method):")
    calibrator_spline = DebiasingCalibrator(method="spline", smoothing=0.1)
    calibrator_spline.fit(dev_pred_a, dev_true_a)
    test_pred_a_spline = calibrator_spline.transform(test_pred_a)
    spline_metrics = compute_metrics(test_pred_a_spline, test_true_a)
    for k, v in spline_metrics.items():
        delta = v - baseline_metrics[k]
        print(f"  {k}: {v:.4f} (Δ {delta:+.4f})")

    # Test binned method
    print("\nDebiasing (binned method):")
    calibrator_binned = DebiasingCalibrator(method="binned", n_bins=20)
    calibrator_binned.fit(dev_pred_a, dev_true_a)
    test_pred_a_binned = calibrator_binned.transform(test_pred_a)
    binned_metrics = compute_metrics(test_pred_a_binned, test_true_a)
    for k, v in binned_metrics.items():
        delta = v - baseline_metrics[k]
        print(f"  {k}: {v:.4f} (Δ {delta:+.4f})")


if __name__ == "__main__":
    # Test on W1+W2 baseline
    # You need to provide the actual run directory
    print("Usage: python test_debiasing.py")
    print("\nTesting on placeholder - replace with actual W1+W2 run directory")

    # Example:
    # test_debiasing(
    #     "outputs/runs/20260318_034311_search8_qwen3_w2_stage2_seed42",
    #     "jpn_hotel"
    # )
