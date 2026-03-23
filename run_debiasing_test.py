#!/usr/bin/env python3
"""Run debiasing test on W1+W2 results for Key3 datasets."""
import sys
sys.path.insert(0, '/home/zolihkmu/proposal/project')

import json
import numpy as np
from pathlib import Path
from src.train.debiasing_calibrator import DebiasingCalibrator


def load_predictions(pred_file: Path):
    """Load predictions from jsonl file."""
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

    pred_centered = pred_a - pred_a.mean()
    true_centered = true_a - true_a.mean()
    pcc_a = (pred_centered * true_centered).sum() / (
        np.sqrt((pred_centered ** 2).sum()) * np.sqrt((true_centered ** 2).sum())
    )

    std_gap_a = abs(pred_a.std() - true_a.std()) / true_a.std()

    # Compute bias at extremes
    low_mask = true_a < 5.0
    high_mask = true_a > 6.5
    bias_low = (pred_a[low_mask] - true_a[low_mask]).mean() if low_mask.sum() > 0 else 0
    bias_high = (pred_a[high_mask] - true_a[high_mask]).mean() if high_mask.sum() > 0 else 0

    return {
        "rmse_a": rmse_a,
        "pcc_a": pcc_a,
        "std_gap_a": std_gap_a,
        "bias_low": bias_low,
        "bias_high": bias_high
    }


def test_target(eval_dir: Path, target: str):
    """Test debiasing on one target."""
    target_dir = eval_dir / target

    dev_file = target_dir / "predictions_dev.jsonl"
    test_file = target_dir / "predictions_test.jsonl"

    if not dev_file.exists() or not test_file.exists():
        print(f"Skipping {target}: missing files")
        return None

    dev_pred_a, dev_true_a = load_predictions(dev_file)
    test_pred_a, test_true_a = load_predictions(test_file)

    print(f"\n{'='*80}")
    print(f"{target}")
    print(f"{'='*80}")

    baseline = compute_metrics(test_pred_a, test_true_a)
    print(f"\nBaseline:")
    for k, v in baseline.items():
        print(f"  {k:12s}: {v:7.4f}")

    # Spline method
    cal_spline = DebiasingCalibrator(method="spline", smoothing=0.1)
    cal_spline.fit(dev_pred_a, dev_true_a)
    test_corrected = cal_spline.transform(test_pred_a)
    spline = compute_metrics(test_corrected, test_true_a)

    print(f"\nDebiasing (spline):")
    for k, v in spline.items():
        delta = v - baseline[k]
        print(f"  {k:12s}: {v:7.4f} (Δ {delta:+7.4f})")

    return {"baseline": baseline, "spline": spline}


if __name__ == "__main__":
    eval_dir = Path("/home/zolihkmu/proposal/project/outputs/evals/qwen3_w123_main_table/w1_w2")

    targets = ["jpn_hotel", "eng_restaurant", "zho_laptop"]

    results = {}
    for target in targets:
        result = test_target(eval_dir, target)
        if result:
            results[target] = result

    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")

    for metric in ["rmse_a", "pcc_a", "std_gap_a"]:
        baseline_avg = np.mean([results[t]["baseline"][metric] for t in results])
        spline_avg = np.mean([results[t]["spline"][metric] for t in results])
        delta = spline_avg - baseline_avg

        print(f"\n{metric}:")
        print(f"  Baseline: {baseline_avg:.4f}")
        print(f"  Spline:   {spline_avg:.4f} (Δ {delta:+.4f})")
