#!/usr/bin/env python3
"""Test debiasing on W1+W2 by loading data and predictions separately."""
import sys
sys.path.insert(0, '/home/zolihkmu/proposal/project')

import json
import numpy as np
from pathlib import Path
from src.train.debiasing_calibrator import DebiasingCalibrator


def load_data_with_predictions(data_file: Path, pred_file: Path):
    """Load ground truth from data file and predictions from pred file."""
    # Load ground truth
    true_data = {}
    with open(data_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sample = json.loads(line)
            sample_id = sample["ID"]
            for aspect_va in sample.get("Aspect_VA", []):
                aspect = aspect_va["Aspect"]
                va = aspect_va["VA"]
                v_true, a_true = map(float, va.split("#"))
                key = f"{sample_id}_{aspect}"
                true_data[key] = {"v": v_true, "a": a_true}

    # Load predictions
    pred_a_list = []
    true_a_list = []

    with open(pred_file) as f:
        for line in f:
            sample = json.loads(line)
            sample_id = sample["ID"]
            for aspect_va in sample.get("Aspect_VA", []):
                aspect = aspect_va["Aspect"]
                va = aspect_va["VA"]
                v_pred, a_pred = map(float, va.split("#"))

                key = f"{sample_id}_{aspect}"
                if key in true_data:
                    pred_a_list.append(a_pred)
                    true_a_list.append(true_data[key]["a"])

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

    return {"rmse_a": rmse_a, "pcc_a": pcc_a, "std_gap_a": std_gap_a}


# Data paths
data_dir = Path("/home/zolihkmu/proposal/project/data/DimABSA2026/task-dataset/track_a/subtask_1")
eval_dir = Path("/home/zolihkmu/proposal/project/outputs/evals/qwen3_w123_main_table/w1_w2")

targets = {
    "jpn_hotel": ("jpn", "jpn_hotel"),
    "eng_restaurant": ("eng", "eng_restaurant"),
    "zho_laptop": ("zho", "zho_laptop")
}

print("Testing Debiasing Calibrator on W1+W2 results\n")

results = {}

for target_name, (lang, dataset) in targets.items():
    print(f"{'='*80}")
    print(f"{target_name}")
    print(f"{'='*80}")

    # File paths
    dev_data = data_dir / lang / f"{dataset}_dev_task1.jsonl"
    test_data = data_dir / lang / f"{dataset}_test_task1.jsonl"
    dev_pred = eval_dir / target_name / "predictions_dev.jsonl"
    test_pred = eval_dir / target_name / "predictions_test.jsonl"

    if not all([f.exists() for f in [dev_data, test_data, dev_pred, test_pred]]):
        print(f"Missing files, skipping\n")
        continue

    # Load data
    dev_pred_a, dev_true_a = load_data_with_predictions(dev_data, dev_pred)
    test_pred_a, test_true_a = load_data_with_predictions(test_data, test_pred)

    print(f"Dev: {len(dev_pred_a)} samples, Test: {len(test_pred_a)} samples")

    # Baseline
    baseline = compute_metrics(test_pred_a, test_true_a)
    print(f"\nBaseline:")
    for k, v in baseline.items():
        print(f"  {k:12s}: {v:7.4f}")

    # Debiasing - use binned method (more robust)
    calibrator = DebiasingCalibrator(method="binned", n_bins=10)

    print(f"\nDev stats:")
    print(f"  pred_a range: [{dev_pred_a.min():.2f}, {dev_pred_a.max():.2f}]")
    print(f"  true_a range: [{dev_true_a.min():.2f}, {dev_true_a.max():.2f}]")

    calibrator.fit(dev_pred_a, dev_true_a)
    test_corrected = calibrator.transform(test_pred_a)

    debiased = compute_metrics(test_corrected, test_true_a)

    print(f"\nDebiasing:")
    for k, v in debiased.items():
        delta = v - baseline[k]
        print(f"  {k:12s}: {v:7.4f} (Δ {delta:+7.4f})")

    results[target_name] = {"baseline": baseline, "debiased": debiased}
    print()

# Summary
print(f"{'='*80}")
print("SUMMARY (Key3 Average)")
print(f"{'='*80}\n")

for metric in ["rmse_a", "pcc_a", "std_gap_a"]:
    baseline_avg = np.mean([results[t]["baseline"][metric] for t in results])
    debiased_avg = np.mean([results[t]["debiased"][metric] for t in results])
    delta = debiased_avg - baseline_avg

    print(f"{metric}:")
    print(f"  Baseline: {baseline_avg:.4f}")
    print(f"  Debiased: {debiased_avg:.4f} (Δ {delta:+.4f})")
