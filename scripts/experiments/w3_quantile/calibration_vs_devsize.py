#!/usr/bin/env python3
"""分析 dev 集大小 vs 校准收益的关系。

通过对已有 predictions 做 subsample，模拟不同 dev 大小下的校准效果。
用 jpn_hotel (有 test gold) 做实验：从 dev 中抽取 N 个样本拟合校准，在 test 上评估。
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import json
import numpy as np
from pathlib import Path
from src.train.calibration import (
    OLSCalibrator, MeanShiftCalibrator, ReliabilityGatedCalibrator,
    RidgeToIdentityCalibrator,
)

RUN_DIR = Path("outputs/runs/20260319_021529_w3q_quantile_off_seed42")
DATA_DIR = Path("data/DimABSA2026/task-dataset/track_a/subtask_1/jpn")


def load_preds(path):
    records = []
    with open(path) as f:
        for line in f:
            obj = json.loads(line)
            for item in obj["Aspect_VA"]:
                v_str, a_str = item["VA"].split("#")
                records.append({
                    "id": obj["ID"], "aspect": item["Aspect"],
                    "v": float(v_str), "a": float(a_str),
                })
    return records


def merge(pred_records, gold_records):
    gold_map = {(g["id"], g["aspect"]): g for g in gold_records}
    merged = []
    for p in pred_records:
        key = (p["id"], p["aspect"])
        if key in gold_map:
            g = gold_map[key]
            merged.append({"v_pred": p["v"], "a_pred": p["a"],
                           "v_true": g["v"], "a_true": g["a"]})
    return merged


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def evaluate_with_subsample(dev_all, test_preds, n_dev, calibrator_cls, n_trials=50, **kwargs):
    """Subsample n_dev from dev, fit calibrator, evaluate on test. Repeat n_trials times."""
    test_vp = np.array([p["v_pred"] for p in test_preds])
    test_ap = np.array([p["a_pred"] for p in test_preds])
    test_vt = np.array([p["v_true"] for p in test_preds])
    test_at = np.array([p["a_true"] for p in test_preds])

    # No-calib baseline
    rmse_v_nocal = rmse(test_vp, test_vt)
    rmse_a_nocal = rmse(test_ap, test_at)
    rmse_va_nocal = float(np.sqrt(rmse_v_nocal**2 + rmse_a_nocal**2))

    dev_vp_all = np.array([p["v_pred"] for p in dev_all])
    dev_ap_all = np.array([p["a_pred"] for p in dev_all])
    dev_vt_all = np.array([p["v_true"] for p in dev_all])
    dev_at_all = np.array([p["a_true"] for p in dev_all])

    rmse_va_trials = []
    rmse_a_trials = []
    slopes_a = []

    for trial in range(n_trials):
        idx = np.random.choice(len(dev_all), size=min(n_dev, len(dev_all)), replace=False)
        dv, da, dvt, dat = dev_vp_all[idx], dev_ap_all[idx], dev_vt_all[idx], dev_at_all[idx]

        cal_v = calibrator_cls(**kwargs).fit(dv, dvt)
        cal_a = calibrator_cls(**kwargs).fit(da, dat)

        cal_test_v = np.clip(cal_v.transform(test_vp), 1.0, 9.0)
        cal_test_a = np.clip(cal_a.transform(test_ap), 1.0, 9.0)

        rv = rmse(cal_test_v, test_vt)
        ra = rmse(cal_test_a, test_at)
        rmse_va_trials.append(float(np.sqrt(rv**2 + ra**2)))
        rmse_a_trials.append(ra)
        slopes_a.append(cal_a.get_params().get("slope", 1.0))

    return {
        "n_dev": n_dev,
        "rmse_va_nocal": rmse_va_nocal,
        "rmse_va_mean": float(np.mean(rmse_va_trials)),
        "rmse_va_std": float(np.std(rmse_va_trials)),
        "rmse_a_nocal": rmse_a_nocal,
        "rmse_a_mean": float(np.mean(rmse_a_trials)),
        "delta_pct": float((np.mean(rmse_va_trials) - rmse_va_nocal) / rmse_va_nocal * 100),
        "slope_a_mean": float(np.mean(slopes_a)),
        "slope_a_std": float(np.std(slopes_a)),
    }


def main():
    DATASETS = [
        {
            "name": "jpn_hotel (Qwen3, σ_ratio=0.80)",
            "run_dir": Path("outputs/runs/20260319_021529_w3q_quantile_off_seed42"),
            "data_dir": Path("data/DimABSA2026/task-dataset/track_a/subtask_1/jpn"),
            "dev_gold": "jpn_hotel_dev_task1.jsonl",
            "test_gold": "jpn_hotel_test_task1.jsonl",
            "mode": "dev_test",
        },
        {
            "name": "eng_restaurant (Qwen3, split-half)",
            "run_dir": Path("outputs/runs/20260318_111953_official_aligned_qwen3_eng_restaurant_baseline_seed42"),
            "data_dir": Path("data/DimABSA2026/task-dataset/track_a/subtask_1/eng"),
            "dev_gold": "eng_restaurant_dev_task1.jsonl",
            "mode": "split_half",
        },
        {
            "name": "zho_laptop (Qwen3, split-half)",
            "run_dir": Path("outputs/runs/20260318_111954_official_aligned_qwen3_zho_laptop_baseline_seed42"),
            "data_dir": Path("data/DimABSA2026/task-dataset/track_a/subtask_1/zho"),
            "dev_gold": "zho_laptop_dev_task1.jsonl",
            "mode": "split_half",
        },
    ]

    for ds in DATASETS:
        RUN_DIR = ds["run_dir"]
        DATA_DIR = ds["data_dir"]

        if ds.get("mode") == "split_half":
            dev_pred = load_preds(RUN_DIR / "predictions_dev.jsonl")
            dev_gold_data = load_preds(DATA_DIR / ds["dev_gold"])
            all_merged = merge(dev_pred, dev_gold_data)
            np.random.seed(42)
            idx = np.random.permutation(len(all_merged))
            half = len(all_merged) // 2
            dev_all = [all_merged[i] for i in idx[:half]]
            test_all = [all_merged[i] for i in idx[half:]]
        else:
            dev_pred = load_preds(RUN_DIR / "predictions_dev.jsonl")
            test_pred = load_preds(RUN_DIR / "predictions_test.jsonl")
            dev_gold_data = load_preds(DATA_DIR / ds["dev_gold"])
            test_gold_data = load_preds(DATA_DIR / ds["test_gold"])
            dev_all = merge(dev_pred, dev_gold_data)
            test_all = merge(test_pred, test_gold_data)

        test_ap = np.array([p["a_pred"] for p in test_all])
        test_at = np.array([p["a_true"] for p in test_all])
        sigma_ratio = test_ap.std() / test_at.std()

        print(f"\n{'='*60}")
        print(f"{ds['name']}")
        print(f"Dev: {len(dev_all)}, Test: {len(test_all)}, σ_ratio_a: {sigma_ratio:.3f}")
        print(f"{'='*60}")

        max_dev = len(dev_all)
        n_devs = sorted(set([20, 40, 60, 80, 100, 140, 180, 220, max_dev]))
        n_devs = [n for n in n_devs if n <= max_dev]

        for name, cls, kw in [
            ("OLS", OLSCalibrator, {}),
            ("ReliabilityGated", ReliabilityGatedCalibrator, {}),
            ("MeanShift", MeanShiftCalibrator, {}),
        ]:
            print(f"\n--- {name} ---")
            print(f"{'n_dev':>6s} {'RMSE_VA_cal':>12s} {'RMSE_VA_nocal':>14s} {'Δ%':>8s} {'slope_a':>10s}")
            print("-" * 55)
            for n in n_devs:
                np.random.seed(42)
                r = evaluate_with_subsample(dev_all, test_all, n, cls, n_trials=50, **kw)
                print(f"{r['n_dev']:6d} {r['rmse_va_mean']:12.4f} {r['rmse_va_nocal']:14.4f} "
                      f"{r['delta_pct']:+8.2f}% {r['slope_a_mean']:8.4f}±{r['slope_a_std']:.4f}")


if __name__ == "__main__":
    main()
