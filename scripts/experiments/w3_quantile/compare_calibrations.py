#!/usr/bin/env python3
"""对比不同 calibration 策略对 arousal collapse 的影响。

用法:
  python scripts/experiments/w3_quantile/compare_calibrations.py

使用 quantile_off 的 dev/test predictions，离线测试各种校准策略。
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import json
import numpy as np
from pathlib import Path
from src.train.calibration import (
    OLSCalibrator, MeanShiftCalibrator, ConstrainedCalibrator,
    RidgeToIdentityCalibrator, ReliabilityGatedCalibrator, TriAnchorCalibrator,
    AdaptiveCalibrator,
)

DATASETS = [
    {
        "name": "jpn_hotel (Qwen3, w3q_off)",
        "run_dir": Path("outputs/runs/20260319_021529_w3q_quantile_off_seed42"),
        "data_dir": Path("data/DimABSA2026/task-dataset/track_a/subtask_1/jpn"),
        "dev_gold": "jpn_hotel_dev_task1.jsonl",
        "test_gold": "jpn_hotel_test_task1.jsonl",
        "mode": "dev_test",
    },
    {
        "name": "jpn_hotel (Qwen3, official)",
        "run_dir": Path("outputs/runs/20260318_111926_official_aligned_qwen3_jpn_hotel_baseline_seed42"),
        "data_dir": Path("data/DimABSA2026/task-dataset/track_a/subtask_1/jpn"),
        "dev_gold": "jpn_hotel_dev_task1.jsonl",
        "mode": "split_half",
    },
    {
        "name": "eng_restaurant (Qwen3, official)",
        "run_dir": Path("outputs/runs/20260318_111953_official_aligned_qwen3_eng_restaurant_baseline_seed42"),
        "data_dir": Path("data/DimABSA2026/task-dataset/track_a/subtask_1/eng"),
        "dev_gold": "eng_restaurant_dev_task1.jsonl",
        "mode": "split_half",
    },
    {
        "name": "zho_laptop (Qwen3, official)",
        "run_dir": Path("outputs/runs/20260318_111954_official_aligned_qwen3_zho_laptop_baseline_seed42"),
        "data_dir": Path("data/DimABSA2026/task-dataset/track_a/subtask_1/zho"),
        "dev_gold": "zho_laptop_dev_task1.jsonl",
        "mode": "split_half",
    },
    {
        "name": "jpn_finance (Qwen3, official)",
        "run_dir": Path("outputs/runs/20260319_025346_official_aligned_qwen3_jpn_finance_baseline_seed42"),
        "data_dir": Path("data/DimABSA2026/task-dataset/track_a/subtask_1/jpn"),
        "dev_gold": "jpn_finance_dev_task1.jsonl",
        "mode": "split_half",
    },
]


def load_preds(path):
    """Load submission-format predictions, return list of (id, aspect, v, a)."""
    records = []
    with open(path) as f:
        for line in f:
            obj = json.loads(line)
            for item in obj["Aspect_VA"]:
                v_str, a_str = item["VA"].split("#")
                records.append({
                    "id": obj["ID"],
                    "aspect": item["Aspect"],
                    "v": float(v_str),
                    "a": float(a_str),
                })
    return records


def load_gold(data_path):
    """Load gold JSONL with VA values."""
    records = []
    with open(data_path) as f:
        for line in f:
            obj = json.loads(line)
            for asp in obj.get("Aspect", []):
                va = obj.get("Aspect_VA", [])
                # Find matching VA
                for item in va:
                    if item["Aspect"] == asp:
                        v_str, a_str = item["VA"].split("#")
                        records.append({
                            "id": obj["ID"],
                            "aspect": asp,
                            "v": float(v_str),
                            "a": float(a_str),
                        })
    return records


def merge_pred_gold(pred_records, gold_records):
    """Merge predictions with gold by (id, aspect) key."""
    gold_map = {}
    for g in gold_records:
        gold_map[(g["id"], g["aspect"])] = g
    merged = []
    for p in pred_records:
        key = (p["id"], p["aspect"])
        if key in gold_map:
            g = gold_map[key]
            merged.append({
                "v_pred": p["v"], "a_pred": p["a"],
                "v_true": g["v"], "a_true": g["a"],
            })
    return merged


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def pcc(a, b):
    if a.std() < 1e-8 or b.std() < 1e-8:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


class AnomalyPreservingCalibrator:
    """Z-score normalization: cal = μ_gold + (pred - μ_pred) × (σ_gold / σ_pred)."""
    def __init__(self):
        self.mu_pred = 0.0
        self.mu_gold = 0.0
        self.scale = 1.0

    def fit(self, pred, gold):
        self.mu_pred = float(pred.mean())
        self.mu_gold = float(gold.mean())
        std_pred = float(pred.std())
        std_gold = float(gold.std())
        self.scale = std_gold / max(std_pred, 1e-8)
        return self

    def transform(self, pred):
        return self.mu_gold + (pred - self.mu_pred) * self.scale

    def get_params(self):
        return {"method": "anomaly_preserving", "mu_pred": self.mu_pred,
                "mu_gold": self.mu_gold, "scale": self.scale}


def evaluate_calibration(dev_preds, test_preds, calib_v, calib_a, name):
    """Fit on dev, evaluate on test."""
    # Dev arrays
    dev_vp = np.array([p["v_pred"] for p in dev_preds])
    dev_ap = np.array([p["a_pred"] for p in dev_preds])
    dev_vt = np.array([p["v_true"] for p in dev_preds])
    dev_at = np.array([p["a_true"] for p in dev_preds])

    # Test arrays
    test_vp = np.array([p["v_pred"] for p in test_preds])
    test_ap = np.array([p["a_pred"] for p in test_preds])
    test_vt = np.array([p["v_true"] for p in test_preds])
    test_at = np.array([p["a_true"] for p in test_preds])

    # Fit on dev
    if calib_v is not None:
        calib_v.fit(dev_vp, dev_vt)
        cal_test_v = np.clip(calib_v.transform(test_vp), 1.0, 9.0)
    else:
        cal_test_v = test_vp

    if calib_a is not None:
        calib_a.fit(dev_ap, dev_at)
        cal_test_a = np.clip(calib_a.transform(test_ap), 1.0, 9.0)
    else:
        cal_test_a = test_ap

    # Metrics
    rmse_v = rmse(cal_test_v, test_vt)
    rmse_a = rmse(cal_test_a, test_at)
    rmse_va = float(np.sqrt(rmse_v**2 + rmse_a**2))
    pcc_a = pcc(cal_test_a, test_at)
    std_pred_a = float(cal_test_a.std())
    std_gold_a = float(test_at.std())
    std_gap_a = abs(std_pred_a - std_gold_a)
    std_ratio_a = std_pred_a / max(std_gold_a, 1e-8)

    return {
        "name": name,
        "rmse_v": rmse_v,
        "rmse_a": rmse_a,
        "rmse_va": rmse_va,
        "pcc_a": pcc_a,
        "std_pred_a": std_pred_a,
        "std_gold_a": std_gold_a,
        "std_gap_a": std_gap_a,
        "std_ratio_a": std_ratio_a,
    }


def main():
    for ds in DATASETS:
        DATA_DIR = ds["data_dir"]
        RUN_DIR = ds["run_dir"]
        mode = ds.get("mode", "dev_test")

        if mode == "dev_test":
            dev_pred_records = load_preds(RUN_DIR / "predictions_dev.jsonl")
            test_pred_records = load_preds(RUN_DIR / "predictions_test.jsonl")
            dev_gold = load_preds(DATA_DIR / ds["dev_gold"])
            test_gold = load_preds(DATA_DIR / ds["test_gold"])
            dev_preds = merge_pred_gold(dev_pred_records, dev_gold)
            test_preds = merge_pred_gold(test_pred_records, test_gold)
            label = f"Dev: {len(dev_preds)}, Test: {len(test_preds)}"
        else:
            # split_half: split dev into fit/eval halves
            dev_pred_records = load_preds(RUN_DIR / "predictions_dev.jsonl")
            dev_gold = load_preds(DATA_DIR / ds["dev_gold"])
            all_preds = merge_pred_gold(dev_pred_records, dev_gold)
            if not all_preds:
                print(f"\nSkipping {ds['name']}: no matched samples")
                continue
            np.random.seed(42)
            idx = np.random.permutation(len(all_preds))
            half = len(all_preds) // 2
            dev_preds = [all_preds[i] for i in idx[:half]]
            test_preds = [all_preds[i] for i in idx[half:]]
            label = f"Split-half: {len(dev_preds)} fit / {len(test_preds)} eval"

        print(f"\n{'='*105}")
        print(f"Dataset: {ds['name']}  |  {label}")
        print(f"{'='*105}")

        strategies = [
            ("no_calib", None, None),
            ("ols_both", OLSCalibrator(), OLSCalibrator()),
            ("ols_v_only", OLSCalibrator(), None),
            ("anomaly_preserving_both", AnomalyPreservingCalibrator(), AnomalyPreservingCalibrator()),
            ("ols_v_anomaly_a", OLSCalibrator(), AnomalyPreservingCalibrator()),
            ("constrained_s1.0", ConstrainedCalibrator(s_min=1.0), ConstrainedCalibrator(s_min=1.0)),
            ("mean_shift_both", MeanShiftCalibrator(), MeanShiftCalibrator()),
            ("ridge_identity_both", RidgeToIdentityCalibrator(lam=5.0), RidgeToIdentityCalibrator(lam=5.0)),
            ("reliability_gated", ReliabilityGatedCalibrator(), ReliabilityGatedCalibrator()),
            ("tri_anchor", TriAnchorCalibrator(), TriAnchorCalibrator()),
            ("adaptive", AdaptiveCalibrator(), AdaptiveCalibrator()),
        ]

        results = []
        for name, cv, ca in strategies:
            r = evaluate_calibration(dev_preds, test_preds, cv, ca, name)
            results.append(r)

        print(f"{'Strategy':<30s} {'RMSE_VA':>8s} {'RMSE_V':>8s} {'RMSE_A':>8s} {'PCC_A':>7s} {'σ_A':>6s} {'σ_gold':>7s} {'gap_A':>7s} {'ratio':>6s}")
        print("-" * 105)
        for r in sorted(results, key=lambda x: x["rmse_va"]):
            print(f"{r['name']:<30s} {r['rmse_va']:8.4f} {r['rmse_v']:8.4f} {r['rmse_a']:8.4f} "
                  f"{r['pcc_a']:7.4f} {r['std_pred_a']:6.3f} {r['std_gold_a']:7.3f} "
                  f"{r['std_gap_a']:7.4f} {r['std_ratio_a']:6.3f}")


if __name__ == "__main__":
    main()
