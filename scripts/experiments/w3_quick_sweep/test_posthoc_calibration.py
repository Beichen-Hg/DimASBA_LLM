#!/usr/bin/env python3
"""
Post-hoc calibration 快速测试 — 在 W1+W2 的 dev 上拟合，test 上评估。
对比多种 calibration 方法对 A-collapse 的改善效果。

用法:
  python scripts/experiments/w3_quick_sweep/test_posthoc_calibration.py
"""

import json
import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.train.calibration import make_calibrator
from src.eval.metrics_va import rmse_va, rmse_v, rmse_a, pcc_v, pcc_a

EVAL_DIR = PROJECT_ROOT / "outputs" / "evals" / "qwen3_w123_main_table" / "w1_w2"
DATASETS = ["jpn_hotel", "eng_restaurant", "zho_laptop"]

# 数据集的 gold 文件路径
GOLD_PATHS = {
    "jpn_hotel": {
        "dev": "data/DimABSA2026/task-dataset/track_a/subtask_1/jpn/jpn_hotel_dev_task1.jsonl",
        "test": "data/DimABSA2026/task-dataset/track_a/subtask_1/jpn/jpn_hotel_test_task1.jsonl",
    },
    "eng_restaurant": {
        "dev": "data/DimABSA2026/task-dataset/track_a/subtask_1/eng/eng_restaurant_dev_task1.jsonl",
        "test": "data/DimABSA2026/task-dataset/track_a/subtask_1/eng/eng_restaurant_test_task1.jsonl",
    },
    "zho_laptop": {
        "dev": "data/DimABSA2026/task-dataset/track_a/subtask_1/zho/zho_laptop_dev_task1.jsonl",
        "test": "data/DimABSA2026/task-dataset/track_a/subtask_1/zho/zho_laptop_test_task1.jsonl",
    },
}

CALIBRATION_METHODS = [
    ("none", {}),
    ("ols", {}),
    ("mean_shift", {}),
    ("constrained", {"s_min": 0.8}),
    ("constrained_1.0", {"s_min": 1.0}),
    ("ridge_to_identity", {"lam": 1.0}),
    ("ridge_to_identity_cv", {}),
    ("reliability_gated", {}),
    ("tri_anchor", {}),
]


def parse_predictions(pred_path: Path):
    """Parse prediction JSONL → dict[aspect_key] = (v, a)."""
    preds = {}
    for line in pred_path.read_text().strip().split("\n"):
        obj = json.loads(line)
        sid = obj["ID"]
        for item in obj["Aspect_VA"]:
            aspect = item["Aspect"]
            v_str, a_str = item["VA"].split("#")
            key = f"{sid}||{aspect}"
            preds[key] = (float(v_str), float(a_str))
    return preds


def parse_gold(gold_path: Path):
    """Parse gold JSONL → dict[aspect_key] = (v, a)."""
    golds = {}
    for line in gold_path.read_text().strip().split("\n"):
        obj = json.loads(line)
        sid = obj["ID"]
        aspects = obj.get("Aspect", [])
        va_list = obj.get("Aspect_VA", [])
        for item in va_list:
            aspect = item["Aspect"]
            v_str, a_str = item["VA"].split("#")
            key = f"{sid}||{aspect}"
            golds[key] = (float(v_str), float(a_str))
    return golds


def align_pred_gold(preds, golds):
    """Align predictions and gold by key → (pred_v, pred_a, gold_v, gold_a) arrays."""
    keys = sorted(set(preds.keys()) & set(golds.keys()))
    pred_v = np.array([preds[k][0] for k in keys])
    pred_a = np.array([preds[k][1] for k in keys])
    gold_v = np.array([golds[k][0] for k in keys])
    gold_a = np.array([golds[k][1] for k in keys])
    return pred_v, pred_a, gold_v, gold_a


def evaluate(pred_v, pred_a, gold_v, gold_a):
    """Compute metrics."""
    rv = float(np.sqrt(np.mean((pred_v - gold_v) ** 2)))
    ra = float(np.sqrt(np.mean((pred_a - gold_a) ** 2)))
    rva = float(np.sqrt(rv ** 2 + ra ** 2))
    pv = float(np.corrcoef(pred_v, gold_v)[0, 1]) if pred_v.std() > 1e-8 else 0.0
    pa = float(np.corrcoef(pred_a, gold_a)[0, 1]) if pred_a.std() > 1e-8 else 0.0
    std_ratio_a = float(pred_a.std() / gold_a.std()) if gold_a.std() > 1e-8 else 0.0
    std_gap_a = float(abs(pred_a.std() - gold_a.std()))
    return {
        "rmse_va": rva, "rmse_v": rv, "rmse_a": ra,
        "pcc_v": pv, "pcc_a": pa,
        "std_ratio_a": std_ratio_a, "std_gap_a": std_gap_a,
        "pred_std_a": float(pred_a.std()), "gold_std_a": float(gold_a.std()),
    }


def main():
    print("=" * 90)
    print("Post-hoc Calibration 测试 (W1+W2 checkpoint)")
    print("在 dev 上拟合 calibrator，在 test 上评估")
    print("=" * 90)
    print()

    all_results = {}

    for ds in DATASETS:
        print(f"\n{'='*90}")
        print(f"数据集: {ds}")
        print(f"{'='*90}")

        # Load predictions and gold
        dev_pred = parse_predictions(EVAL_DIR / ds / "predictions_dev.jsonl")
        test_pred = parse_predictions(EVAL_DIR / ds / "predictions_test.jsonl")
        dev_gold = parse_gold(PROJECT_ROOT / GOLD_PATHS[ds]["dev"])
        test_gold = parse_gold(PROJECT_ROOT / GOLD_PATHS[ds]["test"])

        dev_pv, dev_pa, dev_gv, dev_ga = align_pred_gold(dev_pred, dev_gold)
        test_pv, test_pa, test_gv, test_ga = align_pred_gold(test_pred, test_gold)

        print(f"  dev: {len(dev_pv)} samples, test: {len(test_pv)} samples")
        print()

        header = f"  {'Method':<25} {'rmse_va':<10} {'rmse_a':<10} {'pcc_a':<10} {'std_ratio_a':<12} {'slope_v':<10} {'slope_a':<10}"
        print(header)
        print("  " + "-" * 85)

        ds_results = []

        for method_name, kwargs in CALIBRATION_METHODS:
            if method_name == "none":
                # No calibration
                cal_test_v = test_pv
                cal_test_a = test_pa
                slope_v, slope_a = 1.0, 1.0
            else:
                actual_method = method_name.replace("constrained_1.0", "constrained")
                actual_kwargs = kwargs.copy()
                if method_name == "constrained_1.0":
                    actual_kwargs["s_min"] = 1.0

                # Fit on dev, V and A separately
                cal_v = make_calibrator(actual_method, **actual_kwargs).fit(dev_pv, dev_gv)
                cal_a = make_calibrator(actual_method, **actual_kwargs).fit(dev_pa, dev_ga)

                cal_test_v = cal_v.transform(test_pv)
                cal_test_a = cal_a.transform(test_pa)

                slope_v = cal_v.get_params().get("slope", 1.0)
                slope_a = cal_a.get_params().get("slope", 1.0)

            # Clip to valid range
            cal_test_v = np.clip(cal_test_v, 1.0, 9.0)
            cal_test_a = np.clip(cal_test_a, 1.0, 9.0)

            metrics = evaluate(cal_test_v, cal_test_a, test_gv, test_ga)
            metrics["method"] = method_name
            metrics["slope_v"] = slope_v
            metrics["slope_a"] = slope_a
            ds_results.append(metrics)

            print(f"  {method_name:<25} {metrics['rmse_va']:<10.4f} {metrics['rmse_a']:<10.4f} "
                  f"{metrics['pcc_a']:<10.4f} {metrics['std_ratio_a']:<12.4f} "
                  f"{slope_v:<10.4f} {slope_a:<10.4f}")

        all_results[ds] = ds_results

    # Summary
    print(f"\n{'='*90}")
    print("Macro 汇总 (key3 平均)")
    print(f"{'='*90}")
    print()

    method_names = [m[0] for m in CALIBRATION_METHODS]
    header = f"  {'Method':<25} {'macro_rmse_va':<14} {'macro_rmse_a':<14} {'macro_pcc_a':<12} {'vs_none':<10}"
    print(header)
    print("  " + "-" * 75)

    none_macro = None
    for method_name in method_names:
        rmse_vas = []
        rmse_as = []
        pcc_as = []
        for ds in DATASETS:
            for r in all_results[ds]:
                if r["method"] == method_name:
                    rmse_vas.append(r["rmse_va"])
                    rmse_as.append(r["rmse_a"])
                    pcc_as.append(r["pcc_a"])
        macro_rva = np.mean(rmse_vas)
        macro_ra = np.mean(rmse_as)
        macro_pa = np.mean(pcc_as)

        if method_name == "none":
            none_macro = macro_rva
            vs_none = "—"
        else:
            imp = (none_macro - macro_rva) / none_macro * 100
            vs_none = f"{imp:+.2f}%"

        print(f"  {method_name:<25} {macro_rva:<14.4f} {macro_ra:<14.4f} {macro_pa:<12.4f} {vs_none:<10}")

    # Save
    out_path = PROJECT_ROOT / "outputs" / "logs" / "w3_quick_sweep" / "posthoc_calibration_results.json"
    json.dump(all_results, open(out_path, "w"), indent=2, default=str)
    print(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    main()
