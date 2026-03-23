"""Diagnostic analysis of V/A dimension collapse in affective regression.

This script analyzes why Arousal dimension suffers more from prediction collapse
than Valence dimension across multiple datasets.

Usage: PYTHONPATH=. python scripts/diagnose_va_collapse.py
"""
import json
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Core 4 datasets with existing model predictions
DATASETS = [
    {
        "name": "ZHO env",
        "lang": "zho",
        "domain": "environmental_protection",
        "track": "B",
        "gold_dev": "data/DimABSA2026/task-dataset/track_b/subtask_1/zho/zho_environmental_protection_dev_task1.jsonl",
        "gold_test": "data/DimABSA2026/task-dataset/track_b/subtask_1/zho/zho_environmental_protection_test_task1.jsonl",
        "pred_dev": "outputs/runs/20260228_075507_d18d_arousal_amplify/predictions_dev.jsonl",
        "pred_test": "outputs/runs/20260228_075507_d18d_arousal_amplify/predictions_test.jsonl",
        "ols_coefs": (0.4901, 0.8905, 2.6104, 0.5072),  # V_int, V_slope, A_int, A_slope
    },
    {
        "name": "JPN hotel",
        "lang": "jpn",
        "domain": "hotel",
        "track": "A",
        "gold_dev": "data/DimABSA2026/task-dataset/track_a/subtask_1/jpn/jpn_hotel_dev_task1.jsonl",
        "gold_test": "data/DimABSA2026/task-dataset/track_a/subtask_1/jpn/jpn_hotel_test_task1.jsonl",
        "pred_dev": "outputs/runs/20260228_111438_d18i_jpn_hotel_baseline/predictions_dev.jsonl",
        "pred_test": "outputs/runs/20260228_111438_d18i_jpn_hotel_baseline/predictions_test.jsonl",
        "ols_coefs": (-0.2728, 1.0322, -1.1706, 1.1615),
    },
    {
        "name": "ENG rest",
        "lang": "eng",
        "domain": "restaurant",
        "track": "A",
        "gold_dev": "data/DimABSA2026/task-dataset/track_a/subtask_1/eng/eng_restaurant_dev_task1.jsonl",
        "gold_test": "data/DimABSA2026/task-dataset/track_a/subtask_1/eng/eng_restaurant_test_task1.jsonl",
        "pred_dev": "outputs/runs/20260228_111425_d18g_eng_rest_baseline/predictions_dev.jsonl",
        "pred_test": "outputs/runs/20260228_111425_d18g_eng_rest_baseline/predictions_test.jsonl",
        "ols_coefs": (0.5255, 0.8582, 1.4996, 0.7149),
    },
    {
        "name": "ENG env",
        "lang": "eng",
        "domain": "environmental_protection",
        "track": "B",
        "gold_dev": "data/DimABSA2026/task-dataset/track_b/subtask_1/eng/eng_environmental_protection_dev_task1.jsonl",
        "gold_test": "data/DimABSA2026/task-dataset/track_b/subtask_1/eng/eng_environmental_protection_test_task1.jsonl",
        "pred_dev": "outputs/runs/20260228_111455_d18k_eng_env_baseline/predictions_dev.jsonl",
        "pred_test": "outputs/runs/20260228_111455_d18k_eng_env_baseline/predictions_test.jsonl",
        "ols_coefs": (1.6691, 0.6125, 4.3282, 0.3021),
    },
]

REPORTS_DIR = Path("reports")
FIG_DIR = REPORTS_DIR / "figures"
DIAG_CSV = REPORTS_DIR / "diagnosis_va_collapse.csv"
DIAG_MD = REPORTS_DIR / "diagnosis_va_collapse.md"


def load_va(path):
    """Load V, A arrays from JSONL."""
    vs, as_ = [], []
    for line in open(path):
        rec = json.loads(line)
        for av in rec.get("Aspect_VA", []):
            v, a = av["VA"].split("#")
            vs.append(float(v))
            as_.append(float(a))
    return np.array(vs), np.array(as_)


def invert_ols(cal_v, cal_a, ols_coefs):
    """Invert OLS calibration to recover raw predictions."""
    v_int, v_slope, a_int, a_slope = ols_coefs
    raw_v = (cal_v - v_int) / v_slope
    raw_a = (cal_a - a_int) / a_slope
    return raw_v, raw_a


def compute_stats(pred, gold):
    """Compute comprehensive statistics for a dimension."""
    return {
        "mean_pred": float(pred.mean()),
        "std_pred": float(pred.std()),
        "mean_gold": float(gold.mean()),
        "std_gold": float(gold.std()),
        "std_ratio": float(pred.std() / gold.std() * 100),
        "rmse": float(np.sqrt(np.mean((pred - gold) ** 2))),
        "mae": float(np.mean(np.abs(pred - gold))),
        "corr": float(np.corrcoef(pred, gold)[0, 1]) if pred.std() > 1e-8 else 0.0,
        "skew_pred": float(np.mean(((pred - pred.mean()) / pred.std()) ** 3)) if pred.std() > 1e-8 else 0.0,
        "skew_gold": float(np.mean(((gold - gold.mean()) / gold.std()) ** 3)) if gold.std() > 1e-8 else 0.0,
        "kurt_pred": float(np.mean(((pred - pred.mean()) / pred.std()) ** 4)) if pred.std() > 1e-8 else 0.0,
        "kurt_gold": float(np.mean(((gold - gold.mean()) / gold.std()) ** 4)) if gold.std() > 1e-8 else 0.0,
        "range_pred": f"{pred.min():.2f}-{pred.max():.2f}",
        "range_gold": f"{gold.min():.2f}-{gold.max():.2f}",
    }


def analyze_one_dataset(ds):
    """Analyze V/A collapse for one dataset."""
    name = ds["name"]
    print(f"\n{'='*70}")
    print(f"  {name}")
    print(f"{'='*70}")

    # Load data
    dev_gold_v, dev_gold_a = load_va(ds["gold_dev"])
    test_gold_v, test_gold_a = load_va(ds["gold_test"])

    test_cal_v, test_cal_a = load_va(ds["pred_test"])
    test_raw_v, test_raw_a = invert_ols(test_cal_v, test_cal_a, ds["ols_coefs"])

    print(f"  Test samples: {len(test_gold_v)}")

    # Compute stats for V dimension
    v_raw_stats = compute_stats(test_raw_v, test_gold_v)
    v_cal_stats = compute_stats(test_cal_v, test_gold_v)

    # Compute stats for A dimension
    a_raw_stats = compute_stats(test_raw_a, test_gold_a)
    a_cal_stats = compute_stats(test_cal_a, test_gold_a)

    # Print summary
    print(f"\n  Valence (V):")
    print(f"    Gold: mean={v_raw_stats['mean_gold']:.3f}, std={v_raw_stats['std_gold']:.3f}")
    print(f"    Raw:  mean={v_raw_stats['mean_pred']:.3f}, std={v_raw_stats['std_pred']:.3f}, ratio={v_raw_stats['std_ratio']:.1f}%")
    print(f"    Cal:  mean={v_cal_stats['mean_pred']:.3f}, std={v_cal_stats['std_pred']:.3f}, ratio={v_cal_stats['std_ratio']:.1f}%")
    print(f"    Collapse: raw→cal = {v_raw_stats['std_ratio']:.1f}% → {v_cal_stats['std_ratio']:.1f}% (Δ={v_cal_stats['std_ratio']-v_raw_stats['std_ratio']:.1f}pp)")

    print(f"\n  Arousal (A):")
    print(f"    Gold: mean={a_raw_stats['mean_gold']:.3f}, std={a_raw_stats['std_gold']:.3f}")
    print(f"    Raw:  mean={a_raw_stats['mean_pred']:.3f}, std={a_raw_stats['std_pred']:.3f}, ratio={a_raw_stats['std_ratio']:.1f}%")
    print(f"    Cal:  mean={a_cal_stats['mean_pred']:.3f}, std={a_cal_stats['std_pred']:.3f}, ratio={a_cal_stats['std_ratio']:.1f}%")
    print(f"    Collapse: raw→cal = {a_raw_stats['std_ratio']:.1f}% → {a_cal_stats['std_ratio']:.1f}% (Δ={a_cal_stats['std_ratio']-a_raw_stats['std_ratio']:.1f}pp)")

    print(f"\n  V vs A comparison:")
    print(f"    Raw std_ratio:  V={v_raw_stats['std_ratio']:.1f}% vs A={a_raw_stats['std_ratio']:.1f}% (diff={v_raw_stats['std_ratio']-a_raw_stats['std_ratio']:.1f}pp)")
    print(f"    Cal std_ratio:  V={v_cal_stats['std_ratio']:.1f}% vs A={a_cal_stats['std_ratio']:.1f}% (diff={v_cal_stats['std_ratio']-a_cal_stats['std_ratio']:.1f}pp)")
    print(f"    Raw correlation: V={v_raw_stats['corr']:.3f} vs A={a_raw_stats['corr']:.3f}")
    print(f"    Cal correlation: V={v_cal_stats['corr']:.3f} vs A={a_cal_stats['corr']:.3f}")

    return {
        "dataset": name,
        "lang": ds["lang"],
        "domain": ds["domain"],
        "track": ds["track"],
        "n_test": len(test_gold_v),
        # V stats
        "v_gold_mean": v_raw_stats["mean_gold"],
        "v_gold_std": v_raw_stats["std_gold"],
        "v_raw_std": v_raw_stats["std_pred"],
        "v_raw_std_ratio": v_raw_stats["std_ratio"],
        "v_cal_std": v_cal_stats["std_pred"],
        "v_cal_std_ratio": v_cal_stats["std_ratio"],
        "v_collapse_delta": v_cal_stats["std_ratio"] - v_raw_stats["std_ratio"],
        "v_raw_corr": v_raw_stats["corr"],
        "v_cal_corr": v_cal_stats["corr"],
        "v_raw_rmse": v_raw_stats["rmse"],
        "v_cal_rmse": v_cal_stats["rmse"],
        # A stats
        "a_gold_mean": a_raw_stats["mean_gold"],
        "a_gold_std": a_raw_stats["std_gold"],
        "a_raw_std": a_raw_stats["std_pred"],
        "a_raw_std_ratio": a_raw_stats["std_ratio"],
        "a_cal_std": a_cal_stats["std_pred"],
        "a_cal_std_ratio": a_cal_stats["std_ratio"],
        "a_collapse_delta": a_cal_stats["std_ratio"] - a_raw_stats["std_ratio"],
        "a_raw_corr": a_raw_stats["corr"],
        "a_cal_corr": a_cal_stats["corr"],
        "a_raw_rmse": a_raw_stats["rmse"],
        "a_cal_rmse": a_cal_stats["rmse"],
        # V vs A
        "va_raw_std_diff": v_raw_stats["std_ratio"] - a_raw_stats["std_ratio"],
        "va_cal_std_diff": v_cal_stats["std_ratio"] - a_cal_stats["std_ratio"],
        "va_raw_corr_diff": v_raw_stats["corr"] - a_raw_stats["corr"],
    }


def plot_collapse_comparison(results):
    """Plot V vs A collapse comparison across datasets."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    datasets = [r["dataset"] for r in results]

    # Figure 1: std_ratio comparison (raw vs calibrated)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    x = np.arange(len(datasets))
    width = 0.35

    # Raw std_ratio
    ax = axes[0]
    v_raw = [r["v_raw_std_ratio"] for r in results]
    a_raw = [r["a_raw_std_ratio"] for r in results]
    ax.bar(x - width/2, v_raw, width, label="V (Valence)", color="#2ecc71")
    ax.bar(x + width/2, a_raw, width, label="A (Arousal)", color="#e74c3c")
    ax.axhline(100, color="gray", linestyle="--", linewidth=1, alpha=0.5, label="100% (perfect)")
    ax.set_ylabel("σ_pred / σ_gold (%)")
    ax.set_title("Raw Predictions (before calibration)")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=15, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Calibrated std_ratio
    ax = axes[1]
    v_cal = [r["v_cal_std_ratio"] for r in results]
    a_cal = [r["a_cal_std_ratio"] for r in results]
    ax.bar(x - width/2, v_cal, width, label="V (Valence)", color="#2ecc71")
    ax.bar(x + width/2, a_cal, width, label="A (Arousal)", color="#e74c3c")
    ax.axhline(100, color="gray", linestyle="--", linewidth=1, alpha=0.5, label="100% (perfect)")
    ax.set_ylabel("σ_pred / σ_gold (%)")
    ax.set_title("After OLS Calibration")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=15, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_collapse_va_comparison.png", dpi=150, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_collapse_va_comparison.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Collapse delta (raw → calibrated)
    fig, ax = plt.subplots(figsize=(10, 6))
    v_delta = [r["v_collapse_delta"] for r in results]
    a_delta = [r["a_collapse_delta"] for r in results]
    ax.bar(x - width/2, v_delta, width, label="V (Valence)", color="#2ecc71")
    ax.bar(x + width/2, a_delta, width, label="A (Arousal)", color="#e74c3c")
    ax.axhline(0, color="black", linestyle="-", linewidth=1)
    ax.set_ylabel("Δ std_ratio (cal - raw, pp)")
    ax.set_title("Distribution Collapse Caused by OLS Calibration")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=15, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_collapse_delta.png", dpi=150, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_collapse_delta.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Correlation comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    v_corr = [r["v_raw_corr"] for r in results]
    a_corr = [r["a_raw_corr"] for r in results]
    ax.bar(x - width/2, v_corr, width, label="V (Valence)", color="#2ecc71")
    ax.bar(x + width/2, a_corr, width, label="A (Arousal)", color="#e74c3c")
    ax.set_ylabel("Pearson Correlation (raw pred vs gold)")
    ax.set_title("V vs A: Prediction Reliability")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=15, ha="right")
    ax.set_ylim(0, 1.0)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_correlation_va.png", dpi=150, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_correlation_va.pdf", bbox_inches="tight")
    plt.close(fig)

    print(f"\n✓ Saved figures to {FIG_DIR}/")


def export_results(results):
    """Export results to CSV and Markdown."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # CSV export
    fieldnames = list(results[0].keys())
    with DIAG_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    # Markdown export
    lines = [
        "# Diagnostic Analysis: V vs A Dimension Collapse",
        "",
        "## Summary Statistics",
        "",
        "| Dataset | Lang | Domain | V raw% | V cal% | V Δ | A raw% | A cal% | A Δ | V-A diff (raw) | V-A diff (cal) |",
        "|---------|------|--------|--------|--------|-----|--------|--------|-----|----------------|----------------|",
    ]

    for r in results:
        lines.append(
            f"| {r['dataset']} | {r['lang']} | {r['domain']} | "
            f"{r['v_raw_std_ratio']:.1f} | {r['v_cal_std_ratio']:.1f} | {r['v_collapse_delta']:.1f} | "
            f"{r['a_raw_std_ratio']:.1f} | {r['a_cal_std_ratio']:.1f} | {r['a_collapse_delta']:.1f} | "
            f"{r['va_raw_std_diff']:.1f} | {r['va_cal_std_diff']:.1f} |"
        )

    lines.extend([
        "",
        "## Key Findings",
        "",
        f"### 1. Raw Predictions (before calibration)",
        "",
    ])

    avg_v_raw = np.mean([r["v_raw_std_ratio"] for r in results])
    avg_a_raw = np.mean([r["a_raw_std_ratio"] for r in results])
    lines.append(f"- Average V std_ratio: {avg_v_raw:.1f}%")
    lines.append(f"- Average A std_ratio: {avg_a_raw:.1f}%")
    lines.append(f"- **V is {avg_v_raw - avg_a_raw:.1f}pp higher than A** (V preserves distribution better)")
    lines.append("")

    lines.extend([
        f"### 2. After OLS Calibration",
        "",
    ])

    avg_v_cal = np.mean([r["v_cal_std_ratio"] for r in results])
    avg_a_cal = np.mean([r["a_cal_std_ratio"] for r in results])
    lines.append(f"- Average V std_ratio: {avg_v_cal:.1f}%")
    lines.append(f"- Average A std_ratio: {avg_a_cal:.1f}%")
    lines.append(f"- **V is {avg_v_cal - avg_a_cal:.1f}pp higher than A** (gap widens after calibration)")
    lines.append("")

    lines.extend([
        f"### 3. Collapse Caused by Calibration",
        "",
    ])

    avg_v_delta = np.mean([r["v_collapse_delta"] for r in results])
    avg_a_delta = np.mean([r["a_collapse_delta"] for r in results])
    lines.append(f"- Average V collapse: {avg_v_delta:.1f}pp")
    lines.append(f"- Average A collapse: {avg_a_delta:.1f}pp")
    lines.append(f"- **A suffers {avg_a_delta - avg_v_delta:.1f}pp more collapse than V**")
    lines.append("")

    lines.extend([
        f"### 4. Correlation (Prediction Reliability)",
        "",
    ])

    avg_v_corr = np.mean([r["v_raw_corr"] for r in results])
    avg_a_corr = np.mean([r["a_raw_corr"] for r in results])
    lines.append(f"- Average V correlation: {avg_v_corr:.3f}")
    lines.append(f"- Average A correlation: {avg_a_corr:.3f}")
    lines.append(f"- **V has {avg_v_corr - avg_a_corr:.3f} higher correlation** (more reliable predictions)")
    lines.append("")

    DIAG_MD.write_text("\n".join(lines), encoding="utf-8")

    print(f"\n✓ Saved results:")
    print(f"  - {DIAG_CSV}")
    print(f"  - {DIAG_MD}")


if __name__ == "__main__":
    results = []
    for ds in DATASETS:
        result = analyze_one_dataset(ds)
        results.append(result)

    plot_collapse_comparison(results)
    export_results(results)

    print(f"\n{'='*70}")
    print("  Analysis Complete")
    print(f"{'='*70}")

