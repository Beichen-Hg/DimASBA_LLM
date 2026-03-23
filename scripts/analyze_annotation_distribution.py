"""Analyze annotation distribution characteristics for V and A dimensions.

This script examines:
1. Distribution shape (skewness, kurtosis)
2. Range utilization (how well the 1-9 scale is used)
3. Annotation consistency (variance, entropy)
4. Bin distribution (histogram analysis)

Usage: PYTHONPATH=. python scripts/analyze_annotation_distribution.py
"""
import json
import csv
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Core 4 datasets
DATASETS = [
    {
        "name": "ZHO env",
        "lang": "zho",
        "domain": "environmental_protection",
        "track": "B",
        "gold_dev": "data/DimABSA2026/task-dataset/track_b/subtask_1/zho/zho_environmental_protection_dev_task1.jsonl",
        "gold_test": "data/DimABSA2026/task-dataset/track_b/subtask_1/zho/zho_environmental_protection_test_task1.jsonl",
    },
    {
        "name": "JPN hotel",
        "lang": "jpn",
        "domain": "hotel",
        "track": "A",
        "gold_dev": "data/DimABSA2026/task-dataset/track_a/subtask_1/jpn/jpn_hotel_dev_task1.jsonl",
        "gold_test": "data/DimABSA2026/task-dataset/track_a/subtask_1/jpn/jpn_hotel_test_task1.jsonl",
    },
    {
        "name": "ENG rest",
        "lang": "eng",
        "domain": "restaurant",
        "track": "A",
        "gold_dev": "data/DimABSA2026/task-dataset/track_a/subtask_1/eng/eng_restaurant_dev_task1.jsonl",
        "gold_test": "data/DimABSA2026/task-dataset/track_a/subtask_1/eng/eng_restaurant_test_task1.jsonl",
    },
    {
        "name": "ENG env",
        "lang": "eng",
        "domain": "environmental_protection",
        "track": "B",
        "gold_dev": "data/DimABSA2026/task-dataset/track_b/subtask_1/eng/eng_environmental_protection_dev_task1.jsonl",
        "gold_test": "data/DimABSA2026/task-dataset/track_b/subtask_1/eng/eng_environmental_protection_test_task1.jsonl",
    },
]

REPORTS_DIR = Path("reports")
FIG_DIR = REPORTS_DIR / "figures"
ANNOT_CSV = REPORTS_DIR / "annotation_distribution.csv"
ANNOT_MD = REPORTS_DIR / "annotation_distribution.md"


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


def compute_distribution_stats(values, name=""):
    """Compute comprehensive distribution statistics."""
    # Basic stats
    mean = float(np.mean(values))
    std = float(np.std(values))
    median = float(np.median(values))

    # Shape statistics
    skewness = float(stats.skew(values))
    kurtosis = float(stats.kurtosis(values))  # excess kurtosis

    # Range utilization
    min_val = float(np.min(values))
    max_val = float(np.max(values))
    range_span = max_val - min_val
    theoretical_range = 8.0  # 1-9 scale
    range_utilization = range_span / theoretical_range * 100

    # Entropy (measure of distribution spread)
    hist, _ = np.histogram(values, bins=17, range=(1, 9))  # 0.5-width bins
    hist = hist / hist.sum()  # normalize
    entropy = float(stats.entropy(hist + 1e-10))  # add small constant to avoid log(0)

    # Coefficient of variation (normalized std)
    cv = std / mean * 100 if mean > 0 else 0

    # Percentiles
    p25 = float(np.percentile(values, 25))
    p75 = float(np.percentile(values, 75))
    iqr = p75 - p25

    # Bin counts (for histogram)
    bins = np.arange(1, 10, 0.5)  # 1.0, 1.5, 2.0, ..., 8.5, 9.0
    hist_counts, _ = np.histogram(values, bins=bins)

    return {
        "mean": mean,
        "std": std,
        "median": median,
        "skewness": skewness,
        "kurtosis": kurtosis,
        "min": min_val,
        "max": max_val,
        "range_span": range_span,
        "range_utilization": range_utilization,
        "entropy": entropy,
        "cv": cv,
        "p25": p25,
        "p75": p75,
        "iqr": iqr,
        "hist_counts": hist_counts,
    }


def analyze_one_dataset(ds):
    """Analyze annotation distribution for one dataset."""
    name = ds["name"]
    print(f"\n{'='*70}")
    print(f"  {name}")
    print(f"{'='*70}")

    # Load dev + test (combined for more robust statistics)
    dev_v, dev_a = load_va(ds["gold_dev"])
    test_v, test_a = load_va(ds["gold_test"])

    all_v = np.concatenate([dev_v, test_v])
    all_a = np.concatenate([dev_a, test_a])

    print(f"  Total samples: {len(all_v)}")

    # Compute stats
    v_stats = compute_distribution_stats(all_v, "V")
    a_stats = compute_distribution_stats(all_a, "A")

    # Print comparison
    print(f"\n  Distribution Shape:")
    print(f"    V: skew={v_stats['skewness']:.3f}, kurt={v_stats['kurtosis']:.3f}")
    print(f"    A: skew={a_stats['skewness']:.3f}, kurt={a_stats['kurtosis']:.3f}")

    print(f"\n  Range Utilization:")
    print(f"    V: {v_stats['min']:.2f}-{v_stats['max']:.2f} (span={v_stats['range_span']:.2f}, util={v_stats['range_utilization']:.1f}%)")
    print(f"    A: {a_stats['min']:.2f}-{a_stats['max']:.2f} (span={a_stats['range_span']:.2f}, util={a_stats['range_utilization']:.1f}%)")

    print(f"\n  Spread & Consistency:")
    print(f"    V: std={v_stats['std']:.3f}, CV={v_stats['cv']:.1f}%, entropy={v_stats['entropy']:.3f}")
    print(f"    A: std={a_stats['std']:.3f}, CV={a_stats['cv']:.1f}%, entropy={a_stats['entropy']:.3f}")

    print(f"\n  V vs A:")
    print(f"    Std ratio (A/V): {a_stats['std'] / v_stats['std']:.3f}")
    print(f"    Entropy ratio (A/V): {a_stats['entropy'] / v_stats['entropy']:.3f}")
    print(f"    Range util diff: {a_stats['range_utilization'] - v_stats['range_utilization']:.1f}pp")

    return {
        "dataset": name,
        "lang": ds["lang"],
        "domain": ds["domain"],
        "n_total": len(all_v),
        # V stats
        "v_mean": v_stats["mean"],
        "v_std": v_stats["std"],
        "v_median": v_stats["median"],
        "v_skew": v_stats["skewness"],
        "v_kurt": v_stats["kurtosis"],
        "v_min": v_stats["min"],
        "v_max": v_stats["max"],
        "v_range_util": v_stats["range_utilization"],
        "v_entropy": v_stats["entropy"],
        "v_cv": v_stats["cv"],
        "v_iqr": v_stats["iqr"],
        # A stats
        "a_mean": a_stats["mean"],
        "a_std": a_stats["std"],
        "a_median": a_stats["median"],
        "a_skew": a_stats["skewness"],
        "a_kurt": a_stats["kurtosis"],
        "a_min": a_stats["min"],
        "a_max": a_stats["max"],
        "a_range_util": a_stats["range_utilization"],
        "a_entropy": a_stats["entropy"],
        "a_cv": a_stats["cv"],
        "a_iqr": a_stats["iqr"],
        # V vs A
        "std_ratio_a_v": a_stats["std"] / v_stats["std"],
        "entropy_ratio_a_v": a_stats["entropy"] / v_stats["entropy"],
        "range_util_diff": a_stats["range_utilization"] - v_stats["range_utilization"],
        # Raw data for plotting
        "all_v": all_v,
        "all_a": all_a,
    }


def plot_distributions(results):
    """Plot distribution comparisons."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    n_datasets = len(results)

    # Figure 1: Histograms for all datasets
    fig, axes = plt.subplots(n_datasets, 2, figsize=(12, 3*n_datasets))
    if n_datasets == 1:
        axes = axes.reshape(1, -1)

    for i, r in enumerate(results):
        # V histogram
        ax = axes[i, 0]
        ax.hist(r["all_v"], bins=np.arange(1, 10, 0.5), alpha=0.7, color="#2ecc71", edgecolor="black")
        ax.set_xlabel("Valence")
        ax.set_ylabel("Frequency")
        ax.set_title(f"{r['dataset']} - V (mean={r['v_mean']:.2f}, std={r['v_std']:.2f})")
        ax.set_xlim(1, 9)
        ax.grid(axis="y", alpha=0.3)

        # A histogram
        ax = axes[i, 1]
        ax.hist(r["all_a"], bins=np.arange(1, 10, 0.5), alpha=0.7, color="#e74c3c", edgecolor="black")
        ax.set_xlabel("Arousal")
        ax.set_ylabel("Frequency")
        ax.set_title(f"{r['dataset']} - A (mean={r['a_mean']:.2f}, std={r['a_std']:.2f})")
        ax.set_xlim(1, 9)
        ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_annotation_histograms.png", dpi=150, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_annotation_histograms.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: V vs A comparison metrics
    datasets = [r["dataset"] for r in results]
    x = np.arange(len(datasets))
    width = 0.35

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Std comparison
    ax = axes[0, 0]
    v_std = [r["v_std"] for r in results]
    a_std = [r["a_std"] for r in results]
    ax.bar(x - width/2, v_std, width, label="V", color="#2ecc71")
    ax.bar(x + width/2, a_std, width, label="A", color="#e74c3c")
    ax.set_ylabel("Standard Deviation")
    ax.set_title("Annotation Variance")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=15, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Entropy comparison
    ax = axes[0, 1]
    v_ent = [r["v_entropy"] for r in results]
    a_ent = [r["a_entropy"] for r in results]
    ax.bar(x - width/2, v_ent, width, label="V", color="#2ecc71")
    ax.bar(x + width/2, a_ent, width, label="A", color="#e74c3c")
    ax.set_ylabel("Entropy")
    ax.set_title("Distribution Entropy (higher = more spread)")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=15, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Range utilization
    ax = axes[1, 0]
    v_range = [r["v_range_util"] for r in results]
    a_range = [r["a_range_util"] for r in results]
    ax.bar(x - width/2, v_range, width, label="V", color="#2ecc71")
    ax.bar(x + width/2, a_range, width, label="A", color="#e74c3c")
    ax.axhline(100, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_ylabel("Range Utilization (%)")
    ax.set_title("Scale Usage (1-9 range)")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=15, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Skewness comparison
    ax = axes[1, 1]
    v_skew = [r["v_skew"] for r in results]
    a_skew = [r["a_skew"] for r in results]
    ax.bar(x - width/2, v_skew, width, label="V", color="#2ecc71")
    ax.bar(x + width/2, a_skew, width, label="A", color="#e74c3c")
    ax.axhline(0, color="black", linestyle="-", linewidth=1)
    ax.set_ylabel("Skewness")
    ax.set_title("Distribution Skewness")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=15, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_annotation_metrics.png", dpi=150, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_annotation_metrics.pdf", bbox_inches="tight")
    plt.close(fig)

    print(f"\n✓ Saved distribution plots to {FIG_DIR}/")


def export_results(results):
    """Export results to CSV and Markdown."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Remove raw data arrays before CSV export
    results_clean = []
    for r in results:
        r_clean = {k: v for k, v in r.items() if k not in ["all_v", "all_a"]}
        results_clean.append(r_clean)

    # CSV export
    fieldnames = list(results_clean[0].keys())
    with ANNOT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results_clean:
            writer.writerow(r)

    # Markdown export
    lines = [
        "# Annotation Distribution Analysis",
        "",
        "## Summary Statistics",
        "",
        "| Dataset | V std | A std | A/V ratio | V entropy | A entropy | A/V ratio | V range% | A range% |",
        "|---------|-------|-------|-----------|-----------|-----------|-----------|----------|----------|",
    ]

    for r in results_clean:
        lines.append(
            f"| {r['dataset']} | {r['v_std']:.3f} | {r['a_std']:.3f} | {r['std_ratio_a_v']:.3f} | "
            f"{r['v_entropy']:.3f} | {r['a_entropy']:.3f} | {r['entropy_ratio_a_v']:.3f} | "
            f"{r['v_range_util']:.1f} | {r['a_range_util']:.1f} |"
        )

    lines.extend([
        "",
        "## Key Findings",
        "",
        "### 1. Annotation Variance",
        "",
    ])

    avg_v_std = np.mean([r["v_std"] for r in results_clean])
    avg_a_std = np.mean([r["a_std"] for r in results_clean])
    lines.append(f"- Average V std: {avg_v_std:.3f}")
    lines.append(f"- Average A std: {avg_a_std:.3f}")
    lines.append(f"- **A has {(avg_a_std/avg_v_std - 1)*100:.1f}% {'higher' if avg_a_std > avg_v_std else 'lower'} variance than V**")
    lines.append("")

    lines.extend([
        "### 2. Distribution Entropy",
        "",
    ])

    avg_v_ent = np.mean([r["v_entropy"] for r in results_clean])
    avg_a_ent = np.mean([r["a_entropy"] for r in results_clean])
    lines.append(f"- Average V entropy: {avg_v_ent:.3f}")
    lines.append(f"- Average A entropy: {avg_a_ent:.3f}")
    lines.append(f"- **A has {(avg_a_ent/avg_v_ent - 1)*100:.1f}% {'higher' if avg_a_ent > avg_v_ent else 'lower'} entropy than V**")
    lines.append("")

    lines.extend([
        "### 3. Range Utilization",
        "",
    ])

    avg_v_range = np.mean([r["v_range_util"] for r in results_clean])
    avg_a_range = np.mean([r["a_range_util"] for r in results_clean])
    lines.append(f"- Average V range utilization: {avg_v_range:.1f}%")
    lines.append(f"- Average A range utilization: {avg_a_range:.1f}%")
    lines.append(f"- **A uses {avg_a_range - avg_v_range:.1f}pp {'more' if avg_a_range > avg_v_range else 'less'} of the scale than V**")
    lines.append("")

    lines.extend([
        "### 4. Distribution Shape",
        "",
    ])

    avg_v_skew = np.mean([r["v_skew"] for r in results_clean])
    avg_a_skew = np.mean([r["a_skew"] for r in results_clean])
    lines.append(f"- Average V skewness: {avg_v_skew:.3f}")
    lines.append(f"- Average A skewness: {avg_a_skew:.3f}")
    lines.append("")

    ANNOT_MD.write_text("\n".join(lines), encoding="utf-8")

    print(f"\n✓ Saved results:")
    print(f"  - {ANNOT_CSV}")
    print(f"  - {ANNOT_MD}")


if __name__ == "__main__":
    results = []
    for ds in DATASETS:
        result = analyze_one_dataset(ds)
        results.append(result)

    plot_distributions(results)
    export_results(results)

    print(f"\n{'='*70}")
    print("  Annotation Distribution Analysis Complete")
    print(f"{'='*70}")
