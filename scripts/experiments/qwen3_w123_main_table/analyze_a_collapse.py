#!/usr/bin/env python3
"""Analyze arousal collapse evidence for current qwen3_w123 main-table runs.

Outputs:
- overview histogram figure
- per-bin A metrics CSV / Markdown
- summary.json with distribution stats

Example:
  python scripts/experiments/qwen3_w123_main_table/analyze_a_collapse.py \
    --eval-dir outputs/evals/qwen3_w123_main_table/baseline_pure \
    --targets jpn_hotel,eng_restaurant,zho_laptop \
    --output-dir outputs/analysis/a_collapse/baseline_pure_key3
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "outputs" / "tmp" / "matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.metrics_va import rmse_a  # noqa: E402

DEFAULT_TARGETS = ("jpn_hotel", "eng_restaurant", "zho_laptop")
DEFAULT_BIN_EDGES = (1, 2, 3, 4, 5, 6, 7, 8, 9)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    parser.add_argument("--config-pattern", default="configs/methods/small_llm_qwen3_8b_base_{target}.yaml")
    parser.add_argument("--hist-bin-width", type=float, default=0.25)
    parser.add_argument("--bin-edges", default=",".join(str(x) for x in DEFAULT_BIN_EDGES))
    parser.add_argument("--method-label", default=None)
    return parser.parse_args()


def parse_target_list(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def parse_edges(raw: str) -> list[float]:
    edges = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if len(edges) < 2:
        raise ValueError("bin edges must contain at least two values")
    if any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError("bin edges must be strictly increasing")
    return edges


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_cfg(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def extract_entries(row: dict) -> list[dict]:
    for key in ("Aspect_VA", "Quadruplet", "Triplet"):
        value = row.get(key)
        if value:
            return value
    return []


def parse_va(value: str) -> tuple[float, float]:
    v, a = value.split("#")
    return float(v), float(a)


def expand_aspect_rows(path: Path) -> list[dict]:
    rows = []
    for sample in load_jsonl(path):
        sid = str(sample["ID"])
        entries = extract_entries(sample)
        for aspect_index, entry in enumerate(entries):
            v, a = parse_va(entry["VA"])
            rows.append({
                "id": sid,
                "aspect_index": aspect_index,
                "aspect": entry.get("Aspect"),
                "v": v,
                "a": a,
            })
    return rows


def load_grouped_predictions(path: Path) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for sample in load_jsonl(path):
        sid = str(sample["ID"])
        entries = extract_entries(sample)
        grouped[sid] = []
        for aspect_index, entry in enumerate(entries):
            v, a = parse_va(entry["VA"])
            grouped[sid].append({
                "aspect_index": aspect_index,
                "aspect": entry.get("Aspect"),
                "v": v,
                "a": a,
            })
    return grouped


def bin_label(left: float, right: float, is_last: bool) -> str:
    right_str = str(int(right)) if float(right).is_integer() else f"{right:g}"
    left_str = str(int(left)) if float(left).is_integer() else f"{left:g}"
    return f"[{left_str}, {right_str}{']' if is_last else ')'}"


def build_bin_masks(values: np.ndarray, edges: list[float]) -> list[np.ndarray]:
    masks = []
    for i, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        if i == len(edges) - 2:
            mask = (values >= left) & (values <= right)
        else:
            mask = (values >= left) & (values < right)
        masks.append(mask)
    return masks


def pearson_or_none(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2 or len(y) < 2:
        return None
    if float(np.std(x)) < 1e-9 or float(np.std(y)) < 1e-9:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def distribution_stats(values: np.ndarray) -> dict:
    return {
        "n": int(len(values)),
        "mean": round(float(np.mean(values)), 6),
        "std": round(float(np.std(values)), 6),
        "min": round(float(np.min(values)), 6),
        "max": round(float(np.max(values)), 6),
    }


def align_test_rows(gold_rows: list[dict], pred_grouped: dict[str, list[dict]]) -> list[dict]:
    gold_grouped: dict[str, list[dict]] = {}
    for row in gold_rows:
        gold_grouped.setdefault(row["id"], []).append(row)

    aligned = []
    for sid, gold_entries in gold_grouped.items():
        if sid not in pred_grouped:
            raise KeyError(f"missing prediction for sample ID={sid}")
        pred_entries = pred_grouped[sid]
        if len(pred_entries) != len(gold_entries):
            raise ValueError(
                f"sample ID={sid}: {len(pred_entries)} predictions vs {len(gold_entries)} gold aspects"
            )
        for gold, pred in zip(gold_entries, pred_entries):
            if pred["aspect"] != gold["aspect"]:
                raise ValueError(
                    f"sample ID={sid} aspect mismatch: pred='{pred['aspect']}' gold='{gold['aspect']}'"
                )
            aligned.append({
                "id": sid,
                "aspect_index": gold["aspect_index"],
                "aspect": gold["aspect"],
                "a_true": gold["a"],
                "a_pred": pred["a"],
            })
    return aligned


def compute_bin_rows(
    target: str,
    train_a: np.ndarray,
    test_a: np.ndarray,
    pred_a: np.ndarray,
    edges: list[float],
) -> list[dict]:
    train_masks = build_bin_masks(train_a, edges)
    test_masks = build_bin_masks(test_a, edges)
    rows = []
    for idx, ((left, right), train_mask, test_mask) in enumerate(
        zip(zip(edges[:-1], edges[1:]), train_masks, test_masks)
    ):
        is_last = idx == len(edges) - 2
        true_bin = test_a[test_mask]
        pred_bin = pred_a[test_mask]
        pcc = pearson_or_none(pred_bin, true_bin)
        rows.append({
            "target": target,
            "bin_idx": idx,
            "bin_left": left,
            "bin_right": right,
            "bin_label": bin_label(left, right, is_last),
            "train_n": int(np.sum(train_mask)),
            "train_share": round(float(np.mean(train_mask)) if len(train_mask) else 0.0, 6),
            "test_n": int(np.sum(test_mask)),
            "test_share": round(float(np.mean(test_mask)) if len(test_mask) else 0.0, 6),
            "rmse_a": round(float(rmse_a(pred_bin, true_bin)), 6) if len(true_bin) else None,
            "pcc_a": round(float(pcc), 6) if pcc is not None else None,
            "std_gap_a": round(float(abs(np.std(pred_bin) - np.std(true_bin))), 6) if len(true_bin) else None,
            "bias": round(float(np.mean(pred_bin - true_bin)), 6) if len(true_bin) else None,
            "true_mean_a": round(float(np.mean(true_bin)), 6) if len(true_bin) else None,
            "pred_mean_a": round(float(np.mean(pred_bin)), 6) if len(pred_bin) else None,
            "true_std_a": round(float(np.std(true_bin)), 6) if len(true_bin) else None,
            "pred_std_a": round(float(np.std(pred_bin)), 6) if len(pred_bin) else None,
        })
    return rows


def json_ready(value):
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, dict):
        return {k: json_ready(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_ready(v) for v in value]
    return value


def format_num(value) -> str:
    if value is None:
        return "NA"
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.4f}"


def plot_overview(
    target_payloads: list[dict],
    output_path: Path,
    hist_bin_width: float,
    method_label: str,
) -> None:
    n_targets = len(target_payloads)
    fig, axes = plt.subplots(n_targets, 2, figsize=(14, 3.8 * n_targets), squeeze=False)
    hist_bins = np.arange(1.0, 9.0 + hist_bin_width, hist_bin_width)

    for row_idx, payload in enumerate(target_payloads):
        target = payload["target"]
        train_a = payload["train_a"]
        test_a = payload["test_a"]
        pred_a = payload["pred_a"]
        train_stats = payload["train_stats"]
        test_stats = payload["test_stats"]
        pred_stats = payload["pred_stats"]

        ax = axes[row_idx, 0]
        ax.hist(train_a, bins=hist_bins, alpha=0.55, color="#4c78a8", label="train gold", density=False)
        ax.hist(test_a, bins=hist_bins, alpha=0.55, color="#f58518", label="test gold", density=False)
        ax.axvline(train_stats["mean"], color="#4c78a8", linestyle="--", linewidth=1)
        ax.axvline(test_stats["mean"], color="#f58518", linestyle="--", linewidth=1)
        ax.set_xlim(1, 9)
        ax.set_title(
            f"{target} | gold A train/test\n"
            f"train std={train_stats['std']:.3f}, test std={test_stats['std']:.3f}"
        )
        ax.set_xlabel("Arousal")
        ax.set_ylabel("Count")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="upper left")

        ax = axes[row_idx, 1]
        ax.hist(test_a, bins=hist_bins, alpha=0.55, color="#f58518", label="test gold", density=False)
        ax.hist(pred_a, bins=hist_bins, alpha=0.55, color="#54a24b", label=f"{method_label} pred", density=False)
        ax.axvline(test_stats["mean"], color="#f58518", linestyle="--", linewidth=1)
        ax.axvline(pred_stats["mean"], color="#54a24b", linestyle="--", linewidth=1)
        ax.set_xlim(1, 9)
        ax.set_title(
            f"{target} | gold vs pred A\n"
            f"gold std={test_stats['std']:.3f}, pred std={pred_stats['std']:.3f}"
        )
        ax.set_xlabel("Arousal")
        ax.set_ylabel("Count")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(
    method_label: str,
    per_target: list[dict],
    bin_rows: list[dict],
    output_path: Path,
) -> None:
    lines = [
        f"# A Collapse Evidence Analysis ({method_label})",
        "",
        "## Overall",
        "",
        "| Target | Train n | Train mean A | Train std A | Test n | Test mean A | Test std A | Pred mean A | Pred std A | std_ratio pred/test |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for payload in per_target:
        train_stats = payload["train_stats"]
        test_stats = payload["test_stats"]
        pred_stats = payload["pred_stats"]
        std_ratio = pred_stats["std"] / test_stats["std"] if test_stats["std"] > 1e-9 else math.nan
        lines.append(
            f"| {payload['target']} | {train_stats['n']} | {train_stats['mean']:.4f} | {train_stats['std']:.4f} | "
            f"{test_stats['n']} | {test_stats['mean']:.4f} | {test_stats['std']:.4f} | "
            f"{pred_stats['mean']:.4f} | {pred_stats['std']:.4f} | {std_ratio:.4f} |"
        )

    for target in [p["target"] for p in per_target]:
        lines.extend([
            "",
            f"## {target}",
            "",
            "| A bin | train_n | test_n | rmse_a | pcc_a | std_gap_a | bias | true_mean_a | pred_mean_a |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in [r for r in bin_rows if r["target"] == target]:
            lines.append(
                f"| {row['bin_label']} | {row['train_n']} | {row['test_n']} | "
                f"{format_num(row['rmse_a'])} | {format_num(row['pcc_a'])} | "
                f"{format_num(row['std_gap_a'])} | {format_num(row['bias'])} | "
                f"{format_num(row['true_mean_a'])} | {format_num(row['pred_mean_a'])} |"
            )
    output_path.write_text("\n".join(lines) + "\n")


def main() -> int:
    args = parse_args()
    targets = parse_target_list(args.targets)
    edges = parse_edges(args.bin_edges)
    method_label = args.method_label or args.eval_dir.name
    args.output_dir.mkdir(parents=True, exist_ok=True)

    per_target_payloads: list[dict] = []
    combined_bin_rows: list[dict] = []

    for target in targets:
        cfg_path = PROJECT_ROOT / args.config_pattern.format(target=target)
        if not cfg_path.exists():
            raise FileNotFoundError(f"missing config for target={target}: {cfg_path}")
        cfg = load_cfg(cfg_path)

        data_dir = PROJECT_ROOT / cfg["data_dir"]
        train_path = data_dir / cfg["train_file"]
        test_path = data_dir / cfg["test_file"]
        pred_path = args.eval_dir / target / "predictions_test.jsonl"

        train_rows = expand_aspect_rows(train_path)
        test_rows = expand_aspect_rows(test_path)
        pred_grouped = load_grouped_predictions(pred_path)
        aligned_test = align_test_rows(test_rows, pred_grouped)

        train_a = np.array([row["a"] for row in train_rows], dtype=np.float64)
        test_a = np.array([row["a_true"] for row in aligned_test], dtype=np.float64)
        pred_a = np.array([row["a_pred"] for row in aligned_test], dtype=np.float64)

        train_stats = distribution_stats(train_a)
        test_stats = distribution_stats(test_a)
        pred_stats = distribution_stats(pred_a)
        std_ratio = round(pred_stats["std"] / test_stats["std"], 6) if test_stats["std"] > 1e-9 else None

        payload = {
            "target": target,
            "train_a": train_a,
            "test_a": test_a,
            "pred_a": pred_a,
            "train_stats": train_stats,
            "test_stats": test_stats,
            "pred_stats": pred_stats,
            "std_ratio_pred_test": std_ratio,
        }
        per_target_payloads.append(payload)

        target_bin_rows = compute_bin_rows(target, train_a, test_a, pred_a, edges)
        combined_bin_rows.extend(target_bin_rows)

    plot_overview(
        target_payloads=per_target_payloads,
        output_path=args.output_dir / "fig_a_collapse_overview.png",
        hist_bin_width=args.hist_bin_width,
        method_label=method_label,
    )
    write_csv(combined_bin_rows, args.output_dir / "a_bin_metrics.csv")
    write_markdown(method_label, per_target_payloads, combined_bin_rows, args.output_dir / "a_bin_metrics.md")

    summary = {
        "method_label": method_label,
        "eval_dir": str(args.eval_dir),
        "targets": [
            {
                "target": payload["target"],
                "train_stats": payload["train_stats"],
                "test_stats": payload["test_stats"],
                "pred_stats": payload["pred_stats"],
                "std_ratio_pred_test": payload["std_ratio_pred_test"],
            }
            for payload in per_target_payloads
        ],
        "bin_rows": combined_bin_rows,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(json_ready(summary), ensure_ascii=False, indent=2))

    print(f"Wrote analysis to {args.output_dir}")
    print(json.dumps(json_ready(summary), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
