#!/usr/bin/env python3
"""Fill the key3 A-collapse comparison block in BASELINE_PURE_ANALYSIS.md."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


METHODS = [
    ("Baseline pure", "baseline_pure_key3"),
    ("+W1", "w1_direct_key3"),
    ("+W1+W2", "w1_w2_key3"),
    ("+W1+W2+W3", "w1_w2_w3_key3"),
]

ROW_SPECS = [
    ("jpn_hotel", "std_ratio_pred/test", "target_stat", "std_ratio_pred_test"),
    ("jpn_hotel", "bias@[4,5)", "bin", "[4, 5)", "bias"),
    ("jpn_hotel", "bias@[7,8)", "bin", "[7, 8)", "bias"),
    ("jpn_hotel", "bias@[8,9]", "bin", "[8, 9]", "bias"),
    ("eng_restaurant", "std_ratio_pred/test", "target_stat", "std_ratio_pred_test"),
    ("eng_restaurant", "bias@[3,4)", "bin", "[3, 4)", "bias"),
    ("eng_restaurant", "bias@[4,5)", "bin", "[4, 5)", "bias"),
    ("eng_restaurant", "bias@[8,9]", "bin", "[8, 9]", "bias"),
    ("zho_laptop", "std_ratio_pred/test", "target_stat", "std_ratio_pred_test"),
    ("zho_laptop", "bias@[4,5)", "bin", "[4, 5)", "bias"),
    ("zho_laptop", "bias@[7,8)", "bin", "[7, 8)", "bias"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc", type=Path, required=True)
    parser.add_argument("--analysis-root", type=Path, required=True)
    return parser.parse_args()


def load_summary(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def get_bin_row(summary: dict, target: str, bin_label: str) -> dict | None:
    for row in summary.get("bin_rows", []):
        if row["target"] == target and row["bin_label"] == bin_label:
            return row
    return None


def get_target_stat(summary: dict, target: str, key: str):
    for row in summary.get("targets", []):
        if row["target"] == target:
            return row.get(key)
    return None


def format_bias(value) -> str:
    if value is None:
        return "NA"
    return f"{float(value):+.4f}"


def format_ratio(value) -> str:
    if value is None:
        return "NA"
    return f"{float(value):.4f}"


def build_value(summary: dict | None, spec: tuple) -> str:
    if summary is None:
        return "TBD"

    target = spec[0]
    mode = spec[2]
    if mode == "target_stat":
        value = get_target_stat(summary, target, spec[3])
        return format_ratio(value)

    if mode == "bin":
        row = get_bin_row(summary, target, spec[3])
        value = None if row is None else row.get(spec[4])
        return format_bias(value)

    raise ValueError(f"unknown row spec mode: {mode}")


def build_block(analysis_root: Path) -> str:
    summaries = {
        label: load_summary(analysis_root / dirname / "summary.json")
        for label, dirname in METHODS
    }

    lines = [
        "说明:",
        "- `std_ratio_pred/test = pred_std_a / true_std_a`",
        "- `< 1` 表示 A 方差收缩，`> 1` 表示 A 方差放大",
        "- `bias@[4,5)` / `bias@[7,8)` 等表示该 A-bin 内的平均 `pred_a - true_a`",
        "- 正值表示该 bin 被系统性上拉，负值表示该 bin 被系统性下压",
        "",
        "| Target | Collapse metric | Baseline pure | +W1 | +W1+W2 | +W1+W2+W3 |",
        "|---------|-----------------|---------------|-----|---------|------------|",
    ]

    for spec in ROW_SPECS:
        target = spec[0]
        metric = spec[1]
        values = [build_value(summaries[label], spec) for label, _ in METHODS]
        lines.append(
            f"| {target} | {metric} | {values[0]} | {values[1]} | {values[2]} | {values[3]} |"
        )

    lines.extend([
        "",
        "**当前结论**:",
        "- `jpn_hotel`: `+W1` 比 baseline 更塌，`+W1+W2` 有所缓解，尤其高 A 极值下压从 `-1.2200` 回到 `-0.7600`",
        "- `eng_restaurant`: 三种方法都不是简单的“方差坍缩”，而是低 A 被上拉、高 A 被下压的极值回归问题",
        "- `zho_laptop`: `+W1` 和 `+W1+W2` 目前都没有缓解 A-collapse，低 A / 高 A 两端 bias 都略恶化",
        "",
        "**A-collapse 唯一引用源（source of truth）**:",
        "- `outputs/analysis/a_collapse/baseline_pure_key3/summary.json`",
        "- `outputs/analysis/a_collapse/w1_direct_key3/summary.json`",
        "- `outputs/analysis/a_collapse/w1_w2_key3/summary.json`",
        "- `outputs/analysis/a_collapse/w1_w2_w3_key3/summary.json`（待生成后回填最后一列）",
    ])

    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    text = args.doc.read_text()

    pattern = re.compile(
        r"(<!-- A_COLLAPSE_TABLE_START -->\n)(.*?)(\n<!-- A_COLLAPSE_TABLE_END -->)",
        re.DOTALL,
    )
    block = build_block(args.analysis_root)
    replacement = r"\1" + block + r"\3"
    updated, count = pattern.subn(replacement, text, count=1)
    if count != 1:
        raise ValueError("failed to locate A-collapse block markers in document")

    args.doc.write_text(updated)
    print(f"updated {args.doc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
