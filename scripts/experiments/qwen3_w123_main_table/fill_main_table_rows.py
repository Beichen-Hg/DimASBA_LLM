#!/usr/bin/env python3
"""Fill main-table rows in BASELINE_PURE_ANALYSIS.md from unified eval outputs."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path


DEFAULT_TARGETS = ("jpn_hotel", "eng_restaurant", "zho_laptop")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--method-label", required=True)
    parser.add_argument("--wait-for-summary", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--timeout-seconds", type=int, default=86400)
    parser.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    return parser.parse_args()


def wait_for_summary(eval_dir: Path, poll_seconds: int, timeout_seconds: int) -> None:
    summary = eval_dir / "summary.json"
    deadline = time.time() + timeout_seconds
    while not summary.exists():
        if time.time() > deadline:
            raise TimeoutError(f"timed out waiting for {summary}")
        time.sleep(poll_seconds)


def load_metrics(eval_dir: Path, target: str) -> dict:
    path = eval_dir / target / "metrics_test.json"
    if not path.exists():
        raise FileNotFoundError(f"missing metrics file: {path}")
    return json.loads(path.read_text())


def format_row(method_label: str, target: str, metrics: dict) -> str:
    return (
        f"| {method_label} | {target} | {int(metrics['n'])} | 1.0 | "
        f"{float(metrics['rmse_va']):.4f} | {float(metrics['rmse_v']):.4f} | "
        f"{float(metrics['rmse_a']):.4f} | {float(metrics['pcc_v']):.4f} | "
        f"{float(metrics['pcc_a']):.4f} |"
    )


def replace_rows(doc_text: str, method_label: str, rows: dict[str, str]) -> str:
    updated = doc_text
    for target, row in rows.items():
        pattern = rf"^\| {re.escape(method_label)} \| {re.escape(target)} \|.*$"
        updated, count = re.subn(pattern, row, updated, count=1, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f"could not find table row for method={method_label} target={target}")
    return updated


def main() -> int:
    args = parse_args()
    if args.wait_for_summary:
        wait_for_summary(args.eval_dir, args.poll_seconds, args.timeout_seconds)

    targets = tuple(t.strip() for t in args.targets.split(",") if t.strip())
    rows = {
        target: format_row(args.method_label, target, load_metrics(args.eval_dir, target))
        for target in targets
    }

    original = args.doc.read_text()
    updated = replace_rows(original, args.method_label, rows)
    args.doc.write_text(updated)

    print(f"updated {args.doc}")
    for target in targets:
        print(rows[target])
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
