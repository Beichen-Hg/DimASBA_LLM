#!/usr/bin/env python3
"""Audit translation-pivot sidecar coverage against a training config."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.translation_sidecar import audit_translation_coverage, load_translation_pivot_map
from src.train.train_small_llm_va import _merge_auxiliary_data
from src.data.dimabsa2026 import load_splits


def load_cfg(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Experiment config yaml")
    parser.add_argument("--sidecar", required=True, help="Translation sidecar jsonl")
    parser.add_argument("--output", default=None, help="Optional output json path")
    args = parser.parse_args()

    cfg = load_cfg(Path(args.config))
    sidecar = load_translation_pivot_map(Path(args.sidecar))
    splits = load_splits(cfg)
    train_data = _merge_auxiliary_data(cfg, splits["train"])
    report = {
        "sidecar": str(Path(args.sidecar)),
        "config": str(Path(args.config)),
        "train": audit_translation_coverage(sidecar, train_data),
        "dev": audit_translation_coverage(sidecar, splits["dev"]),
        "test": audit_translation_coverage(sidecar, splits["test"]),
    }

    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
