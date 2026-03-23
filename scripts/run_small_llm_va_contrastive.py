#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.train.train_small_llm_va_contrastive import train_small_llm_va_contrastive


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/run_small_llm_va_contrastive.py <config.yaml>")
    config_path = Path(sys.argv[1]).resolve()
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    train_small_llm_va_contrastive(cfg)


if __name__ == "__main__":
    main()
