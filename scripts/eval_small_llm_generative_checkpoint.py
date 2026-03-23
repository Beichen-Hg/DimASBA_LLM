#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dimabsa2026 import load_splits
from src.eval.writer_va import write_predictions
from src.models.small_llm_causal import build_small_llm_causal, freeze_small_llm_causal_layers
from src.train.train_small_llm_va_generative import (
    _compute_eval_metrics,
    _generation_summary,
    _load_checkpoint,
    _predict_generative,
    _write_rows,
)
from src.utils.device import setup_device


def load_cfg(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def main():
    parser = argparse.ArgumentParser(description="Evaluate a generative small-LLM checkpoint on dev/test.")
    parser.add_argument("--checkpoint_run", required=True, help="Run dir containing config.yaml and checkpoint files")
    parser.add_argument("--checkpoint_name", default="checkpoint_last.pt", help="Checkpoint filename inside run dir")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--output_dir", default=None, help="Directory to write predictions/metrics")
    args = parser.parse_args()

    checkpoint_run = Path(args.checkpoint_run)
    cfg = load_cfg(checkpoint_run / "config.yaml")

    device = setup_device(cfg.get("device", "auto"))
    model, tokenizer = build_small_llm_causal(cfg, device=device)
    if not getattr(model, "_proposal_kbit_training", False):
        model.to(device)
    freeze_small_llm_causal_layers(model, int(cfg.get("freeze_until", 0)))

    ckpt_path = checkpoint_run / args.checkpoint_name
    _, load_report = _load_checkpoint(model, ckpt_path)

    splits = load_splits(cfg)
    split_data = splits[args.split]
    rows = _predict_generative(model, tokenizer, split_data, device, cfg)

    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        out_dir = checkpoint_run / f"eval_{Path(args.checkpoint_name).stem}_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)

    write_predictions(rows, out_dir / f"predictions_{args.split}.jsonl")
    _write_rows(rows, out_dir / f"generations_{args.split}.jsonl")

    metrics = {
        "checkpoint_run": str(checkpoint_run),
        "checkpoint_name": args.checkpoint_name,
        "split": args.split,
        "load_report": load_report,
        f"generation_summary_{args.split}": _generation_summary(
            rows, cfg.get("generative", {}).get("failure_policy", "neutral")
        ),
    }
    split_metrics = _compute_eval_metrics(rows)
    for key, value in split_metrics.items():
        metrics[f"{args.split}_{key}"] = value

    (out_dir / f"metrics_{args.split}.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Wrote generative evaluation to {out_dir}")


if __name__ == "__main__":
    main()
