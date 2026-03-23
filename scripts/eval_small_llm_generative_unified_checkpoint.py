#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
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

OFFICIAL_TRACKA_10 = [
    "eng_restaurant",
    "eng_laptop",
    "jpn_hotel",
    "jpn_finance",
    "rus_restaurant",
    "tat_restaurant",
    "ukr_restaurant",
    "zho_restaurant",
    "zho_laptop",
    "zho_finance",
]

REGISTRY = {
    "jpn_hotel": [
        "configs/methods/small_llm_qwen3_8b_base_jpn_hotel.yaml",
        "scripts/experiments/qwen3_w123_main_table/official_aligned/official_aligned_qwen3_jpn_hotel_baseline.yaml",
    ],
    "jpn_finance": [
        "configs/methods/small_llm_qwen3_8b_base_jpn_finance.yaml",
        "scripts/experiments/qwen3_w123_main_table/official_aligned/official_aligned_qwen3_jpn_finance_baseline.yaml",
    ],
    "eng_restaurant": [
        "configs/methods/small_llm_qwen3_8b_base_eng_restaurant.yaml",
        "scripts/experiments/qwen3_w123_main_table/official_aligned/official_aligned_qwen3_eng_restaurant_baseline.yaml",
    ],
    "eng_laptop": [
        "configs/methods/small_llm_qwen3_8b_base_eng_laptop.yaml",
        "scripts/experiments/qwen3_w123_main_table/official_aligned/official_aligned_qwen3_eng_laptop_baseline.yaml",
    ],
    "zho_laptop": [
        "configs/methods/small_llm_qwen3_8b_base_zho_laptop.yaml",
        "scripts/experiments/qwen3_w123_main_table/official_aligned/official_aligned_qwen3_zho_laptop_baseline.yaml",
    ],
    "zho_finance": [
        "configs/methods/small_llm_qwen3_8b_base_zho_finance.yaml",
        "scripts/experiments/qwen3_w123_main_table/official_aligned/official_aligned_qwen3_zho_finance_baseline.yaml",
    ],
    "ukr_restaurant": [
        "configs/methods/small_llm_qwen3_8b_base_ukr_restaurant.yaml",
        "scripts/experiments/qwen3_w123_main_table/official_aligned/official_aligned_qwen3_ukr_restaurant_baseline.yaml",
    ],
    "zho_restaurant": [
        "configs/methods/small_llm_qwen3_8b_base_zho_restaurant.yaml",
        "scripts/experiments/qwen3_w123_main_table/official_aligned/official_aligned_qwen3_zho_restaurant_baseline.yaml",
    ],
    "rus_restaurant": [
        "configs/methods/small_llm_qwen3_8b_base_rus_restaurant.yaml",
        "scripts/experiments/qwen3_w123_main_table/official_aligned/official_aligned_qwen3_rus_restaurant_baseline.yaml",
    ],
    "tat_restaurant": [
        "configs/methods/small_llm_qwen3_8b_base_tat_restaurant.yaml",
        "scripts/experiments/qwen3_w123_main_table/official_aligned/official_aligned_qwen3_tat_restaurant_baseline.yaml",
    ],
}


def resolve_targets(spec: str) -> list[str]:
    if spec == "official10_tracka":
        return OFFICIAL_TRACKA_10
    return [x.strip() for x in spec.split(",") if x.strip()]


def resolve_splits(run_test: bool, splits_spec: str | None) -> list[str]:
    if splits_spec:
        return [x.strip() for x in splits_spec.split(",") if x.strip()]
    return ["dev"] + (["test"] if run_test else [])


def load_cfg(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def resolve_target_cfg_path(target: str) -> Path:
    candidates = REGISTRY[target]
    for rel in candidates:
        path = PROJECT_ROOT / rel
        if path.exists():
            return path
    raise FileNotFoundError(f"No config found for target={target}. Tried: {candidates}")


def build_eval_cfg(source_cfg: dict, target_cfg: dict, run_test: bool) -> dict:
    cfg = json.loads(json.dumps(source_cfg))
    for key in ["track", "lang", "domain", "data_dir", "train_file", "dev_file", "test_file"]:
        cfg[key] = target_cfg[key]
    cfg["run_test"] = run_test
    cfg.pop("auxiliary_data", None)
    return cfg


def main():
    parser = argparse.ArgumentParser(description="Evaluate a generative unified checkpoint on multiple datasets.")
    parser.add_argument("--checkpoint_run", required=True, help="Run dir containing config.yaml and checkpoint files")
    parser.add_argument("--checkpoint_name", default="checkpoint_last.pt", help="Checkpoint filename inside run dir")
    parser.add_argument("--targets", default="official10_tracka", help="official10_tracka or comma list")
    parser.add_argument("--run_test", action="store_true")
    parser.add_argument("--splits", default=None, help="Comma list like dev,test or test")
    parser.add_argument("--skip_existing", action="store_true", help="Skip targets whose requested split outputs already exist")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    checkpoint_run = Path(args.checkpoint_run)
    source_cfg = load_cfg(checkpoint_run / "config.yaml")
    device = setup_device(source_cfg.get("device", "auto"))

    model, tokenizer = build_small_llm_causal(source_cfg, device=device)
    if not getattr(model, "_proposal_kbit_training", False):
        model.to(device)
    freeze_small_llm_causal_layers(model, int(source_cfg.get("freeze_until", 0)))
    _, load_report = _load_checkpoint(model, checkpoint_run / args.checkpoint_name)

    targets = resolve_targets(args.targets)
    split_names = resolve_splits(args.run_test, args.splits)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for target in targets:
        target_dir = out_dir / target
        target_dir.mkdir(parents=True, exist_ok=True)
        if args.skip_existing:
            done = all((target_dir / f"metrics_{split_name}.json").exists() for split_name in split_names)
            if done:
                print(f"Skipping {target}: existing metrics found for splits {split_names}")
                continue
        target_cfg = load_cfg(resolve_target_cfg_path(target))
        eval_cfg = build_eval_cfg(source_cfg, target_cfg, args.run_test)
        splits = load_splits(eval_cfg)
        row = {"target": target, "lang": eval_cfg["lang"], "domain": eval_cfg["domain"]}
        for split_name in split_names:
            preds = _predict_generative(model, tokenizer, splits[split_name], device, eval_cfg)
            write_predictions(preds, target_dir / f"predictions_{split_name}.jsonl")
            _write_rows(preds, target_dir / f"generations_{split_name}.jsonl")
            metrics = _compute_eval_metrics(preds)
            for k, v in metrics.items():
                row[f"{split_name}_{k}"] = v
            summary = {
                "checkpoint_run": str(checkpoint_run),
                "checkpoint_name": args.checkpoint_name,
                "target": target,
                "split": split_name,
                "load_report": load_report,
                f"generation_summary_{split_name}": _generation_summary(
                    preds, eval_cfg.get("generative", {}).get("failure_policy", "neutral")
                ),
            }
            for k, v in metrics.items():
                summary[f"{split_name}_{k}"] = v
            (target_dir / f"metrics_{split_name}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        rows.append(row)

    summary = {
        "checkpoint_run": str(checkpoint_run),
        "checkpoint_name": args.checkpoint_name,
        "load_report": load_report,
        "targets": rows,
    }
    for split_name in split_names:
        for metric in ["rmse_va", "pcc_macro"]:
            vals = [r.get(f"{split_name}_{metric}") for r in rows if isinstance(r.get(f"{split_name}_{metric}"), (int, float))]
            if vals:
                summary[f"{split_name}_macro_{metric}"] = round(float(np.mean(vals)), 6)

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    md = ["# Unified Generative Checkpoint Evaluation", ""]
    md.append(f"- `checkpoint_run`: `{checkpoint_run}`")
    md.append(f"- `checkpoint_name`: `{args.checkpoint_name}`")
    md.append(f"- `targets`: `{args.targets}`")
    md.append(f"- `run_test`: `{args.run_test}`")
    md.append("")
    md.append("## Macro Summary")
    md.append("")
    md.append("| Metric | Value |")
    md.append("|---|---:|")
    for key in sorted(k for k in summary if k.startswith("dev_macro_") or k.startswith("test_macro_")):
        md.append(f"| {key} | {summary[key]} |")
    md.append("")
    md.append("## Per Target")
    md.append("")
    header = ["target", "lang", "domain", "dev_rmse_va", "dev_pcc_macro"]
    if args.run_test:
        header += ["test_rmse_va", "test_pcc_macro"]
    md.append("| " + " | ".join(header) + " |")
    md.append("|" + "|".join(["---"] * len(header)) + "|")
    for row in rows:
        vals = [str(row.get(h, "")) for h in header]
        md.append("| " + " | ".join(vals) + " |")
    (out_dir / "summary.md").write_text("\n".join(md))

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote unified generative evaluation to {out_dir}")


if __name__ == "__main__":
    main()
