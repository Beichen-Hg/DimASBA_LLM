#!/usr/bin/env python3
"""Select the best checkpoint by macro-dev RMSE_VA across 8 datasets.

Usage:
    python scripts/select_macro_dev_checkpoint.py \
        --run_dir outputs/runs/XXXX_w2_stage2_seed42 \
        --epochs 0,1,2,3

Evaluates checkpoint_epoch{i}.pt or checkpoint_stepXXXXXX.pt on all 8 search-group dev sets,
picks the checkpoint with lowest macro RMSE_VA, and copies it to checkpoint.pt.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.metrics_va import rmse_va
from src.models.small_llm_regressor import build_small_llm_regressor, freeze_small_llm_layers
from src.train.train_small_llm_va import _build_va_norm_stats, _load_checkpoint, _merge_auxiliary_data, _predict
from src.data.dimabsa2026 import load_splits
from src.utils.device import setup_device

SEARCH_GROUP = [
    'jpn_hotel', 'eng_restaurant', 'deu_politics', 'eng_laptop',
    'zho_laptop', 'ukr_restaurant', 'zho_restaurant', 'eng_environmental_protection',
]

REGISTRY = {
    'jpn_hotel': 'configs/methods/small_llm_qwen3_8b_base_jpn_hotel.yaml',
    'eng_restaurant': 'configs/methods/small_llm_qwen3_8b_base_eng_restaurant.yaml',
    'deu_politics': 'scripts/experiments/baseline_pure/deu_politics_baseline_pure.yaml',
    'eng_laptop': 'scripts/experiments/baseline_pure/eng_laptop_baseline_pure.yaml',
    'zho_laptop': 'configs/methods/small_llm_qwen3_8b_base_zho_laptop.yaml',
    'ukr_restaurant': 'scripts/experiments/baseline_pure/ukr_restaurant_baseline_pure.yaml',
    'zho_restaurant': 'scripts/experiments/baseline_pure/zho_restaurant_baseline_pure.yaml',
    'eng_environmental_protection': 'scripts/experiments/baseline_pure/eng_env_baseline_pure.yaml',
}


def load_cfg(path):
    with open(path) as f:
        if str(path).endswith('.json'):
            return json.load(f)
        return yaml.safe_load(f)


def build_eval_cfg(source_cfg, target_cfg, run_test=False):
    cfg = dict(source_cfg)
    for key in ['data_dir', 'lang', 'domain', 'track', 'train_file', 'dev_file', 'test_file',
                'filter_unclear']:
        if key in target_cfg:
            cfg[key] = target_cfg[key]
    cfg['run_test'] = run_test
    return cfg


def evaluate_epoch(model, tokenizer, device, source_cfg, va_norm_stats, epoch_ckpt):
    """Load a checkpoint and evaluate on all 8 dev sets. Returns dict of per-dataset RMSE_VA."""
    _, _ = _load_checkpoint(model, epoch_ckpt, cfg=source_cfg,
                            load_backbone=True, load_head='always')
    model.eval()

    results = {}
    for target in SEARCH_GROUP:
        cfg_path = PROJECT_ROOT / REGISTRY[target]
        target_cfg = load_cfg(cfg_path)
        eval_cfg = build_eval_cfg(source_cfg, target_cfg, run_test=False)
        splits = load_splits(eval_cfg)
        dev_data = splits.get('dev')
        if not dev_data:
            continue
        preds = _predict(model, dev_data, tokenizer, device, eval_cfg, va_norm_stats=va_norm_stats)
        vp = np.array([p["v_pred"] for p in preds])
        ap = np.array([p["a_pred"] for p in preds])
        vt = np.array([p["v_true"] for p in preds])
        at = np.array([p["a_true"] for p in preds])
        results[target] = float(rmse_va(vp, ap, vt, at))
    return results


def discover_candidate_checkpoints(run_dir: Path, kind: str, epochs_arg: str | None, steps_arg: str | None):
    if epochs_arg and steps_arg:
        raise ValueError("--epochs and --steps are mutually exclusive")

    if kind not in {"auto", "epoch", "step"}:
        raise ValueError(f"unsupported kind: {kind}")

    if steps_arg:
        steps = [int(s) for s in steps_arg.split(",")]
        return [("step", step, run_dir / f"checkpoint_step{step:06d}.pt") for step in steps]

    if epochs_arg:
        epochs = [int(e) for e in epochs_arg.split(",")]
        return [("epoch", epoch, run_dir / f"checkpoint_epoch{epoch}.pt") for epoch in epochs]

    epoch_candidates = sorted(
        int(p.stem.replace("checkpoint_epoch", ""))
        for p in run_dir.glob("checkpoint_epoch*.pt")
    )
    step_candidates = sorted(
        int(p.stem.replace("checkpoint_step", ""))
        for p in run_dir.glob("checkpoint_step*.pt")
    )

    if kind == "epoch":
        return [("epoch", epoch, run_dir / f"checkpoint_epoch{epoch}.pt") for epoch in epoch_candidates]
    if kind == "step":
        return [("step", step, run_dir / f"checkpoint_step{step:06d}.pt") for step in step_candidates]
    if step_candidates:
        return [("step", step, run_dir / f"checkpoint_step{step:06d}.pt") for step in step_candidates]
    return [("epoch", epoch, run_dir / f"checkpoint_epoch{epoch}.pt") for epoch in epoch_candidates]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_dir', required=True)
    parser.add_argument('--epochs', default=None, help='Comma-separated epoch indices, e.g. 0,1,2,3. Auto-detect if not given.')
    parser.add_argument('--steps', default=None, help='Comma-separated step ids, e.g. 1000,2000,3000.')
    parser.add_argument('--kind', default='auto', choices=['auto', 'epoch', 'step'],
                        help='Which checkpoint family to evaluate. auto prefers step checkpoints when available.')
    parser.add_argument('--copy_best', action='store_true', help='Copy best selected checkpoint to checkpoint.pt')
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    source_cfg = load_cfg(run_dir / 'config.yaml')
    device = setup_device(source_cfg.get('device', 'auto'))

    candidates = discover_candidate_checkpoints(run_dir, args.kind, args.epochs, args.steps)
    if not candidates:
        print("No candidate checkpoints found. Run training with save_all_checkpoints=true or save_every_updates>0.")
        sys.exit(1)

    print(f"Run: {run_dir.name}")
    print(f"Checkpoint kind: {candidates[0][0]}")
    print("Checkpoints to evaluate:", ", ".join(f"{kind}:{idx}" for kind, idx, _ in candidates))

    # Build model once
    model, tokenizer, _ = build_small_llm_regressor(source_cfg)
    model.to(device)
    freeze_small_llm_layers(model, source_cfg.get('freeze_until', 0))

    # Build va_norm_stats
    train_splits = load_splits(source_cfg)
    source_train = _merge_auxiliary_data(source_cfg, train_splits['train'])
    va_norm_stats = _build_va_norm_stats(source_train, source_cfg.get('va_target_normalization', False))

    # Evaluate each checkpoint
    all_results = {}
    for kind, idx, ckpt_path in candidates:
        if not ckpt_path.exists():
            print(f"  {kind.capitalize()} {idx}: checkpoint not found, skipping")
            continue
        print(f"\n  Evaluating {kind} {idx}...")
        results = evaluate_epoch(model, tokenizer, device, source_cfg, va_norm_stats, ckpt_path)
        macro = np.mean(list(results.values()))
        all_results[f"{kind}:{idx}"] = {
            'kind': kind,
            'index': idx,
            'path': str(ckpt_path),
            'per_dataset': results,
            'macro_rmse_va': macro,
        }
        print(f"  {kind.capitalize()} {idx}: macro_dev_RMSE_VA = {macro:.6f}")
        for ds, val in sorted(results.items()):
            print(f"    {ds:35s} {val:.6f}")

    # Summary
    print(f"\n{'='*60}")
    print(f"{'Checkpoint':>16s}  {'Macro RMSE_VA':>14s}  {'Primary dev':>12s}")
    print(f"{'-'*60}")
    for key in sorted(all_results.keys(), key=lambda k: (all_results[k]['kind'], all_results[k]['index'])):
        r = all_results[key]
        primary = source_cfg.get('domain', 'unknown')
        primary_key = f"{source_cfg.get('lang', '')}_{primary}"
        primary_val = r['per_dataset'].get(primary_key, float('nan'))
        print(f"{key:>16s}  {r['macro_rmse_va']:14.6f}  {primary_val:12.6f}")

    best_key = min(all_results, key=lambda e: all_results[e]['macro_rmse_va'])
    best_result = all_results[best_key]
    print(f"\nBest macro-dev checkpoint: {best_key} (macro RMSE_VA = {best_result['macro_rmse_va']:.6f})")

    # Save results
    out_path = run_dir / 'macro_dev_selection.json'
    with open(out_path, 'w') as f:
        json.dump({
            'best_checkpoint': best_key,
            'best_kind': best_result['kind'],
            'best_index': best_result['index'],
            'best_path': best_result['path'],
            'best_macro_rmse_va': best_result['macro_rmse_va'],
            'all_checkpoints': {str(k): v for k, v in all_results.items()},
        }, f, indent=2)
    print(f"Saved: {out_path}")

    if args.copy_best:
        src = Path(best_result['path'])
        dst = run_dir / 'checkpoint.pt'
        shutil.copy2(src, dst)
        print(f"Copied {src.name} -> checkpoint.pt")


if __name__ == '__main__':
    main()
