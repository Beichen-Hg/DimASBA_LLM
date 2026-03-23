#!/usr/bin/env python3
"""Run test set evaluation for baseline_pure checkpoints in parallel."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dimabsa2026 import load_splits
from src.eval.metrics_va import pcc_a, pcc_v, rmse_a, rmse_v, rmse_va
from src.eval.writer_va import write_predictions
from src.models.small_llm_regressor import build_small_llm_regressor, freeze_small_llm_layers
from src.train.train_small_llm_va import _build_va_norm_stats, _load_checkpoint, _merge_auxiliary_data, _predict
from src.utils.device import setup_device
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _build_eval_diagnostics(vp: np.ndarray, ap: np.ndarray, vt: np.ndarray, at: np.ndarray) -> dict:
    return {
        "pred_mean_v": float(np.mean(vp)),
        "pred_std_v": float(np.std(vp)),
        "true_mean_v": float(np.mean(vt)),
        "true_std_v": float(np.std(vt)),
        "pred_mean_a": float(np.mean(ap)),
        "pred_std_a": float(np.std(ap)),
        "true_mean_a": float(np.mean(at)),
        "true_std_a": float(np.std(at)),
        "std_gap_v": float(abs(np.std(vp) - np.std(vt))),
        "std_gap_a": float(abs(np.std(ap) - np.std(at))),
    }


def run_test_eval(run_dir: Path, device_id: int = 0):
    """Run test set evaluation for a single run directory."""
    run_dir = Path(run_dir)

    # Load config
    config_file = run_dir / 'config.yaml'
    if not config_file.exists():
        logger.error(f"Config not found: {config_file}")
        return None

    with open(config_file) as f:
        cfg = yaml.safe_load(f)

    # Check if checkpoint exists
    checkpoint_file = run_dir / 'checkpoint.pt'
    if not checkpoint_file.exists():
        logger.error(f"Checkpoint not found: {checkpoint_file}")
        return None

    # Setup device
    device = torch.device(f'cuda:{device_id}' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Load model
    logger.info(f"Loading model from {run_dir}")
    model, tokenizer, _ = build_small_llm_regressor(cfg)
    model.to(device)
    freeze_small_llm_layers(model, cfg.get('freeze_until', 0))

    # Load checkpoint
    _, load_report = _load_checkpoint(
        model,
        checkpoint_file,
        cfg=cfg,
        load_backbone=True,
        load_head='always',
    )
    logger.info(f"Checkpoint loaded: {load_report}")

    # Load data
    splits = load_splits(cfg)
    test_data = splits.get('test', [])

    if not test_data:
        logger.error(f"No test data found for {run_dir}")
        return None

    # Build VA normalization stats
    train_data = _merge_auxiliary_data(cfg, splits['train'])
    va_norm_stats = _build_va_norm_stats(train_data, cfg.get('va_target_normalization', False))

    # Run prediction
    logger.info(f"Running test set prediction ({len(test_data)} samples)")
    preds = _predict(model, test_data, tokenizer, device, cfg, va_norm_stats=va_norm_stats)

    # Save predictions
    pred_file = run_dir / 'predictions_test.jsonl'
    write_predictions(preds, pred_file)
    logger.info(f"Predictions saved to {pred_file}")

    # Compute metrics
    vp = np.array([p['v_pred'] for p in preds])
    ap = np.array([p['a_pred'] for p in preds])
    vt = np.array([p['v_true'] for p in preds])
    at = np.array([p['a_true'] for p in preds])

    metrics = {
        'test_rmse_v': rmse_v(vp, vt),
        'test_rmse_a': rmse_a(ap, at),
        'test_rmse_va': rmse_va(vp, ap, vt, at),
        'test_pcc_v': pcc_v(vp, vt),
        'test_pcc_a': pcc_a(ap, at),
    }

    # Add diagnostics
    for diag_key, diag_val in _build_eval_diagnostics(vp, ap, vt, at).items():
        metrics[f'test_{diag_key}'] = diag_val

    # Load existing metrics and update
    metrics_file = run_dir / 'metrics.json'
    if metrics_file.exists():
        with open(metrics_file) as f:
            existing_metrics = json.load(f)
        existing_metrics.update(metrics)
        existing_metrics['run_test'] = True
        metrics = existing_metrics

    # Save updated metrics
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"Test metrics: RMSE_VA={metrics['test_rmse_va']:.4f}, PCC_V={metrics['test_pcc_v']:.4f}, PCC_A={metrics['test_pcc_a']:.4f}")

    return metrics


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Run test set evaluation for baseline_pure checkpoints')
    parser.add_argument('--run_dir', required=True, help='Run directory containing config.yaml and checkpoint.pt')
    parser.add_argument('--device', type=int, default=0, help='CUDA device ID')

    args = parser.parse_args()

    run_test_eval(args.run_dir, args.device)
