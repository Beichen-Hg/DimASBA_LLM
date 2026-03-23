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

from src.eval.metrics_va import pcc_a, pcc_v, rmse_a, rmse_v, rmse_va
from src.eval.writer_va import write_predictions
from src.models.small_llm_regressor import build_small_llm_regressor, freeze_small_llm_layers
from src.train.train_small_llm_va import _build_va_norm_stats, _load_checkpoint, _merge_auxiliary_data, _predict
from src.train.calibration import make_calibrator
from src.data.dimabsa2026 import load_splits
from src.utils.device import setup_device

SEARCH_GROUP = [
    'jpn_hotel', 'eng_restaurant', 'deu_politics', 'eng_laptop',
    'zho_laptop', 'ukr_restaurant', 'zho_restaurant', 'eng_environmental_protection',
]
EXTERNAL_GROUP = [
    'rus_restaurant', 'tat_restaurant', 'pcm_politics', 'swa_politics', 'zho_environmental_protection',
]
REGISTRY = {
    'jpn_hotel': 'configs/methods/small_llm_qwen3_8b_base_jpn_hotel.yaml',
    'jpn_finance': 'configs/methods/small_llm_qwen3_8b_base_jpn_finance.yaml',
    'eng_restaurant': 'configs/methods/small_llm_qwen3_8b_base_eng_restaurant.yaml',
    'deu_politics': 'scripts/experiments/baseline_pure/deu_politics_baseline_pure.yaml',
    'eng_laptop': 'scripts/experiments/baseline_pure/eng_laptop_baseline_pure.yaml',
    'zho_laptop': 'configs/methods/small_llm_qwen3_8b_base_zho_laptop.yaml',
    'zho_finance': 'configs/methods/small_llm_qwen3_8b_base_zho_finance.yaml',
    'ukr_restaurant': 'scripts/experiments/baseline_pure/ukr_restaurant_baseline_pure.yaml',
    'zho_restaurant': 'scripts/experiments/baseline_pure/zho_restaurant_baseline_pure.yaml',
    'eng_environmental_protection': 'scripts/experiments/baseline_pure/eng_env_baseline_pure.yaml',
    'rus_restaurant': 'configs/methods/small_llm_qwen3_8b_base_rus_restaurant.yaml',
    'tat_restaurant': 'configs/methods/small_llm_qwen3_8b_base_tat_restaurant.yaml',
    'pcm_politics': 'configs/methods/small_llm_qwen3_8b_base_pcm_politics.yaml',
    'swa_politics': 'configs/methods/small_llm_qwen3_8b_base_swa_politics.yaml',
    'zho_environmental_protection': 'configs/methods/small_llm_qwen3_8b_base_zho_environmental_protection.yaml',
}


def ccc(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) == 0 or len(y) == 0:
        return 0.0
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    vx, vy = float(np.var(x)), float(np.var(y))
    mx, my = float(np.mean(x)), float(np.mean(y))
    cov = float(np.mean((x - mx) * (y - my)))
    denom = vx + vy + (mx - my) ** 2
    if denom < 1e-12:
        return 0.0
    return float(2.0 * cov / denom)


def resolve_targets(spec: str) -> list[str]:
    if spec == 'search_group':
        return SEARCH_GROUP
    if spec == 'external':
        return EXTERNAL_GROUP
    if spec == 'all':
        return SEARCH_GROUP + EXTERNAL_GROUP
    return [x.strip() for x in spec.split(',') if x.strip()]


def load_cfg(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def evaluate_split(preds: list[dict]) -> dict:
    if not preds:
        return {}
    vp = np.array([p['v_pred'] for p in preds], dtype=np.float64)
    ap = np.array([p['a_pred'] for p in preds], dtype=np.float64)
    vt = np.array([p['v_true'] for p in preds], dtype=np.float64)
    at = np.array([p['a_true'] for p in preds], dtype=np.float64)
    ccc_v = ccc(vp, vt)
    ccc_a = ccc(ap, at)
    pccv = pcc_v(vp, vt)
    pcca = pcc_a(ap, at)
    return {
        'rmse_v': round(rmse_v(vp, vt), 6),
        'rmse_a': round(rmse_a(ap, at), 6),
        'rmse_va': round(rmse_va(vp, ap, vt, at), 6),
        'pcc_v': round(pccv, 6),
        'pcc_a': round(pcca, 6),
        'pcc_macro': round((pccv + pcca) / 2.0, 6),
        'ccc_v': round(ccc_v, 6),
        'ccc_a': round(ccc_a, 6),
        'ccc_macro': round((ccc_v + ccc_a) / 2.0, 6),
        'pred_mean_v': round(float(np.mean(vp)), 6),
        'pred_std_v': round(float(np.std(vp)), 6),
        'true_mean_v': round(float(np.mean(vt)), 6),
        'true_std_v': round(float(np.std(vt)), 6),
        'pred_mean_a': round(float(np.mean(ap)), 6),
        'pred_std_a': round(float(np.std(ap)), 6),
        'true_mean_a': round(float(np.mean(at)), 6),
        'true_std_a': round(float(np.std(at)), 6),
        'std_gap_v': round(float(abs(np.std(vp) - np.std(vt))), 6),
        'std_gap_a': round(float(abs(np.std(ap) - np.std(at))), 6),
        'n': int(len(preds)),
    }


def build_eval_cfg(source_cfg: dict, target_cfg: dict, run_test: bool) -> dict:
    cfg = json.loads(json.dumps(source_cfg))
    for key in ['track', 'lang', 'domain', 'data_dir', 'train_file', 'dev_file', 'test_file']:
        cfg[key] = target_cfg[key]
    cfg['run_test'] = run_test
    cfg.setdefault('teacher', {})
    cfg['teacher']['enabled'] = False
    return cfg


def main():
    parser = argparse.ArgumentParser(description='Evaluate a unified small-LLM checkpoint on multiple datasets.')
    parser.add_argument('--checkpoint_run', required=True, help='Run dir containing config.yaml and checkpoint.pt')
    parser.add_argument('--targets', default='search_group', help='search_group | external | all | comma list')
    parser.add_argument('--run_test', action='store_true')
    parser.add_argument('--output_dir', default=None)
    parser.add_argument('--calibration', action='store_true', help='Apply per-target calibration using dev predictions')
    parser.add_argument('--calibration_method', default='adaptive',
                        help='Calibration method: ols|mean_shift|constrained|ridge_to_identity|ridge_to_identity_cv|adaptive|reliability_gated|tri_anchor')
    args = parser.parse_args()

    checkpoint_run = Path(args.checkpoint_run)
    source_cfg = load_cfg(checkpoint_run / 'config.yaml')
    device = setup_device(source_cfg.get('device', 'auto'))

    model, tokenizer, _ = build_small_llm_regressor(source_cfg)
    model.to(device)
    freeze_small_llm_layers(model, source_cfg.get('freeze_until', 0))
    _, load_report = _load_checkpoint(
        model,
        checkpoint_run / 'checkpoint.pt',
        cfg=source_cfg,
        load_backbone=True,
        load_head='always',
    )

    train_splits = load_splits(source_cfg)
    source_train = _merge_auxiliary_data(source_cfg, train_splits['train'])
    va_norm_stats = _build_va_norm_stats(source_train, source_cfg.get('va_target_normalization', False))

    targets = resolve_targets(args.targets)
    out_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / 'outputs' / 'evals' / 'small_llm_unified' / checkpoint_run.name
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for target in targets:
        cfg_path = PROJECT_ROOT / REGISTRY[target]
        target_cfg = load_cfg(cfg_path)
        eval_cfg = build_eval_cfg(source_cfg, target_cfg, args.run_test)
        splits = load_splits(eval_cfg)
        target_dir = out_dir / target
        target_dir.mkdir(parents=True, exist_ok=True)
        row = {'target': target, 'lang': eval_cfg['lang'], 'domain': eval_cfg['domain']}
        split_names = ['dev'] + (['test'] if args.run_test else [])
        cal_v, cal_a = None, None
        for split_name in split_names:
            preds = _predict(model, splits[split_name], tokenizer, device, eval_cfg, va_norm_stats=va_norm_stats)
            # Fit calibrators on dev, apply on test
            if args.calibration and split_name == 'dev':
                vp = np.array([p['v_pred'] for p in preds], dtype=np.float64)
                ap = np.array([p['a_pred'] for p in preds], dtype=np.float64)
                vt = np.array([p['v_true'] for p in preds], dtype=np.float64)
                at = np.array([p['a_true'] for p in preds], dtype=np.float64)
                cal_v = make_calibrator(args.calibration_method).fit(vp, vt)
                cal_a = make_calibrator(args.calibration_method).fit(ap, at)
                # Apply calibration to dev predictions too (for consistent metrics)
                for p in preds:
                    p['v_pred'] = round(float(np.clip(cal_v.transform(np.array([p['v_pred']]))[0], 1.0, 9.0)), 2)
                    p['a_pred'] = round(float(np.clip(cal_a.transform(np.array([p['a_pred']]))[0], 1.0, 9.0)), 2)
            elif args.calibration and split_name == 'test' and cal_v is not None:
                for p in preds:
                    p['v_pred'] = round(float(np.clip(cal_v.transform(np.array([p['v_pred']]))[0], 1.0, 9.0)), 2)
                    p['a_pred'] = round(float(np.clip(cal_a.transform(np.array([p['a_pred']]))[0], 1.0, 9.0)), 2)
            write_predictions(preds, target_dir / f'predictions_{split_name}.jsonl')
            metrics = evaluate_split(preds)
            if args.calibration and cal_v is not None:
                metrics['calibration_method'] = args.calibration_method
                metrics['calibration_v_params'] = cal_v.get_params()
                metrics['calibration_a_params'] = cal_a.get_params()
            for k, v in metrics.items():
                row[f'{split_name}_{k}'] = v
            (target_dir / f'metrics_{split_name}.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
        rows.append(row)

    summary = {
        'checkpoint_run': str(checkpoint_run),
        'load_report': load_report,
        'calibration': args.calibration,
        'calibration_method': args.calibration_method if args.calibration else None,
        'targets': rows,
    }
    for split_name in ['dev'] + (['test'] if args.run_test else []):
        for metric in ['rmse_va', 'ccc_macro', 'pcc_macro']:
            vals = [r.get(f'{split_name}_{metric}') for r in rows if isinstance(r.get(f'{split_name}_{metric}'), (int, float))]
            if vals:
                summary[f'{split_name}_macro_{metric}'] = round(float(np.mean(vals)), 6)

    (out_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    md = ['# Unified Small-LLM Checkpoint Evaluation', '']
    md.append(f'- `checkpoint_run`: `{checkpoint_run}`')
    md.append(f'- `targets`: `{args.targets}`')
    md.append(f'- `run_test`: `{args.run_test}`')
    if args.calibration:
        md.append(f'- `calibration`: `{args.calibration_method}`')
    md.append('')
    md.append('## Macro Summary')
    md.append('')
    md.append('| Metric | Value |')
    md.append('|---|---:|')
    for key in sorted(k for k in summary if k.startswith('dev_macro_') or k.startswith('test_macro_')):
        md.append(f'| {key} | {summary[key]} |')
    md.append('')
    md.append('## Per Target')
    md.append('')
    header = ['target', 'lang', 'domain', 'dev_rmse_va', 'dev_ccc_macro', 'dev_pcc_macro']
    if args.run_test:
        header += ['test_rmse_va', 'test_ccc_macro', 'test_pcc_macro']
    md.append('| ' + ' | '.join(header) + ' |')
    md.append('|' + '|'.join(['---'] * len(header)) + '|')
    for row in rows:
        vals = [str(row.get(h, '')) for h in header]
        md.append('| ' + ' | '.join(vals) + ' |')
    (out_dir / 'summary.md').write_text('\n'.join(md))

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f'Wrote unified evaluation to {out_dir}')


if __name__ == '__main__':
    main()
