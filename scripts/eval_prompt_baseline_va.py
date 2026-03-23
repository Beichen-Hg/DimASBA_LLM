#!/usr/bin/env python3
"""Evaluate prompt-generation VA baseline outputs.

Usage:
  python3 project/scripts/eval_prompt_baseline_va.py \
    --config project/configs/methods/small_llm_qwen3_8b_base_jpn_hotel.yaml \
    --predictions project/outputs/prompt_baselines/jpn_hotel/prompt_baseline_dev_qwen3_5-plus.jsonl \
    --split dev
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dimabsa2026 import load_splits
from src.data.sample_keys import candidate_sample_keys, make_sample_key
from src.eval.metrics_va import pcc_a, pcc_v, rmse_a, rmse_v, rmse_va


def ccc(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) == 0 or len(y) == 0:
        return 0.0
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    vx = float(np.var(x))
    vy = float(np.var(y))
    mx = float(np.mean(x))
    my = float(np.mean(y))
    cov = float(np.mean((x - mx) * (y - my)))
    denom = vx + vy + (mx - my) ** 2
    if denom < 1e-12:
        return 0.0
    return float(2.0 * cov / denom)


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def build_gold_map(cfg: dict, split: str) -> tuple[dict[str, dict], int]:
    splits = load_splits(cfg)
    data = splits[split]
    gold = {}
    for sample in data:
        key = make_sample_key(sample["id"], sample["aspect_index"], sample.get("lang"))
        gold[key] = sample
    return gold, len(data)


def build_pred_map(rows: list[dict]) -> dict[str, dict]:
    pred_map: dict[str, dict] = {}
    for row in rows:
        key = row.get("sample_key")
        if not key:
            continue
        pred_map[key] = row
    return pred_map


def join_rows(gold_map: dict[str, dict], pred_map: dict[str, dict]) -> tuple[list[dict], list[str]]:
    joined: list[dict] = []
    missing: list[str] = []
    for gold_key, gold in gold_map.items():
        pred = pred_map.get(gold_key)
        if pred is None:
            alt_keys = candidate_sample_keys(gold["id"], gold["aspect_index"], gold.get("lang"))
            for alt in alt_keys:
                pred = pred_map.get(alt)
                if pred is not None:
                    break
        if pred is None:
            missing.append(gold_key)
            continue
        joined.append({"gold": gold, "pred": pred, "sample_key": gold_key})
    return joined, missing


def compute_metrics(joined: list[dict], total_gold: int, missing_keys: list[str]) -> dict:
    if not joined:
        return {
            "num_gold": total_gold,
            "num_joined": 0,
            "num_missing_predictions": len(missing_keys),
            "coverage": 0.0,
            "unparsable_rate": 1.0,
        }

    v_true = np.array([row["gold"]["v"] for row in joined], dtype=np.float64)
    a_true = np.array([row["gold"]["a"] for row in joined], dtype=np.float64)
    v_pred = np.array([row["pred"]["teacher_v"] for row in joined], dtype=np.float64)
    a_pred = np.array([row["pred"]["teacher_a"] for row in joined], dtype=np.float64)

    parse_failed_flags = np.array([
        1 if row["pred"].get("parse_failed", 0) else 0 for row in joined
    ], dtype=np.int64)

    ccc_v = ccc(v_pred, v_true)
    ccc_a = ccc(a_pred, a_true)
    pccv = pcc_v(v_pred, v_true)
    pcca = pcc_a(a_pred, a_true)
    metrics = {
        "num_gold": total_gold,
        "num_joined": len(joined),
        "num_missing_predictions": len(missing_keys),
        "coverage": round(len(joined) / max(total_gold, 1), 6),
        "rmse_v": round(rmse_v(v_pred, v_true), 6),
        "rmse_a": round(rmse_a(a_pred, a_true), 6),
        "rmse_va": round(rmse_va(v_pred, a_pred, v_true, a_true), 6),
        "pcc_v": round(pccv, 6),
        "pcc_a": round(pcca, 6),
        "pcc_macro": round((pccv + pcca) / 2.0, 6),
        "ccc_v": round(ccc_v, 6),
        "ccc_a": round(ccc_a, 6),
        "ccc_macro": round((ccc_v + ccc_a) / 2.0, 6),
        "pred_mean_v": round(float(np.mean(v_pred)), 6),
        "pred_std_v": round(float(np.std(v_pred)), 6),
        "pred_mean_a": round(float(np.mean(a_pred)), 6),
        "pred_std_a": round(float(np.std(a_pred)), 6),
        "true_mean_v": round(float(np.mean(v_true)), 6),
        "true_std_v": round(float(np.std(v_true)), 6),
        "true_mean_a": round(float(np.mean(a_true)), 6),
        "true_std_a": round(float(np.std(a_true)), 6),
        "num_parse_failed_rows": int(parse_failed_flags.sum()),
        "unparsable_rate": round((int(parse_failed_flags.sum()) + len(missing_keys)) / max(total_gold, 1), 6),
    }
    return metrics


def infer_summary_path(predictions: Path) -> Path:
    if predictions.name.endswith('.jsonl'):
        return predictions.with_name(predictions.stem + '_summary.json')
    return predictions.with_suffix('.summary.json')


def main():
    parser = argparse.ArgumentParser(description='Evaluate prompt-generation baseline outputs for VA.')
    parser.add_argument('--config', required=True, help='Method config YAML path')
    parser.add_argument('--predictions', required=True, help='Prompt baseline JSONL predictions path')
    parser.add_argument('--split', required=True, choices=['dev', 'test'])
    parser.add_argument('--output', default=None, help='Optional metrics JSON output path')
    parser.add_argument('--report', default=None, help='Optional Markdown report output path')
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    pred_path = Path(args.predictions)
    rows = load_jsonl(pred_path)
    gold_map, total_gold = build_gold_map(cfg, args.split)
    pred_map = build_pred_map(rows)
    joined, missing_keys = join_rows(gold_map, pred_map)
    metrics = compute_metrics(joined, total_gold, missing_keys)

    summary_path = infer_summary_path(pred_path)
    if summary_path.exists():
        try:
            metrics['generation_summary'] = json.loads(summary_path.read_text())
        except Exception:
            pass

    metrics.update({
        'config': str(Path(args.config)),
        'predictions': str(pred_path),
        'split': args.split,
    })

    out_path = Path(args.output) if args.output else pred_path.with_name(pred_path.stem + '_metrics.json')
    out_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2))

    report_path = Path(args.report) if args.report else pred_path.with_name(pred_path.stem + '_report.md')
    lines = [
        '# Prompt Baseline Evaluation',
        '',
        f'- `config`: `{args.config}`',
        f'- `predictions`: `{pred_path}`',
        f'- `split`: `{args.split}`',
        '',
        '## Metrics',
        '',
        '| Metric | Value |',
        '|---|---:|',
    ]
    ordered_keys = [
        'num_gold', 'num_joined', 'num_missing_predictions', 'coverage',
        'rmse_v', 'rmse_a', 'rmse_va',
        'pcc_v', 'pcc_a', 'pcc_macro',
        'ccc_v', 'ccc_a', 'ccc_macro',
        'pred_mean_v', 'pred_std_v', 'pred_mean_a', 'pred_std_a',
        'true_mean_v', 'true_std_v', 'true_mean_a', 'true_std_a',
        'num_parse_failed_rows', 'unparsable_rate',
    ]
    for key in ordered_keys:
        if key in metrics:
            lines.append(f'| {key} | {metrics[key]} |')
    if missing_keys:
        lines += ['', '## Missing Prediction Keys', '']
        for key in missing_keys[:50]:
            lines.append(f'- `{key}`')
        if len(missing_keys) > 50:
            lines.append(f'- ... and {len(missing_keys) - 50} more')
    report_path.write_text('\n'.join(lines))

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f'\nWrote metrics to {out_path}')
    print(f'Wrote report to {report_path}')


if __name__ == '__main__':
    main()
