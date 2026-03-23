#!/usr/bin/env python3
"""监控 Qwen3-8B prompt baseline 实验进度。"""
import json
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASETS = ["jpn_hotel", "zho_laptop", "eng_restaurant"]
SPLITS = ["dev", "test"]

print("=" * 80)
print("Qwen3-8B Prompt Baseline Progress Monitor")
print("=" * 80)
print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

for split in SPLITS:
    print(f"\n{'=' * 80}")
    print(f"{split.upper()} SET")
    print(f"{'=' * 80}\n")

    for dataset in DATASETS:
        output_dir = PROJECT_ROOT / f"outputs/prompt_baselines_qwen3_8b/{dataset}"
        predictions_file = output_dir / f"qwen3_8b_base_{split}.jsonl"
        metrics_file = output_dir / f"qwen3_8b_base_{split}_metrics.json"
        summary_file = output_dir / f"qwen3_8b_base_{split}_summary.json"

        print(f"{dataset}:")

        # 检查预测文件
        if predictions_file.exists():
            num_predictions = sum(1 for _ in predictions_file.open())
            print(f"  ✓ Predictions: {num_predictions} samples")
        else:
            print(f"  ⏳ Predictions: Not started")
            continue

        # 检查 summary
        if summary_file.exists():
            summary = json.loads(summary_file.read_text())
            total = summary.get("num_samples", 0)
            ok = summary.get("num_ok", 0)
            failed = summary.get("num_parse_failed", 0)
            rejected = summary.get("num_rejected", 0)

            if total > 0:
                progress = (ok + failed + rejected) / total * 100
                print(f"  Progress: {ok + failed + rejected}/{total} ({progress:.1f}%)")
                print(f"  OK: {ok}, Parse failed: {failed}, Rejected: {rejected}")

        # 检查指标
        if metrics_file.exists():
            metrics = json.loads(metrics_file.read_text())
            rmse_va = metrics.get("rmse_va", 0)
            pcc_a = metrics.get("pcc_a", 0)
            unparsable = metrics.get("unparsable_rate", 0)
            print(f"  ✓ Metrics: RMSE_VA={rmse_va:.4f}, PCC_A={pcc_a:.4f}, Unparsable={unparsable:.1%}")
        else:
            print(f"  ⏳ Metrics: Not evaluated yet")

        print()

print("\n" + "=" * 80)
print("Commands")
print("=" * 80)
print()
print("Monitor dev set progress:")
print("  watch -n 10 python3 monitor_prompt_baseline_progress.py")
print()
print("Monitor test set log:")
print("  tail -f outputs/prompt_test.log")
print()
print("Compare results (when dev set is done):")
print("  python3 compare_w1_qwen3_8b.py --split dev")
print()
print("Compare results (when test set is done):")
print("  python3 compare_w1_qwen3_8b.py --split test")
print()
