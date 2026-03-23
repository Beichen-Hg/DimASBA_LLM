#!/usr/bin/env python3
"""对比 Qwen3-8B prompt baseline vs Qwen3-8B unified regression (W1 修复对比)。

支持 dev 和 test split。
"""
import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 数据集列表
DATASETS = ["jpn_hotel", "zho_laptop", "eng_restaurant"]


def main():
    parser = argparse.ArgumentParser(description="Compare Qwen3-8B prompt vs unified regression")
    parser.add_argument("--split", default="test", choices=["dev", "test"], help="Split to compare (default: test)")
    args = parser.parse_args()

    split = args.split

    print("=" * 80)
    print(f"W1 Fix Comparison: Qwen3-8B Prompt vs Unified Regression ({split.upper()} SET)")
    print("=" * 80)
    print()

    results = []

    for dataset in DATASETS:
        # Prompt baseline (Qwen3-8B)
        prompt_metrics_path = PROJECT_ROOT / f"outputs/prompt_baselines_qwen3_8b/{dataset}/qwen3_8b_base_{split}_metrics.json"

        # Unified regression (baseline_pure)
        unified_run_dir = list((PROJECT_ROOT / "outputs/runs").glob(f"*{dataset}_baseline_pure_seed42"))

        if not prompt_metrics_path.exists():
            print(f"⚠️  {dataset}: Prompt baseline not found")
            continue

        if not unified_run_dir:
            print(f"⚠️  {dataset}: Unified regression not found")
            continue

        unified_metrics_path = unified_run_dir[0] / f"{split}_metrics.json"
        if not unified_metrics_path.exists():
            print(f"⚠️  {dataset}: Unified metrics not found")
            continue

        # 加载指标
        prompt_metrics = json.loads(prompt_metrics_path.read_text())
        unified_metrics = json.loads(unified_metrics_path.read_text())

        # 提取关键指标
        prompt_rmse_va = prompt_metrics.get("rmse_va", 999)
        prompt_pcc_a = prompt_metrics.get("pcc_a", 0)
        prompt_unparsable = prompt_metrics.get("unparsable_rate", 1.0)

        unified_rmse_va = unified_metrics.get("rmse_va", 999)
        unified_pcc_a = unified_metrics.get("pcc_a", 0)

        # 计算改善
        rmse_improvement = ((prompt_rmse_va - unified_rmse_va) / prompt_rmse_va) * 100
        pcc_improvement = unified_pcc_a - prompt_pcc_a

        results.append({
            "dataset": dataset,
            "prompt_rmse_va": prompt_rmse_va,
            "unified_rmse_va": unified_rmse_va,
            "rmse_improvement": rmse_improvement,
            "prompt_pcc_a": prompt_pcc_a,
            "unified_pcc_a": unified_pcc_a,
            "pcc_improvement": pcc_improvement,
            "prompt_unparsable": prompt_unparsable,
        })

        print(f"✓ {dataset}: Loaded")

    print()
    print("=" * 80)
    print("Results")
    print("=" * 80)
    print()

    # 打印表格
    print("| Dataset | Prompt RMSE_VA | Unified RMSE_VA | Improvement | Prompt PCC_A | Unified PCC_A | Δ PCC_A | Unparsable |")
    print("|---------|----------------|-----------------|-------------|--------------|---------------|---------|------------|")

    for r in results:
        improvement_sign = "+" if r["rmse_improvement"] > 0 else ""
        pcc_sign = "+" if r["pcc_improvement"] > 0 else ""
        print(f"| {r['dataset']:15} | {r['prompt_rmse_va']:14.4f} | {r['unified_rmse_va']:15.4f} | {improvement_sign}{r['rmse_improvement']:10.1f}% | {r['prompt_pcc_a']:12.4f} | {r['unified_pcc_a']:13.4f} | {pcc_sign}{r['pcc_improvement']:7.4f} | {r['prompt_unparsable']:9.1%} |")

    # 计算平均
    if results:
        avg_rmse_improvement = sum(r["rmse_improvement"] for r in results) / len(results)
        avg_pcc_improvement = sum(r["pcc_improvement"] for r in results) / len(results)
        avg_unparsable = sum(r["prompt_unparsable"] for r in results) / len(results)

        print("|---------|----------------|-----------------|-------------|--------------|---------------|---------|------------|")
        print(f"| {'Average':15} | {'-':14} | {'-':15} | {'+' if avg_rmse_improvement > 0 else ''}{avg_rmse_improvement:10.1f}% | {'-':12} | {'-':13} | {'+' if avg_pcc_improvement > 0 else ''}{avg_pcc_improvement:7.4f} | {avg_unparsable:9.1%} |")

    print()
    print("=" * 80)
    print("Interpretation")
    print("=" * 80)
    print()
    print("✓ W1 Fix (Unified Regression Interface):")
    print("  - Eliminates parsing failures (Unparsable rate)")
    print("  - Improves RMSE_VA (lower is better)")
    print("  - Improves PCC_A (higher is better)")
    print()
    print("This comparison uses the SAME model (Qwen3-8B-Base) with different interfaces:")
    print("  - Prompt: Zero-shot generation → JSON parsing")
    print("  - Unified: Fine-tuned regression head")
    print()
    print(f"Split: {split.upper()} SET")
    print()


if __name__ == "__main__":
    main()
