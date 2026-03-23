#!/usr/bin/env python3
"""对比 W3 修复效果: Baseline vs Arousal Anti-Collapse"""

import json
from pathlib import Path

print("=" * 100)
print("W3 修复效果对比: Baseline vs Arousal Anti-Collapse")
print("=" * 100)
print()

# 目标数据集
target_datasets = ['jpn_hotel', 'deu_politics', 'zho_laptop']

# 读取 baseline_pure 结果
baseline_results = {}
for f in Path('outputs/runs').glob('20260317_*_baseline_pure_seed42/metrics.json'):
    full_name = f.parent.name
    parts = full_name.split('_')
    dataset = '_'.join(parts[2:-3])

    if dataset in target_datasets:
        with open(f) as fp:
            data = json.load(fp)
        baseline_results[dataset] = data

# 读取 w3_anti_collapse 结果
w3_results = {}
for f in Path('outputs/runs').glob('*_w3_anti_collapse_seed42/metrics.json'):
    full_name = f.parent.name
    # 提取数据集名称
    for dataset in target_datasets:
        if dataset in full_name:
            with open(f) as fp:
                data = json.load(fp)
            w3_results[dataset] = data
            break

print(f"Baseline 结果: {len(baseline_results)} 个数据集")
print(f"W3 Anti-Collapse 结果: {len(w3_results)} 个数据集")
print()

if len(w3_results) == 0:
    print("⚠️  没有找到 W3 Anti-Collapse 实验结果")
    print("请先运行: bash scripts/experiments/w3_anti_collapse/run_w3_experiments.sh")
    exit(1)

# 对比表格
print("详细对比:")
print("-" * 120)
print(f"{'Dataset':<20} {'Method':<25} {'RMSE_VA':<12} {'RMSE_A':<12} {'PCC_A':<10} {'std_gap_a':<12} {'改善':<12}")
print("-" * 120)

improvements = []
for dataset in target_datasets:
    if dataset not in baseline_results:
        print(f"{dataset:<20} ⚠️  缺少 baseline 结果")
        continue

    baseline = baseline_results[dataset]
    baseline_rmse_va = baseline.get('rmse_va', float('inf'))
    baseline_rmse_a = baseline.get('rmse_a', float('inf'))
    baseline_pcc_a = baseline.get('pcc_a', 0.0)
    baseline_std_gap = baseline.get('std_gap_a', 0.0)

    print(f"{dataset:<20} {'Baseline (pure)':<25} {baseline_rmse_va:<12.4f} {baseline_rmse_a:<12.4f} {baseline_pcc_a:<10.4f} {baseline_std_gap:<12.4f}")

    if dataset in w3_results:
        w3 = w3_results[dataset]
        w3_rmse_va = w3.get('rmse_va', float('inf'))
        w3_rmse_a = w3.get('rmse_a', float('inf'))
        w3_pcc_a = w3.get('pcc_a', 0.0)
        w3_std_gap = w3.get('std_gap_a', 0.0)

        # 计算改善
        rmse_va_improve = (baseline_rmse_va - w3_rmse_va) / baseline_rmse_va * 100
        rmse_a_improve = (baseline_rmse_a - w3_rmse_a) / baseline_rmse_a * 100
        pcc_a_improve = w3_pcc_a - baseline_pcc_a
        std_gap_improve = baseline_std_gap - w3_std_gap

        improve_str = f"RMSE_VA {rmse_va_improve:+.1f}%"

        print(f"{'':<20} {'+ Anti-Collapse':<25} {w3_rmse_va:<12.4f} {w3_rmse_a:<12.4f} {w3_pcc_a:<10.4f} {w3_std_gap:<12.4f} {improve_str:<12}")

        improvements.append({
            'dataset': dataset,
            'rmse_va_improve': rmse_va_improve,
            'rmse_a_improve': rmse_a_improve,
            'pcc_a_improve': pcc_a_improve,
            'std_gap_improve': std_gap_improve,
            'baseline_std_gap': baseline_std_gap
        })
    else:
        print(f"{'':<20} {'+ Anti-Collapse':<25} {'⚠️  未运行':<12}")

    print()

# 统计摘要
print("=" * 120)
print("统计摘要:")
print("=" * 120)
print()

if improvements:
    avg_rmse_va_improve = sum(imp['rmse_va_improve'] for imp in improvements) / len(improvements)
    avg_rmse_a_improve = sum(imp['rmse_a_improve'] for imp in improvements) / len(improvements)
    avg_pcc_a_improve = sum(imp['pcc_a_improve'] for imp in improvements) / len(improvements)
    avg_std_gap_improve = sum(imp['std_gap_improve'] for imp in improvements) / len(improvements)

    print(f"平均改善:")
    print(f"  RMSE_VA: {avg_rmse_va_improve:+.2f}%")
    print(f"  RMSE_A: {avg_rmse_a_improve:+.2f}%")
    print(f"  PCC_A: {avg_pcc_a_improve:+.4f}")
    print(f"  std_gap_a: {avg_std_gap_improve:+.4f} (方差坍缩减少)")
    print()

    print("按 std_gap_a 改善排序:")
    for i, imp in enumerate(sorted(improvements, key=lambda x: x['std_gap_improve'], reverse=True), 1):
        print(f"  {i}. {imp['dataset']:<20} std_gap_a 改善: {imp['std_gap_improve']:+.4f}  (baseline: {imp['baseline_std_gap']:.4f})")
    print()

    # 判断 W3 是否有效
    print("=" * 120)
    print("结论:")
    print("=" * 120)

    if avg_std_gap_improve > 0.05:
        print("✅ W3 (Arousal Anti-Collapse) 修复有效:")
        print(f"   - 平均 std_gap_a 减少 {avg_std_gap_improve:.4f}")
        print(f"   - 平均 PCC_A 提升 {avg_pcc_a_improve:+.4f}")
        print(f"   - 平均 RMSE_A 改善 {avg_rmse_a_improve:+.2f}%")
    elif avg_std_gap_improve > 0:
        print("⚠️  W3 修复效果微弱:")
        print(f"   - 平均 std_gap_a 仅减少 {avg_std_gap_improve:.4f}")
        print(f"   - 可能需要调整超参数或尝试其他方案 (ordinal regression)")
    else:
        print("❌ W3 修复无效或有害:")
        print(f"   - 平均 std_gap_a 增加 {-avg_std_gap_improve:.4f}")
        print(f"   - 需要重新设计 anti-collapse 方案")

else:
    print("⚠️  没有足够的数据进行对比")
