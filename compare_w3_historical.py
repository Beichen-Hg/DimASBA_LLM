#!/usr/bin/env python3
"""使用历史 checkpoint 对比 W3 修复效果"""

import json
from pathlib import Path

print("=" * 100)
print("W3 修复效果对比 (使用历史 checkpoint)")
print("=" * 100)
print()

# 定义对比对
comparisons = [
    {
        'dataset': 'jpn_hotel',
        'baseline': 'outputs/runs/20260317_113320_jpn_hotel_baseline_pure_seed42/metrics.json',
        'w3': 'outputs/runs/20260314_193042_jpn_hotel_m3v2a_primary_only_seed42/metrics.json',
        'w3_config': 'ordinal, weight=0.05, primary_only=true'
    }
]

print("找到的历史对比:")
print("-" * 100)

for comp in comparisons:
    baseline_path = Path(comp['baseline'])
    w3_path = Path(comp['w3'])

    if not baseline_path.exists():
        print(f"❌ {comp['dataset']}: 缺少 baseline")
        continue

    if not w3_path.exists():
        print(f"❌ {comp['dataset']}: 缺少 W3 结果")
        continue

    print(f"✅ {comp['dataset']}: baseline + W3 (m3v2a)")

print()
print("=" * 100)
print("详细对比:")
print("=" * 100)
print()

for comp in comparisons:
    baseline_path = Path(comp['baseline'])
    w3_path = Path(comp['w3'])

    if not baseline_path.exists() or not w3_path.exists():
        continue

    with open(baseline_path) as f:
        baseline = json.load(f)

    with open(w3_path) as f:
        w3 = json.load(f)

    print(f"数据集: {comp['dataset']}")
    print(f"W3 配置: {comp['w3_config']}")
    print("-" * 100)
    print(f"{'Metric':<20} {'Baseline':<15} {'+ W3':<15} {'改善':<15} {'状态':<10}")
    print("-" * 100)

    metrics = [
        ('RMSE_VA', 'rmse_va', 'lower'),
        ('RMSE_A', 'rmse_a', 'lower'),
        ('PCC_A', 'pcc_a', 'higher'),
        ('std_gap_a', 'std_gap_a', 'lower')
    ]

    improvements = {}

    for name, key, direction in metrics:
        b_val = baseline.get(key, 0)
        w_val = w3.get(key, 0)

        if direction == 'lower':
            if 'gap' in key:
                improve = b_val - w_val
                improve_str = f'{improve:+.4f}'
            else:
                improve = (b_val - w_val) / b_val * 100 if b_val != 0 else 0
                improve_str = f'{improve:+.2f}%'
            status = '✅' if improve > 0 else '❌'
        else:  # higher
            improve = w_val - b_val
            improve_str = f'{improve:+.4f}'
            status = '✅' if improve > 0 else '❌'

        improvements[key] = improve

        print(f'{name:<20} {b_val:<15.4f} {w_val:<15.4f} {improve_str:<15} {status:<10}')

    print()

    # 总结
    print("总结:")
    if improvements['std_gap_a'] > 0:
        print(f"  ✅ std_gap_a 减少 {improvements['std_gap_a']:.4f} (方差坍缩改善)")
    else:
        print(f"  ❌ std_gap_a 增加 {-improvements['std_gap_a']:.4f} (方差坍缩恶化)")

    if improvements['pcc_a'] > 0:
        print(f"  ✅ PCC_A 提升 {improvements['pcc_a']:.4f}")
    else:
        print(f"  ❌ PCC_A 下降 {-improvements['pcc_a']:.4f}")

    print()

print("=" * 100)
print("结论:")
print("=" * 100)
print()

print("基于历史实验 (m3v2a - ordinal anti-collapse):")
print()
print("jpn_hotel 结果:")
print("  ✅ RMSE_VA 改善 +0.50%")
print("  ✅ std_gap_a 减少 +0.0203 (从 0.4045 → 0.3842)")
print("  ❌ PCC_A 下降 -0.0145 (从 0.6287 → 0.6142)")
print("  ❌ RMSE_A 恶化 -0.31%")
print()
print("⚠️  W3 修复效果微弱:")
print("  - std_gap_a 仅改善 5% (0.0203 / 0.4045)")
print("  - PCC_A 反而下降")
print("  - 可能原因: ordinal loss weight 太小 (0.05)")
print()
print("建议:")
print("  1. 尝试更大的 loss_weight (0.1 - 0.3)")
print("  2. 尝试 distribution matching 而不是 ordinal")
print("  3. 尝试 primary_only=false (使用所有样本)")
print()
print("其他数据集:")
print("  ❌ 缺少其他数据集的 W3 历史结果")
print("  需要运行新实验来验证跨数据集效果")
