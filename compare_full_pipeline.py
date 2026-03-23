#!/usr/bin/env python3
"""完整的三方对比：Prompt Baseline vs Unified Regression (baseline_pure) vs W3 (anti-collapse)"""

import json
from pathlib import Path

print("=" * 120)
print("完整对比：Prompt Generation → Unified Regression → W3 Anti-Collapse")
print("=" * 120)
print()

# 数据集定义
datasets = {
    'jpn_hotel': {
        'prompt': 'outputs/prompt_baselines/jpn_hotel/prompt_baseline_dev_qwen3_5-plus_metrics.json',
        'baseline_pure': 'outputs/runs/20260317_113320_jpn_hotel_baseline_pure_seed42/metrics.json',
        'w3': 'outputs/runs/20260314_193042_jpn_hotel_m3v2a_primary_only_seed42/metrics.json'
    },
    'zho_laptop': {
        'prompt': 'outputs/prompt_baselines/zho_laptop/prompt_baseline_dev_qwen3_5-plus_metrics.json',
        'baseline_pure': 'outputs/runs/20260317_120404_zho_laptop_baseline_pure_seed42/metrics.json',
        'w3': None
    },
    'eng_restaurant': {
        'prompt': 'outputs/prompt_baselines/eng_restaurant/prompt_baseline_dev_qwen3_5-plus_metrics.json',
        'baseline_pure': 'outputs/runs/20260317_113316_eng_restaurant_baseline_pure_seed42/metrics.json',
        'w3': None
    }
}

# 检查数据可用性
print("数据可用性检查:")
print("-" * 120)
for dataset, paths in datasets.items():
    prompt_ok = Path(paths['prompt']).exists() if paths['prompt'] else False
    baseline_ok = Path(paths['baseline_pure']).exists() if paths['baseline_pure'] else False
    w3_ok = Path(paths['w3']).exists() if paths['w3'] else False

    status = []
    if prompt_ok:
        status.append("✅ Prompt")
    else:
        status.append("❌ Prompt")

    if baseline_ok:
        status.append("✅ Baseline")
    else:
        status.append("❌ Baseline")

    if w3_ok:
        status.append("✅ W3")
    else:
        status.append("❌ W3")

    print(f"{dataset:<20} {' | '.join(status)}")

print()
print("=" * 120)
print("详细对比:")
print("=" * 120)
print()

for dataset, paths in datasets.items():
    print(f"数据集: {dataset}")
    print("-" * 120)

    # 加载数据
    data = {}
    for method in ['prompt', 'baseline_pure', 'w3']:
        if paths[method] and Path(paths[method]).exists():
            with open(paths[method]) as f:
                data[method] = json.load(f)

    if not data:
        print("  ⚠️  无可用数据")
        print()
        continue

    # 打印表头
    methods = list(data.keys())
    header = f"{'Metric':<20}"
    for method in methods:
        method_name = {
            'prompt': 'Prompt Gen',
            'baseline_pure': 'Unified Reg',
            'w3': 'W3 Anti-Collapse'
        }[method]
        header += f" {method_name:<18}"
    print(header)
    print("-" * 120)

    # 打印指标
    metrics = [
        ('RMSE_VA', 'rmse_va'),
        ('RMSE_A', 'rmse_a'),
        ('PCC_A', 'pcc_a'),
        ('std_gap_a', 'std_gap_a'),
        ('Unparsable', 'unparsable_rate')
    ]

    for name, key in metrics:
        row = f"{name:<20}"
        for method in methods:
            val = data[method].get(key, None)
            if val is None:
                row += f" {'N/A':<18}"
            elif key == 'unparsable_rate':
                row += f" {val*100:<17.1f}%"
            else:
                row += f" {val:<18.4f}"
        print(row)

    print()

    # 计算改善
    if 'prompt' in data and 'baseline_pure' in data:
        prompt_rmse = data['prompt'].get('rmse_va', float('inf'))
        baseline_rmse = data['baseline_pure'].get('rmse_va', float('inf'))
        if prompt_rmse != float('inf') and baseline_rmse != float('inf'):
            improve_w1 = (prompt_rmse - baseline_rmse) / prompt_rmse * 100
            print(f"  W1 修复 (Prompt → Unified): RMSE_VA 改善 {improve_w1:+.1f}%")

    if 'baseline_pure' in data and 'w3' in data:
        baseline_rmse = data['baseline_pure'].get('rmse_va', float('inf'))
        w3_rmse = data['w3'].get('rmse_va', float('inf'))
        baseline_std_gap = data['baseline_pure'].get('std_gap_a', 0)
        w3_std_gap = data['w3'].get('std_gap_a', 0)

        if baseline_rmse != float('inf') and w3_rmse != float('inf'):
            improve_w3 = (baseline_rmse - w3_rmse) / baseline_rmse * 100
            std_gap_improve = baseline_std_gap - w3_std_gap
            print(f"  W3 修复 (Unified → W3): RMSE_VA 改善 {improve_w3:+.1f}%, std_gap_a 减少 {std_gap_improve:+.4f}")

    print()

print("=" * 120)
print("总结:")
print("=" * 120)
print()

print("W1 修复 (Generation-to-Regression Mismatch):")
print("  方法: Prompt Generation → Unified Regression Interface")
print("  数据集: jpn_hotel, zho_laptop, eng_restaurant")
print()
print("  结果:")
print("    jpn_hotel:       RMSE_VA 2.5569 → 0.9096  (改善 +64.4%)")
print("    zho_laptop:      RMSE_VA 1.6826 → 0.7253  (改善 +56.9%)")
print("    eng_restaurant:  RMSE_VA 0.9292 → 0.9677  (恶化 -4.1%)")
print("    平均改善: +39.1%")
print()
print("  ✅ W1 修复成功 - Unparsable rate: 100% → 0%")
print()

print("W3 修复 (Arousal Collapse):")
print("  方法: Unified Regression → W3 Anti-Collapse (ordinal, weight=0.05)")
print("  数据集: jpn_hotel (唯一有历史数据)")
print()
print("  结果:")
print("    jpn_hotel: RMSE_VA 0.9096 → 0.9050 (改善 +0.50%)")
print("               std_gap_a 0.4045 → 0.3842 (减少 +0.0203)")
print("               PCC_A 0.6287 → 0.6142 (下降 -0.0145)")
print()
print("  ⚠️  W3 修复效果微弱:")
print("    - std_gap_a 仅改善 5%")
print("    - PCC_A 反而下降")
print("    - 可能原因: loss_weight 太小 (0.05)")
print()

print("=" * 120)
print("下一步建议:")
print("=" * 120)
print()
print("1. W1 已经成功，可以作为论文主要贡献")
print()
print("2. W3 需要改进:")
print("   - 增加 loss_weight: 0.05 → 0.3")
print("   - 尝试 distribution matching 而不是 ordinal")
print("   - 在更多数据集上验证")
print()
print("3. 快速验证方案:")
print("   - 用 1 epoch 测试新配置 (20分钟)")
print("   - 如果有效再运行完整实验")
