#!/usr/bin/env python3
"""
对比 Baseline Pure 和 Prompt Baseline Style 的性能
"""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs" / "runs"

# 查找结果文件
baseline_pure_metrics = None
prompt_opt_metrics = None

for run_dir in OUTPUTS_DIR.glob("*_jpn_hotel_baseline_pure_seed42"):
    metrics_file = run_dir / "metrics.json"
    if metrics_file.exists():
        baseline_pure_metrics = json.load(open(metrics_file))
        baseline_pure_dir = run_dir
        break

for run_dir in OUTPUTS_DIR.glob("*_jpn_hotel_prompt_baseline_style*"):
    metrics_file = run_dir / "metrics.json"
    if metrics_file.exists():
        prompt_opt_metrics = json.load(open(metrics_file))
        prompt_opt_dir = run_dir
        break

print("=" * 80)
print("Prompt 优化结果对比 - jpn_hotel")
print("=" * 80)
print()

if baseline_pure_metrics is None:
    print("❌ 未找到 Baseline Pure 结果")
    exit(1)

if prompt_opt_metrics is None:
    print("⚠️  Prompt 优化训练尚未完成或失败")
    print()
    print("请等待训练完成后再运行此脚本")
    print("监控训练: bash scripts/monitor_prompt_optimization.sh")
    exit(1)

print("Baseline Pure:")
print(f"  Run: {baseline_pure_dir.name}")
print(f"  Dev RMSE_VA:  {baseline_pure_metrics.get('best_dev_rmse_va', 'N/A'):.4f}")
print(f"  Test RMSE_VA: {baseline_pure_metrics.get('test_rmse_va', 'N/A'):.4f}")
print(f"  Test PCC_V:   {baseline_pure_metrics.get('test_pcc_v', 'N/A'):.4f}")
print(f"  Test PCC_A:   {baseline_pure_metrics.get('test_pcc_a', 'N/A'):.4f}")
print()

print("Prompt Baseline Style:")
print(f"  Run: {prompt_opt_dir.name}")
print(f"  Dev RMSE_VA:  {prompt_opt_metrics.get('best_dev_rmse_va', 'N/A'):.4f}")
print(f"  Test RMSE_VA: {prompt_opt_metrics.get('test_rmse_va', 'N/A'):.4f}")
print(f"  Test PCC_V:   {prompt_opt_metrics.get('test_pcc_v', 'N/A'):.4f}")
print(f"  Test PCC_A:   {prompt_opt_metrics.get('test_pcc_a', 'N/A'):.4f}")
print()

print("=" * 80)
print("改善幅度")
print("=" * 80)
print()

# 计算改善
baseline_test = baseline_pure_metrics.get('test_rmse_va', 0)
prompt_test = prompt_opt_metrics.get('test_rmse_va', 0)

if baseline_test > 0 and prompt_test > 0:
    improvement = (baseline_test - prompt_test) / baseline_test * 100

    print(f"Test RMSE_VA: {baseline_test:.4f} → {prompt_test:.4f}")
    print(f"改善: {improvement:+.2f}%")
    print()

    if improvement > 5:
        print("✅ 显著改善 (>5%)！")
        print()
        print("建议:")
        print("1. 在所有数据集上使用 Prompt Baseline Style")
        print("2. 这可以作为论文的一个贡献点")
        print("3. 进一步尝试 Soft Prompt Tuning")
    elif improvement > 2:
        print("⚠️  有改善 (2-5%)")
        print()
        print("建议:")
        print("1. 可以考虑使用 Prompt Baseline Style")
        print("2. 但不是关键因素")
        print("3. 继续 W1+W2+W3 优化")
    elif improvement > 0:
        print("⚠️  轻微改善 (<2%)")
        print()
        print("建议:")
        print("1. Prompt 不是关键因素")
        print("2. 继续 W1+W2+W3 优化")
        print("3. 不需要在所有数据集上测试 Prompt 优化")
    else:
        print("❌ 性能下降")
        print()
        print("建议:")
        print("1. 保持当前 Prompt")
        print("2. 继续 W1+W2+W3 优化")
else:
    print("❌ 无法计算改善幅度")

print()

# 详细对比
print("=" * 80)
print("详细对比")
print("=" * 80)
print()

metrics_to_compare = [
    ('best_dev_rmse_va', 'Dev RMSE_VA'),
    ('test_rmse_va', 'Test RMSE_VA'),
    ('test_rmse_v', 'Test RMSE_V'),
    ('test_rmse_a', 'Test RMSE_A'),
    ('test_pcc_v', 'Test PCC_V'),
    ('test_pcc_a', 'Test PCC_A'),
]

print(f"{'Metric':<20} {'Baseline':<12} {'Prompt Opt':<12} {'Change':<10}")
print("-" * 60)

for key, name in metrics_to_compare:
    baseline_val = baseline_pure_metrics.get(key, 0)
    prompt_val = prompt_opt_metrics.get(key, 0)

    if baseline_val > 0 and prompt_val > 0:
        # 对于 RMSE，越小越好；对于 PCC，越大越好
        if 'rmse' in key:
            change = (baseline_val - prompt_val) / baseline_val * 100
        else:  # pcc
            change = (prompt_val - baseline_val) / baseline_val * 100

        change_str = f"{change:+.2f}%"
        print(f"{name:<20} {baseline_val:<12.4f} {prompt_val:<12.4f} {change_str:<10}")
    else:
        print(f"{name:<20} {baseline_val:<12.4f} {prompt_val:<12.4f} {'N/A':<10}")

print()
