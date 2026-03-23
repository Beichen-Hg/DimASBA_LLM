#!/usr/bin/env python3
"""分析 baseline_pure 实验结果"""

import json
from pathlib import Path

results = []
for f in sorted(Path('outputs/runs').glob('20260317_*_baseline_pure_seed42/metrics.json')):
    with open(f) as fp:
        data = json.load(fp)

    dataset = f.parent.name.split('_', 3)[3].replace('_baseline_pure_seed42', '')

    results.append({
        'dataset': dataset,
        'rmse_va': data.get('rmse_va', None),
        'rmse_v': data.get('rmse_v', None),
        'rmse_a': data.get('rmse_a', None),
        'pcc_v': data.get('pcc_v', None),
        'pcc_a': data.get('pcc_a', None),
        'std_gap_a': data.get('std_gap_a', None),
        'pred_std_a': data.get('pred_std_a', None),
        'true_std_a': data.get('true_std_a', None),
        'num_train': data.get('num_train_samples', None)
    })

# 打印表格
print(f"{'Dataset':<20} {'RMSE_VA':<10} {'RMSE_V':<10} {'RMSE_A':<10} {'PCC_V':<10} {'PCC_A':<10} {'std_gap_a':<10}")
print('-' * 90)
for r in results:
    rmse_va = f"{r['rmse_va']:.4f}" if r['rmse_va'] is not None else "N/A"
    rmse_v = f"{r['rmse_v']:.4f}" if r['rmse_v'] is not None else "N/A"
    rmse_a = f"{r['rmse_a']:.4f}" if r['rmse_a'] is not None else "N/A"
    pcc_v = f"{r['pcc_v']:.4f}" if r['pcc_v'] is not None else "N/A"
    pcc_a = f"{r['pcc_a']:.4f}" if r['pcc_a'] is not None else "N/A"
    std_gap_a = f"{r['std_gap_a']:.4f}" if r['std_gap_a'] is not None else "N/A"

    print(f"{r['dataset']:<20} {rmse_va:<10} {rmse_v:<10} {rmse_a:<10} {pcc_v:<10} {pcc_a:<10} {std_gap_a:<10}")

# 统计
print("\n" + "=" * 90)
print("统计摘要:")
valid_rmse_va = [r['rmse_va'] for r in results if r['rmse_va'] is not None]
valid_pcc_a = [r['pcc_a'] for r in results if r['pcc_a'] is not None]
valid_std_gap_a = [r['std_gap_a'] for r in results if r['std_gap_a'] is not None]

if valid_rmse_va:
    print(f"  平均 RMSE_VA: {sum(valid_rmse_va)/len(valid_rmse_va):.4f}")
if valid_pcc_a:
    print(f"  平均 PCC_A: {sum(valid_pcc_a)/len(valid_pcc_a):.4f}")
if valid_std_gap_a:
    print(f"  平均 std_gap_a: {sum(valid_std_gap_a)/len(valid_std_gap_a):.4f}")
