#!/usr/bin/env python3
"""生成 baseline_pure vs 官方 benchmark 对比图表"""

import json
from pathlib import Path
import sys

# 读取 baseline_pure 结果
results = {}
for f in sorted(Path('outputs/runs').glob('20260317_*_baseline_pure_seed42/metrics.json')):
    with open(f) as fp:
        data = json.load(fp)

    # 从完整路径提取数据集名称
    full_name = f.parent.name  # 例如: 20260317_113316_eng_restaurant_baseline_pure_seed42
    parts = full_name.split('_')
    # 找到时间戳后的部分
    dataset = '_'.join(parts[2:-3])  # eng_restaurant

    results[dataset] = {
        'rmse_va': data.get('rmse_va'),
        'pcc_a': data.get('pcc_a'),
        'std_gap_a': data.get('std_gap_a')
    }

# 官方 benchmark (Track A - GPT-OSS 120B)
official_track_a = {
    'eng_restaurant': 1.4605,
    'eng_laptop': 1.5269,
    'jpn_hotel': 0.7188,
    'zho_restaurant': 1.0349,
    'zho_laptop': 0.8032
}

# 官方 benchmark (Track B - Llama-3.3 70B)
official_track_b = {
    'eng_env': 1.468,
    'deu_politics': 1.415
}

print("=" * 100)
print("Baseline Pure (Qwen3-8B) vs 官方 Benchmark 对比")
print("=" * 100)
print()

print("Track A 数据集 (vs GPT-OSS 120B):")
print("-" * 100)
print(f"{'Dataset':<20} {'Qwen3-8B':<12} {'GPT-OSS 120B':<15} {'差距':<12} {'改善率':<12} {'PCC_A':<10} {'std_gap_a':<10}")
print("-" * 100)

track_a_wins = 0
track_a_total = 0
for dataset, official_rmse in official_track_a.items():
    if dataset in results and results[dataset]['rmse_va'] is not None:
        our_rmse = results[dataset]['rmse_va']
        diff = our_rmse - official_rmse
        improve = (official_rmse - our_rmse) / official_rmse * 100
        pcc_a = results[dataset]['pcc_a']
        std_gap_a = results[dataset]['std_gap_a']

        status = "✅" if diff < 0 else "❌"
        print(f"{dataset:<20} {our_rmse:<12.4f} {official_rmse:<15.4f} {diff:>+11.4f} {improve:>+10.1f}% {status}  {pcc_a:<10.4f} {std_gap_a:<10.4f}")

        if diff < 0:
            track_a_wins += 1
        track_a_total += 1

print()
if track_a_total > 0:
    print(f"Track A 胜率: {track_a_wins}/{track_a_total} = {track_a_wins/track_a_total*100:.1f}%")
else:
    print(f"Track A 胜率: 0/0 (无匹配数据集)")
print()

print("Track B 数据集 (vs Llama-3.3 70B):")
print("-" * 100)
print(f"{'Dataset':<20} {'Qwen3-8B':<12} {'Llama-3.3 70B':<15} {'差距':<12} {'改善率':<12} {'PCC_A':<10} {'std_gap_a':<10}")
print("-" * 100)

track_b_wins = 0
track_b_total = 0
for dataset, official_rmse in official_track_b.items():
    if dataset in results and results[dataset]['rmse_va'] is not None:
        our_rmse = results[dataset]['rmse_va']
        diff = our_rmse - official_rmse
        improve = (official_rmse - our_rmse) / official_rmse * 100
        pcc_a = results[dataset]['pcc_a']
        std_gap_a = results[dataset]['std_gap_a']

        status = "✅" if diff < 0 else "❌"
        print(f"{dataset:<20} {our_rmse:<12.4f} {official_rmse:<15.4f} {diff:>+11.4f} {improve:>+10.1f}% {status}  {pcc_a:<10.4f} {std_gap_a:<10.4f}")

        if diff < 0:
            track_b_wins += 1
        track_b_total += 1

print()
if track_b_total > 0:
    print(f"Track B 胜率: {track_b_wins}/{track_b_total} = {track_b_wins/track_b_total*100:.1f}%")
else:
    print(f"Track B 胜率: 0/0 (无匹配数据集)")
print()

print("=" * 100)
total_count = track_a_total + track_b_total
if total_count > 0:
    print(f"总胜率: {track_a_wins + track_b_wins}/{total_count} = {(track_a_wins + track_b_wins)/total_count*100:.1f}%")
else:
    print(f"总胜率: 0/0 (无匹配数据集)")
print("=" * 100)
print()

# W3 诊断
print("W3 (Arousal Collapse) 诊断:")
print("-" * 100)
print(f"{'Dataset':<20} {'PCC_A':<10} {'std_gap_a':<12} {'严重程度':<10}")
print("-" * 100)

all_datasets = sorted(results.keys())
for dataset in all_datasets:
    if results[dataset]['pcc_a'] is not None:
        pcc_a = results[dataset]['pcc_a']
        std_gap_a = results[dataset]['std_gap_a']

        if std_gap_a > 0.3:
            severity = "🔴 严重"
        elif std_gap_a > 0.2:
            severity = "🟡 中等"
        else:
            severity = "🟢 轻微"

        print(f"{dataset:<20} {pcc_a:<10.4f} {std_gap_a:<12.4f} {severity}")

print()
print(f"平均 PCC_A: {sum(r['pcc_a'] for r in results.values() if r['pcc_a'] is not None) / len([r for r in results.values() if r['pcc_a'] is not None]):.4f}")
print(f"平均 std_gap_a: {sum(r['std_gap_a'] for r in results.values() if r['std_gap_a'] is not None) / len([r for r in results.values() if r['std_gap_a'] is not None]):.4f}")
