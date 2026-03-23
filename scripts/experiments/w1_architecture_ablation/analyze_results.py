#!/usr/bin/env python3
"""分析W1架构消融实验结果"""

import json
from pathlib import Path
from typing import Dict, List
import sys

def load_results() -> Dict[str, Dict]:
    """加载所有w1_ablation实验的结果"""
    results = {}
    runs_dir = Path("outputs/runs")
    
    for run_dir in runs_dir.glob("*w1_ablation*"):
        metrics_file = run_dir / "metrics.json"
        if metrics_file.exists():
            with open(metrics_file) as f:
                data = json.load(f)
            
            # 提取实验名称
            exp_name = run_dir.name.split("_seed")[0]
            exp_name = exp_name.replace("_w1_ablation_", "")
            
            results[exp_name] = data
    
    return results

def analyze_head_ablation(results: Dict[str, Dict]):
    """分析Head类型消融"""
    print("=" * 80)
    print("Head Type Ablation Analysis")
    print("=" * 80)
    print()
    
    head_results = {k: v for k, v in results.items() if k.startswith("head_")}
    
    if not head_results:
        print("⚠️  No head ablation results found")
        return
    
    # 排序并打印
    print(f"{'Head Type':<20} {'RMSE_VA':<12} {'PCC_A':<10} {'std_gap_a':<12} {'Best Epoch':<12}")
    print("-" * 80)
    
    sorted_results = sorted(head_results.items(), key=lambda x: x[1].get('rmse_va', 999))
    
    baseline_rmse = None
    for exp_name, data in sorted_results:
        head_type = exp_name.replace("head_", "")
        rmse_va = data.get('rmse_va', 'N/A')
        pcc_a = data.get('pcc_a', 'N/A')
        std_gap_a = data.get('std_gap_a', 'N/A')
        best_epoch = data.get('best_epoch', 'N/A')
        
        # 记录baseline
        if head_type == "linear" and isinstance(rmse_va, float):
            baseline_rmse = rmse_va
        
        # 计算改善
        improvement = ""
        if baseline_rmse and isinstance(rmse_va, float) and head_type != "linear":
            improve_pct = ((baseline_rmse - rmse_va) / baseline_rmse) * 100
            improvement = f" ({improve_pct:+.1f}%)"
        
        print(f"{head_type:<20} {rmse_va:<12.4f}{improvement:<12} {pcc_a:<10.4f} "
              f"{std_gap_a:<12.4f} {best_epoch:<12}")
    
    print()
    
    # 找出最佳配置
    best_exp = sorted_results[0]
    print(f"✓ Best Head Type: {best_exp[0].replace('head_', '')}")
    print(f"  RMSE_VA: {best_exp[1]['rmse_va']:.4f}")
    print()

def analyze_pooling_ablation(results: Dict[str, Dict]):
    """分析Pooling策略消融"""
    print("=" * 80)
    print("Pooling Strategy Ablation Analysis")
    print("=" * 80)
    print()
    
    pooling_results = {k: v for k, v in results.items() if k.startswith("pooling_")}
    
    if not pooling_results:
        print("⚠️  No pooling ablation results found")
        return
    
    # 排序并打印
    print(f"{'Pooling':<20} {'RMSE_VA':<12} {'PCC_A':<10} {'std_gap_a':<12} {'Best Epoch':<12}")
    print("-" * 80)
    
    sorted_results = sorted(pooling_results.items(), key=lambda x: x[1].get('rmse_va', 999))
    
    baseline_rmse = None
    for exp_name, data in sorted_results:
        pooling = exp_name.replace("pooling_", "")
        rmse_va = data.get('rmse_va', 'N/A')
        pcc_a = data.get('pcc_a', 'N/A')
        std_gap_a = data.get('std_gap_a', 'N/A')
        best_epoch = data.get('best_epoch', 'N/A')
        
        # 记录baseline
        if pooling == "last_token" and isinstance(rmse_va, float):
            baseline_rmse = rmse_va
        
        # 计算改善
        improvement = ""
        if baseline_rmse and isinstance(rmse_va, float) and pooling != "last_token":
            improve_pct = ((baseline_rmse - rmse_va) / baseline_rmse) * 100
            improvement = f" ({improve_pct:+.1f}%)"
        
        print(f"{pooling:<20} {rmse_va:<12.4f}{improvement:<12} {pcc_a:<10.4f} "
              f"{std_gap_a:<12.4f} {best_epoch:<12}")
    
    print()
    
    # 找出最佳配置
    best_exp = sorted_results[0]
    print(f"✓ Best Pooling: {best_exp[0].replace('pooling_', '')}")
    print(f"  RMSE_VA: {best_exp[1]['rmse_va']:.4f}")
    print()

def generate_recommendations(results: Dict[str, Dict]):
    """生成推荐配置"""
    print("=" * 80)
    print("Recommendations")
    print("=" * 80)
    print()
    
    # 找出最佳head
    head_results = {k: v for k, v in results.items() if k.startswith("head_")}
    if head_results:
        best_head = min(head_results.items(), key=lambda x: x[1].get('rmse_va', 999))
        print(f"✓ Best Head Type: {best_head[0].replace('head_', '')}")
        print(f"  RMSE_VA: {best_head[1]['rmse_va']:.4f}")
        print(f"  PCC_A: {best_head[1]['pcc_a']:.4f}")
        print()
    
    # 找出最佳pooling
    pooling_results = {k: v for k, v in results.items() if k.startswith("pooling_")}
    if pooling_results:
        best_pooling = min(pooling_results.items(), key=lambda x: x[1].get('rmse_va', 999))
        print(f"✓ Best Pooling: {best_pooling[0].replace('pooling_', '')}")
        print(f"  RMSE_VA: {best_pooling[1]['rmse_va']:.4f}")
        print(f"  PCC_A: {best_pooling[1]['pcc_a']:.4f}")
        print()
    
    # 生成推荐配置
    if head_results and pooling_results:
        print("Recommended Configuration:")
        print("-" * 80)
        best_head_name = best_head[0].replace('head_', '')
        best_pooling_name = best_pooling[0].replace('pooling_', '')
        
        print(f"head_type: {best_head_name}")
        print(f"pooling: {best_pooling_name}")
        print()
        
        # 预期性能
        avg_rmse = (best_head[1]['rmse_va'] + best_pooling[1]['rmse_va']) / 2
        print(f"Expected RMSE_VA: ~{avg_rmse:.4f}")
        print()
        
        print("Next Steps:")
        print("1. 在完整数据集上验证推荐配置")
        print("2. 测试推荐配置的组合效果")
        print("3. 如果效果好，在所有数据集上运行")

def main():
    print("Loading results...")
    results = load_results()
    
    if not results:
        print("⚠️  No results found. Run experiments first:")
        print("  bash scripts/experiments/w1_architecture_ablation/quick_test.sh")
        sys.exit(1)
    
    print(f"Found {len(results)} experiments")
    print()
    
    # 分析head消融
    analyze_head_ablation(results)
    
    # 分析pooling消融
    analyze_pooling_ablation(results)
    
    # 生成推荐
    generate_recommendations(results)

if __name__ == "__main__":
    main()
