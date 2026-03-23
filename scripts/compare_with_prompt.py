#!/usr/bin/env python3
"""
对比 Baseline Pure, W1, W3 与 Prompt v2 的性能
目标：验证改进是否能达到 >15%
"""

import json
import sys
from pathlib import Path
from typing import Dict, List
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# 数据集列表
DATASETS = ["jpn_hotel", "eng_restaurant", "zho_laptop"]

# 实验配置
EXPERIMENTS = {
    "Prompt v2": {
        "path_template": "prompt_baselines_qwen3_8b/{dataset}/qwen3_8b_base_test_metrics.json",
        "metric_key": "test_rmse_va"
    },
    "Baseline Pure": {
        "path_pattern": "runs/*_{dataset}_baseline_pure_seed42/metrics.json",
        "metric_key": "test_rmse_va"
    },
    "W1 (Stronger Head)": {
        "path_pattern": "runs/*_{dataset}_w1_stronger_head*/metrics.json",
        "metric_key": "test_rmse_va"
    },
    "W3 (Anti-Collapse)": {
        "path_pattern": "runs/*_{dataset}_w3_anti_collapse*/metrics.json",
        "metric_key": "test_rmse_va"
    },
}


def find_latest_run(pattern: str) -> Path | None:
    """找到最新的实验结果"""
    matches = list(OUTPUTS_DIR.glob(pattern))
    if not matches:
        return None
    # 按修改时间排序，返回最新的
    return max(matches, key=lambda p: p.stat().st_mtime)


def load_metric(exp_name: str, dataset: str) -> float | None:
    """加载指定实验和数据集的指标"""
    config = EXPERIMENTS[exp_name]

    if "path_template" in config:
        # 固定路径
        path = OUTPUTS_DIR / config["path_template"].format(dataset=dataset)
    else:
        # 模式匹配
        pattern = config["path_pattern"].format(dataset=dataset)
        path = find_latest_run(pattern)

    if path is None or not path.exists():
        return None

    try:
        with open(path) as f:
            data = json.load(f)
        return data.get(config["metric_key"])
    except Exception as e:
        print(f"⚠️  加载失败 {exp_name} - {dataset}: {e}", file=sys.stderr)
        return None


def main():
    print("=" * 80)
    print("快速验证结果对比")
    print("=" * 80)
    print()

    # 收集所有结果
    results = []
    for dataset in DATASETS:
        row = {"Dataset": dataset}
        for exp_name in EXPERIMENTS:
            metric = load_metric(exp_name, dataset)
            row[exp_name] = metric
        results.append(row)

    # 创建 DataFrame
    df = pd.DataFrame(results)

    # 计算改善幅度
    baseline_col = "Prompt v2"
    for exp_name in EXPERIMENTS:
        if exp_name == baseline_col:
            continue
        col_name = f"{exp_name} vs Prompt"
        df[col_name] = ((df[baseline_col] - df[exp_name]) / df[baseline_col] * 100).round(2)

    # 计算平均值
    avg_row = {"Dataset": "**平均**"}
    for col in df.columns:
        if col == "Dataset":
            continue
        avg_row[col] = df[col].mean()
    df = pd.concat([df, pd.DataFrame([avg_row])], ignore_index=True)

    # 打印结果
    print("Test RMSE_VA 对比:")
    print("-" * 80)
    print(df.to_string(index=False))
    print()

    # 分析结果
    print("=" * 80)
    print("分析")
    print("=" * 80)
    print()

    prompt_avg = df[df["Dataset"] == "**平均**"]["Prompt v2"].values[0]
    print(f"Prompt v2 平均: {prompt_avg:.4f}")
    print()

    for exp_name in EXPERIMENTS:
        if exp_name == "Prompt v2":
            continue

        exp_avg = df[df["Dataset"] == "**平均**"][exp_name].values[0]
        if pd.isna(exp_avg):
            print(f"⚠️  {exp_name}: 数据缺失")
            continue

        improvement_col = f"{exp_name} vs Prompt"
        improvement = df[df["Dataset"] == "**平均**"][improvement_col].values[0]

        print(f"{exp_name}:")
        print(f"  平均 RMSE_VA: {exp_avg:.4f}")
        print(f"  vs Prompt v2: {improvement:+.2f}%")

        if improvement > 15:
            print(f"  ✅ 成功！改善 >15%")
        elif improvement > 10:
            print(f"  ⚠️  接近目标 (10-15%)")
        elif improvement > 0:
            print(f"  ⚠️  改善不足 (<10%)")
        else:
            print(f"  ❌ 性能下降")
        print()

    # 保存结果
    output_file = RESULTS_DIR / "quick_validation_summary.csv"
    df.to_csv(output_file, index=False)
    print(f"结果已保存到: {output_file}")
    print()

    # 决策建议
    print("=" * 80)
    print("决策建议")
    print("=" * 80)
    print()

    best_exp = None
    best_improvement = -float('inf')

    for exp_name in EXPERIMENTS:
        if exp_name == "Prompt v2":
            continue
        improvement_col = f"{exp_name} vs Prompt"
        improvement = df[df["Dataset"] == "**平均**"][improvement_col].values[0]
        if not pd.isna(improvement) and improvement > best_improvement:
            best_improvement = improvement
            best_exp = exp_name

    if best_improvement > 15:
        print(f"✅ 最佳方法: {best_exp} (改善 {best_improvement:+.2f}%)")
        print()
        print("建议:")
        print("1. 继续组合 W1 + W2 + W3")
        print("2. 添加更强正则化和数据增强")
        print("3. 目标: Full Pipeline 改善 >20%")
    elif best_improvement > 10:
        print(f"⚠️  最佳方法: {best_exp} (改善 {best_improvement:+.2f}%)")
        print()
        print("建议:")
        print("1. 组合多个改进方法")
        print("2. 进行超参数调优")
        print("3. 如果仍 <15%，考虑转向 Backbone-Agnostic")
    else:
        print(f"❌ 最佳方法: {best_exp} (改善 {best_improvement:+.2f}%)")
        print()
        print("建议:")
        print("1. 立即转向 Backbone-Agnostic 方向")
        print("2. 不对比 Prompt vs Fine-tuning")
        print("3. 只对比不同 backbone (Qwen3, Llama, Mistral)")
    print()


if __name__ == "__main__":
    main()
