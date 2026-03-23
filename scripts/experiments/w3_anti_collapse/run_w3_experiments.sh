#!/bin/bash
# W3 Anti-Collapse 实验运行脚本
# 选择 3 个代表性数据集：jpn_hotel (最严重), deu_politics (严重), zho_laptop (最轻微)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

cd "$PROJECT_ROOT"

echo "=========================================="
echo "W3 Anti-Collapse 实验"
echo "=========================================="
echo ""
echo "实验设计:"
echo "  Baseline: baseline_pure (无 arousal_anti_collapse)"
echo "  Ours: baseline_pure + arousal_anti_collapse (distribution matching)"
echo ""
echo "数据集选择:"
echo "  1. jpn_hotel - std_gap_a=0.4045 (最严重)"
echo "  2. deu_politics - std_gap_a=0.3167 (严重)"
echo "  3. zho_laptop - std_gap_a=0.1427 (最轻微，作为对照)"
echo ""
echo "=========================================="
echo ""

# 检查配置文件
for dataset in jpn_hotel deu_politics zho_laptop; do
    config="scripts/experiments/w3_anti_collapse/${dataset}_w3_anti_collapse.yaml"
    if [ ! -f "$config" ]; then
        echo "❌ 配置文件不存在: $config"
        exit 1
    fi
    echo "✅ 找到配置: $config"
done

echo ""
echo "开始运行实验..."
echo ""

# 运行实验
for dataset in jpn_hotel deu_politics zho_laptop; do
    config="scripts/experiments/w3_anti_collapse/${dataset}_w3_anti_collapse.yaml"
    echo "=========================================="
    echo "运行: $dataset"
    echo "=========================================="

    bash scripts/run_one.sh 42 "$config"

    echo ""
    echo "✅ $dataset 完成"
    echo ""
done

echo "=========================================="
echo "所有实验完成！"
echo "=========================================="
echo ""
echo "结果位置: outputs/runs/*_w3_anti_collapse_seed42/"
echo ""
echo "下一步: 运行对比分析"
echo "  python3 compare_w3_fix.py"
