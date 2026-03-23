#!/bin/bash
# 快速测试：Prompt 优化能否提升 Fine-tuning 性能
# 在 jpn_hotel 上测试 Prompt Baseline 风格的 Prompt

set -e

PROJECT_ROOT="/home/zolihkmu/proposal/project"
cd "$PROJECT_ROOT"

mkdir -p logs/prompt_optimization

echo "========================================="
echo "Prompt 优化快速测试"
echo "========================================="
echo ""
echo "对比："
echo "1. Baseline Pure (当前 Prompt)"
echo "2. Prompt Baseline Style (更详细的 Prompt)"
echo ""
echo "数据集: jpn_hotel"
echo "预计时间: 2-3 小时"
echo ""

# 检查 Baseline Pure 结果是否存在
BASELINE_RESULT=$(ls -t outputs/runs/*_jpn_hotel_baseline_pure_seed42/metrics.json 2>/dev/null | head -1)

if [ -z "$BASELINE_RESULT" ]; then
    echo "⚠️  Baseline Pure 结果不存在，需要先运行 Baseline Pure"
    exit 1
fi

echo "✅ 找到 Baseline Pure 结果: $BASELINE_RESULT"
echo ""

# 运行 Prompt Baseline Style
echo "🚀 启动训练: Prompt Baseline Style"
echo ""

CUDA_VISIBLE_DEVICES=0 python src/train/train_small_llm_va.py \
    --config scripts/experiments/prompt_optimization/jpn_hotel_prompt_baseline_style.yaml \
    > logs/prompt_optimization/jpn_hotel_prompt_baseline_style.log 2>&1

echo ""
echo "✅ 训练完成"
echo ""

# 对比结果
echo "========================================="
echo "结果对比"
echo "========================================="
echo ""

PROMPT_RESULT=$(ls -t outputs/runs/*_jpn_hotel_prompt_baseline_style*/metrics.json 2>/dev/null | head -1)

if [ -z "$PROMPT_RESULT" ]; then
    echo "❌ Prompt Baseline Style 结果不存在"
    exit 1
fi

echo "Baseline Pure 结果:"
python3 -c "import json; data=json.load(open('$BASELINE_RESULT')); print(f\"  Test RMSE_VA: {data.get('test_rmse_va', 'N/A'):.4f}\")"

echo ""
echo "Prompt Baseline Style 结果:"
python3 -c "import json; data=json.load(open('$PROMPT_RESULT')); print(f\"  Test RMSE_VA: {data.get('test_rmse_va', 'N/A'):.4f}\")"

echo ""
echo "改善幅度:"
python3 << EOF
import json

baseline = json.load(open('$BASELINE_RESULT'))
prompt_opt = json.load(open('$PROMPT_RESULT'))

baseline_rmse = baseline.get('test_rmse_va', 0)
prompt_rmse = prompt_opt.get('test_rmse_va', 0)

if baseline_rmse > 0 and prompt_rmse > 0:
    improvement = (baseline_rmse - prompt_rmse) / baseline_rmse * 100
    print(f"  {improvement:+.2f}%")

    if improvement > 5:
        print("")
        print("✅ 显著改善 (>5%)！")
        print("建议: 在所有数据集上使用 Prompt Baseline Style")
    elif improvement > 2:
        print("")
        print("⚠️  有改善 (2-5%)")
        print("建议: 可以考虑使用，但不是关键因素")
    elif improvement > 0:
        print("")
        print("⚠️  轻微改善 (<2%)")
        print("建议: Prompt 不是关键因素，继续 W1+W2+W3")
    else:
        print("")
        print("❌ 性能下降")
        print("建议: 保持当前 Prompt，继续 W1+W2+W3")
else:
    print("  无法计算")
EOF

echo ""
echo "========================================="
echo "完成"
echo "========================================="
