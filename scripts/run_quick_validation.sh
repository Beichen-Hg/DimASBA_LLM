#!/bin/bash
# 快速验证：W1, W2, W3 能否优于 Prompt v2
# 目标：在 3 个数据集上测试，改善 >15%

set -e

PROJECT_ROOT="/home/zolihkmu/proposal/project"
cd "$PROJECT_ROOT"

# 创建日志目录
mkdir -p logs/quick_validation

echo "========================================="
echo "快速验证实验：W1 + W2 + W3"
echo "目标：优于 Prompt v2 >15%"
echo "========================================="

# 数据集列表
DATASETS=("jpn_hotel" "eng_restaurant" "zho_laptop")

# GPU 分配
GPU_IDS=(0 1 2)

# 实验列表
EXPERIMENTS=(
    "w1_stronger_head:W1 (Stronger Head)"
    "w3_anti_collapse:W3 (Arousal Anti-Collapse)"
)

# 函数：运行单个实验
run_experiment() {
    local dataset=$1
    local exp_dir=$2
    local exp_name=$3
    local gpu_id=$4

    local config_file="scripts/experiments/${exp_dir}/${dataset}_${exp_dir}.yaml"

    if [ ! -f "$config_file" ]; then
        echo "⚠️  配置文件不存在: $config_file"
        return 1
    fi

    echo "🚀 启动实验: $exp_name - $dataset (GPU $gpu_id)"

    CUDA_VISIBLE_DEVICES=$gpu_id python src/train/train_small_llm_va.py \
        --config "$config_file" \
        > "logs/quick_validation/${dataset}_${exp_dir}.log" 2>&1 &

    local pid=$!
    echo "   PID: $pid"
    echo "$pid" >> "logs/quick_validation/pids.txt"
}

# 清空 PID 文件
> logs/quick_validation/pids.txt

echo ""
echo "Phase 1: W1 (Stronger Head) - 3 个数据集并行"
echo "========================================="

for i in "${!DATASETS[@]}"; do
    dataset="${DATASETS[$i]}"
    gpu_id="${GPU_IDS[$i]}"
    run_experiment "$dataset" "w1_stronger_head" "W1" "$gpu_id"
    sleep 2  # 避免同时启动导致资源竞争
done

echo ""
echo "等待 W1 实验完成..."
wait

echo ""
echo "✅ W1 实验完成"
echo ""

echo "Phase 2: W3 (Arousal Anti-Collapse) - 3 个数据集并行"
echo "========================================="

for i in "${!DATASETS[@]}"; do
    dataset="${DATASETS[$i]}"
    gpu_id="${GPU_IDS[$i]}"
    run_experiment "$dataset" "w3_anti_collapse" "W3" "$gpu_id"
    sleep 2
done

echo ""
echo "等待 W3 实验完成..."
wait

echo ""
echo "✅ W3 实验完成"
echo ""

echo "========================================="
echo "所有实验完成！"
echo "========================================="
echo ""
echo "下一步："
echo "1. 运行对比脚本: python scripts/compare_with_prompt.py"
echo "2. 查看结果: cat results/quick_validation_summary.txt"
echo ""
