#!/bin/bash
# GPU 2: 训练乌克兰语和中文finance数据集
# 每个数据集运行3个seed

set -e

GPU_ID=2
SEEDS=(42 123 456)

echo "=== GPU ${GPU_ID}: 开始训练乌克兰语和中文finance数据集 ==="
echo "时间: $(date)"

# UKR restaurant
for seed in "${SEEDS[@]}"; do
    echo "--- [GPU ${GPU_ID}] 训练 d18_ukr_rest seed=${seed} ---"
    CUDA_VISIBLE_DEVICES=${GPU_ID} bash scripts/run_one.sh ${seed} d18_ukr_rest
done

# ZHO finance
for seed in "${SEEDS[@]}"; do
    echo "--- [GPU ${GPU_ID}] 训练 d18_zho_fin seed=${seed} ---"
    CUDA_VISIBLE_DEVICES=${GPU_ID} bash scripts/run_one.sh ${seed} d18_zho_fin
done

echo "=== GPU ${GPU_ID}: 乌克兰语和中文finance数据集训练完成 ==="
echo "时间: $(date)"
