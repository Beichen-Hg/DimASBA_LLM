#!/bin/bash
# GPU 1: 训练日语和俄语数据集
# 每个数据集运行3个seed

set -e

GPU_ID=1
SEEDS=(42 123 456)

echo "=== GPU ${GPU_ID}: 开始训练日语和俄语数据集 ==="
echo "时间: $(date)"

# JPN finance
for seed in "${SEEDS[@]}"; do
    echo "--- [GPU ${GPU_ID}] 训练 d18_jpn_fin seed=${seed} ---"
    CUDA_VISIBLE_DEVICES=${GPU_ID} bash scripts/run_one.sh ${seed} d18_jpn_fin
done

# RUS restaurant
for seed in "${SEEDS[@]}"; do
    echo "--- [GPU ${GPU_ID}] 训练 d18_rus_rest seed=${seed} ---"
    CUDA_VISIBLE_DEVICES=${GPU_ID} bash scripts/run_one.sh ${seed} d18_rus_rest
done

echo "=== GPU ${GPU_ID}: 日语和俄语数据集训练完成 ==="
echo "时间: $(date)"
