#!/bin/bash
# Phase 2 - GPU 1: ZHO restaurant, ZHO laptop, ENG restaurant

set -e

GPU_ID=1
SEEDS=(42 123 456)

echo "=== GPU ${GPU_ID}: Phase 2 训练开始 ==="
echo "时间: $(date)"

# ZHO restaurant
for seed in "${SEEDS[@]}"; do
    echo "--- [GPU ${GPU_ID}] 训练 d18_zho_rest seed=${seed} ---"
    CUDA_VISIBLE_DEVICES=${GPU_ID} bash scripts/run_one.sh ${seed} d18_zho_rest
done

# ZHO laptop
for seed in "${SEEDS[@]}"; do
    echo "--- [GPU ${GPU_ID}] 训练 d18_zho_lap seed=${seed} ---"
    CUDA_VISIBLE_DEVICES=${GPU_ID} bash scripts/run_one.sh ${seed} d18_zho_lap
done

# ENG restaurant
for seed in "${SEEDS[@]}"; do
    echo "--- [GPU ${GPU_ID}] 训练 d18_eng_rest seed=${seed} ---"
    CUDA_VISIBLE_DEVICES=${GPU_ID} bash scripts/run_one.sh ${seed} d18_eng_rest
done

echo "=== GPU ${GPU_ID}: Phase 2 训练完成 ==="
echo "时间: $(date)"
