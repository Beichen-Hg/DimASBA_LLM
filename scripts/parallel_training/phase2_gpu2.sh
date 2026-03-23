#!/bin/bash
# Phase 2 - GPU 2: ENG laptop, JPN hotel, TAT restaurant

set -e

GPU_ID=2
SEEDS=(42 123 456)

echo "=== GPU ${GPU_ID}: Phase 2 训练开始 ==="
echo "时间: $(date)"

# ENG laptop
for seed in "${SEEDS[@]}"; do
    echo "--- [GPU ${GPU_ID}] 训练 d18_eng_lap seed=${seed} ---"
    CUDA_VISIBLE_DEVICES=${GPU_ID} bash scripts/run_one.sh ${seed} d18_eng_lap
done

# JPN hotel
for seed in "${SEEDS[@]}"; do
    echo "--- [GPU ${GPU_ID}] 训练 d18_jpn_hotel seed=${seed} ---"
    CUDA_VISIBLE_DEVICES=${GPU_ID} bash scripts/run_one.sh ${seed} d18_jpn_hotel
done

# TAT restaurant
for seed in "${SEEDS[@]}"; do
    echo "--- [GPU ${GPU_ID}] 训练 d18_tat_rest seed=${seed} ---"
    CUDA_VISIBLE_DEVICES=${GPU_ID} bash scripts/run_one.sh ${seed} d18_tat_rest
done

echo "=== GPU ${GPU_ID}: Phase 2 训练完成 ==="
echo "时间: $(date)"
