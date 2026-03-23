#!/bin/bash
# Phase 3 - GPU 3: Track B数据集 (ENG env, DEU/PCM/SWA politics)

set -e

GPU_ID=3
SEEDS=(42 123 456)

echo "=== GPU ${GPU_ID}: Phase 3 训练开始 ==="
echo "时间: $(date)"

# ENG environmental_protection
for seed in "${SEEDS[@]}"; do
    echo "--- [GPU ${GPU_ID}] 训练 d18_eng_env seed=${seed} ---"
    CUDA_VISIBLE_DEVICES=${GPU_ID} bash scripts/run_one.sh ${seed} d18_eng_env
done

# DEU politics
for seed in "${SEEDS[@]}"; do
    echo "--- [GPU ${GPU_ID}] 训练 d18_deu_pol seed=${seed} ---"
    CUDA_VISIBLE_DEVICES=${GPU_ID} bash scripts/run_one.sh ${seed} d18_deu_pol
done

# PCM politics
for seed in "${SEEDS[@]}"; do
    echo "--- [GPU ${GPU_ID}] 训练 d18_pcm_pol seed=${seed} ---"
    CUDA_VISIBLE_DEVICES=${GPU_ID} bash scripts/run_one.sh ${seed} d18_pcm_pol
done

# SWA politics
for seed in "${SEEDS[@]}"; do
    echo "--- [GPU ${GPU_ID}] 训练 d18_swa_pol seed=${seed} ---"
    CUDA_VISIBLE_DEVICES=${GPU_ID} bash scripts/run_one.sh ${seed} d18_swa_pol
done

echo "=== GPU ${GPU_ID}: Phase 3 训练完成 ==="
echo "时间: $(date)"
