#!/bin/bash
# GPU 0: 训练所有中文数据集 (ZHO env, rest, lap)
# 每个数据集运行3个seed

set -e

GPU_ID=0
SEEDS=(42 123 456)

echo "=== GPU ${GPU_ID}: 开始训练中文数据集 ==="
echo "时间: $(date)"

# ZHO environmental_protection (已有最优结果，重新验证)
for seed in "${SEEDS[@]}"; do
    echo "--- [GPU ${GPU_ID}] 训练 d18d_arousal_amplify (ZHO env) seed=${seed} ---"
    CUDA_VISIBLE_DEVICES=${GPU_ID} bash scripts/run_one.sh ${seed} d18d_arousal_amplify
done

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

echo "=== GPU ${GPU_ID}: 所有中文数据集训练完成 ==="
echo "时间: $(date)"
