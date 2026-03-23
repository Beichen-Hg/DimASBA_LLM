#!/bin/bash
# 在指定 GPU 上运行单个数据集的 prompt baseline

set -e

if [ "$#" -ne 3 ]; then
    echo "Usage: $0 <dataset> <split> <gpu_id>"
    echo "Example: $0 jpn_hotel dev 0"
    exit 1
fi

DATASET=$1
SPLIT=$2
GPU_ID=$3

PROJECT_ROOT="/home/zolihkmu/proposal/project"
SCRIPT="${PROJECT_ROOT}/scripts/run_local_llm_prompt_baseline.py"
OUTPUT_DIR="${PROJECT_ROOT}/outputs/prompt_baselines_qwen3_8b"
CONFIG_DIR="${PROJECT_ROOT}/scripts/experiments/baseline_pure"
MODEL_PATH="${PROJECT_ROOT}/outputs/cache/hf_models/Qwen__Qwen3-8B-Base"

CONFIG="${CONFIG_DIR}/${DATASET}_baseline_pure.yaml"
OUTPUT="${OUTPUT_DIR}/${DATASET}/qwen3_8b_base_${SPLIT}.jsonl"

if [ ! -f "${CONFIG}" ]; then
    echo "ERROR: Config not found: ${CONFIG}"
    exit 1
fi

mkdir -p "${OUTPUT_DIR}/${DATASET}"

echo "========================================="
echo "Dataset: ${DATASET}"
echo "Split: ${SPLIT}"
echo "GPU: ${GPU_ID}"
echo "========================================="

# 设置 CUDA 设备
export CUDA_VISIBLE_DEVICES=${GPU_ID}

python3 "${SCRIPT}" \
    --config "${CONFIG}" \
    --split "${SPLIT}" \
    --output "${OUTPUT}" \
    --model_name "${MODEL_PATH}" \
    --prompt_version v2 \
    --temperature 0.3 \
    --max_new_tokens 512 \
    --failure_policy neutral \
    --torch_dtype bfloat16

echo ""
echo "Done: ${DATASET} (${SPLIT})"
echo ""

# 评估结果
echo "Evaluating..."
python3 "${PROJECT_ROOT}/scripts/eval_prompt_baseline_va.py" \
    --config "${CONFIG}" \
    --predictions "${OUTPUT}" \
    --split "${SPLIT}"

echo ""
echo "Results:"
METRICS="${OUTPUT_DIR}/${DATASET}/qwen3_8b_base_${SPLIT}_metrics.json"
if [ -f "${METRICS}" ]; then
    python3 -c "import json; m=json.load(open('${METRICS}')); print(f\"  RMSE_VA: {m['rmse_va']:.4f}, PCC_A: {m['pcc_a']:.4f}, Unparsable: {m['unparsable_rate']:.2%}\")"
fi
