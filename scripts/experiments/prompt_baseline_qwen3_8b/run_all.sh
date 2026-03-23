#!/bin/bash
# 运行所有数据集的 Qwen3-8B prompt baseline

set -e

PROJECT_ROOT="/home/zolihkmu/proposal/project"
SCRIPT="${PROJECT_ROOT}/scripts/run_local_llm_prompt_baseline.py"
OUTPUT_DIR="${PROJECT_ROOT}/outputs/prompt_baselines_qwen3_8b"
CONFIG_DIR="${PROJECT_ROOT}/scripts/experiments/baseline_pure"

# 数据集列表（优先运行关键数据集）
DATASETS=(
    "jpn_hotel"
    "zho_laptop"
    "eng_restaurant"
    "deu_politics"
    "zho_restaurant"
    "eng_env"
    "swa_politics"
    "ukr_politics"
)

mkdir -p "${OUTPUT_DIR}"

echo "========================================="
echo "Running Qwen3-8B Prompt Baseline"
echo "========================================="

for dataset in "${DATASETS[@]}"; do
    echo ""
    echo "Processing: ${dataset}"
    echo "-----------------------------------------"

    CONFIG="${CONFIG_DIR}/${dataset}_baseline_pure.yaml"
    OUTPUT="${OUTPUT_DIR}/${dataset}/qwen3_8b_base_dev.jsonl"
    MODEL_PATH="${PROJECT_ROOT}/outputs/cache/hf_models/Qwen__Qwen3-8B-Base"

    if [ ! -f "${CONFIG}" ]; then
        echo "WARNING: Config not found: ${CONFIG}"
        echo "Skipping ${dataset}"
        continue
    fi

    mkdir -p "${OUTPUT_DIR}/${dataset}"

    python3 "${SCRIPT}" \
        --config "${CONFIG}" \
        --split dev \
        --output "${OUTPUT}" \
        --model_name "${MODEL_PATH}" \
        --prompt_version v2 \
        --temperature 0.3 \
        --max_new_tokens 512 \
        --failure_policy neutral \
        --torch_dtype bfloat16

    echo "Done: ${dataset}"
done

echo ""
echo "========================================="
echo "All datasets processed!"
echo "========================================="
echo ""
echo "Evaluating results..."
echo ""

# 评估所有结果
for dataset in "${DATASETS[@]}"; do
    CONFIG="${CONFIG_DIR}/${dataset}_baseline_pure.yaml"
    PREDICTIONS="${OUTPUT_DIR}/${dataset}/qwen3_8b_base_dev.jsonl"

    if [ ! -f "${PREDICTIONS}" ]; then
        continue
    fi

    echo "Evaluating: ${dataset}"
    python3 "${PROJECT_ROOT}/scripts/eval_prompt_baseline_va.py" \
        --config "${CONFIG}" \
        --predictions "${PREDICTIONS}" \
        --split dev
done

echo ""
echo "All done!"
