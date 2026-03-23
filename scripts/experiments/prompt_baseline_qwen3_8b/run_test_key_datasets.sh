#!/bin/bash
# 运行 3 个关键数据集的 Qwen3-8B prompt baseline（TEST SET，用于最终对比）

set -e

PROJECT_ROOT="/home/zolihkmu/proposal/project"
SCRIPT="${PROJECT_ROOT}/scripts/run_local_llm_prompt_baseline.py"
OUTPUT_DIR="${PROJECT_ROOT}/outputs/prompt_baselines_qwen3_8b"
CONFIG_DIR="${PROJECT_ROOT}/scripts/experiments/baseline_pure"
MODEL_PATH="${PROJECT_ROOT}/outputs/cache/hf_models/Qwen__Qwen3-8B-Base"

# 3 个关键数据集（与 Qwen3.5-plus prompt baseline 对应）
DATASETS=(
    "jpn_hotel"
    "zho_laptop"
    "eng_restaurant"
)

mkdir -p "${OUTPUT_DIR}"

echo "========================================="
echo "Running Qwen3-8B Prompt Baseline (TEST SET)"
echo "========================================="
echo ""
echo "⚠️  IMPORTANT: Using TEST SET for final comparison"
echo ""

for dataset in "${DATASETS[@]}"; do
    echo ""
    echo "Processing: ${dataset}"
    echo "-----------------------------------------"

    CONFIG="${CONFIG_DIR}/${dataset}_baseline_pure.yaml"
    OUTPUT="${OUTPUT_DIR}/${dataset}/qwen3_8b_base_test.jsonl"

    if [ ! -f "${CONFIG}" ]; then
        echo "WARNING: Config not found: ${CONFIG}"
        echo "Skipping ${dataset}"
        continue
    fi

    mkdir -p "${OUTPUT_DIR}/${dataset}"

    python3 "${SCRIPT}" \
        --config "${CONFIG}" \
        --split test \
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
echo "All key datasets processed!"
echo "========================================="
echo ""
echo "Evaluating results..."
echo ""

# 评估所有结果
for dataset in "${DATASETS[@]}"; do
    CONFIG="${CONFIG_DIR}/${dataset}_baseline_pure.yaml"
    PREDICTIONS="${OUTPUT_DIR}/${dataset}/qwen3_8b_base_test.jsonl"

    if [ ! -f "${PREDICTIONS}" ]; then
        continue
    fi

    echo "Evaluating: ${dataset}"
    python3 "${PROJECT_ROOT}/scripts/eval_prompt_baseline_va.py" \
        --config "${CONFIG}" \
        --predictions "${PREDICTIONS}" \
        --split test
done

echo ""
echo "All done!"
echo ""
echo "Summary:"
echo "--------"
for dataset in "${DATASETS[@]}"; do
    METRICS="${OUTPUT_DIR}/${dataset}/qwen3_8b_base_test_metrics.json"
    if [ -f "${METRICS}" ]; then
        echo ""
        echo "${dataset}:"
        python3 -c "import json; m=json.load(open('${METRICS}')); print(f\"  RMSE_VA: {m['rmse_va']:.4f}, PCC_A: {m['pcc_a']:.4f}, Unparsable: {m['unparsable_rate']:.2%}\")"
    fi
done
