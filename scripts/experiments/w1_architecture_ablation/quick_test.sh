#!/bin/bash
# 快速架构测试脚本 - 在jpn_hotel上测试不同配置

set -e

PROJECT_ROOT="/home/zolihkmu/proposal/project"
cd "$PROJECT_ROOT"

# 配置
DATASET="jpn_hotel"
QUICK_EPOCHS=2  # 快速测试只训练2个epoch
SEED=42

echo "=========================================="
echo "W1 Architecture Quick Test"
echo "Dataset: $DATASET"
echo "Epochs: $QUICK_EPOCHS"
echo "=========================================="
echo ""

# 测试不同的head类型
HEAD_TYPES=(
    "linear"
    "mlp:256"
    "mlp:512"
    "mlp:1024"
    "dual_mlp"
)

# 测试不同的pooling策略
POOLING_TYPES=(
    "last_token"
    "mean"
    "gated_last_mean"
)

# 函数: 运行单个实验
run_experiment() {
    local exp_name=$1
    local head_type=$2
    local pooling=$3
    
    echo "----------------------------------------"
    echo "Running: $exp_name"
    echo "  Head: $head_type"
    echo "  Pooling: $pooling"
    echo "----------------------------------------"
    
    # 创建临时配置
    local config_file="configs/w1_ablation_${exp_name}.yaml"
    
    # 基于原版W1配置，只修改head和pooling
    cat > "$config_file" << EOF
# Auto-generated config for $exp_name
amp: true
amp_dtype: bf16

arousal_anti_collapse:
  enabled: false

auxiliary_data:
  enabled: false  # 快速测试不用辅助数据

batch_size: 1
data_dir: data/DimABSA2026/task-dataset/track_a/subtask_1/jpn
dev_file: jpn_hotel_dev_task1.jsonl
device: auto
domain: hotel
eval_batch_size: 1
freeze_until: 24
grad_accum: 4
grad_clip: 1.0

# Head配置
EOF

    # 根据head_type添加配置
    if [[ "$head_type" == "linear" ]]; then
        echo "head_type: linear" >> "$config_file"
    elif [[ "$head_type" == mlp:* ]]; then
        local hidden_dim="${head_type#mlp:}"
        cat >> "$config_file" << EOF
head_type: mlp
head_hidden: $hidden_dim
head_dropout: 0.1
EOF
    elif [[ "$head_type" == "dual_mlp" ]]; then
        cat >> "$config_file" << EOF
head_type: dual_mlp
dual_head_mlp:
  shared_hidden: 512
  branch_hidden: 256
  dropout: 0.1
EOF
    fi

    # 添加其他配置
    cat >> "$config_file" << EOF

input_format: instruction_va_v1
lang: jpn

lora:
  alpha: 32
  bias: none
  dropout: 0.05
  enabled: true
  rank: 16
  target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  task_type: feature_extraction

loss: huber
lr: 0.0002
max_len: 192
n_epochs: $QUICK_EPOCHS
recipe_name: w1_ablation_${exp_name}
run_test: false
save_full_backbone_checkpoint: false
scheduler: cosine
seed: $SEED

small_llm:
  feature_dropout: 0.1
  gradient_checkpointing: true
  local_files_only: true
  model_name: outputs/cache/hf_models/Qwen__Qwen3-8B-Base
  pooling: $pooling
  prompt_template: 'You are a multilingual valence-arousal regression backbone.

    Read the text and the target aspect, then produce a hidden representation for
    continuous affect prediction.

    Aspect: {aspect}

    Text: {text}'
  torch_dtype: bfloat16

tag: w1_ablation_${exp_name}
task: small_llm_va

teacher:
  enabled: false

test_file: jpn_hotel_test_task1.jsonl
track: A
train_file: jpn_hotel_train_alltasks.jsonl
va_calibration: false
va_target_normalization: true
warmup_ratio: 0.1
weight_decay: 0.01
EOF

    # 运行训练
    python src/train/train_small_llm_va.py \
        --config "$config_file" \
        2>&1 | tee "logs/w1_ablation_${exp_name}.log"
    
    echo "✓ Completed: $exp_name"
    echo ""
}

# 创建日志目录
mkdir -p logs

# 测试1: Head类型消融 (使用gated_last_mean pooling)
echo "=========================================="
echo "Phase 1: Testing Head Types"
echo "=========================================="
echo ""

for head in "${HEAD_TYPES[@]}"; do
    exp_name="head_${head//:/_}"
    run_experiment "$exp_name" "$head" "gated_last_mean"
done

# 测试2: Pooling策略消融 (使用dual_mlp head)
echo "=========================================="
echo "Phase 2: Testing Pooling Strategies"
echo "=========================================="
echo ""

for pooling in "${POOLING_TYPES[@]}"; do
    exp_name="pooling_${pooling}"
    run_experiment "$exp_name" "dual_mlp" "$pooling"
done

echo "=========================================="
echo "All experiments completed!"
echo "=========================================="
echo ""
echo "Results saved in:"
echo "  - outputs/runs/*/metrics.json"
echo "  - logs/w1_ablation_*.log"
echo ""
echo "Run analysis:"
echo "  python scripts/experiments/w1_architecture_ablation/analyze_results.py"
