#!/bin/bash
# 简化版并行测试 - 修复版本

set -e

PROJECT_ROOT="/home/zolihkmu/proposal/project"
cd "$PROJECT_ROOT"

DATASET="jpn_hotel"
QUICK_EPOCHS=2
SEED=42

echo "=========================================="
echo "W1 Architecture Quick Test (Simplified)"
echo "Dataset: $DATASET"
echo "Epochs: $QUICK_EPOCHS"
echo "=========================================="
echo ""

# 检查GPU
NUM_GPUS=$(nvidia-smi --list-gpus 2>/dev/null | wc -l || echo "1")
echo "Available GPUs: $NUM_GPUS"
echo ""

# 创建目录
mkdir -p logs
mkdir -p configs

# 定义要测试的配置（简化版，只测试最重要的）
declare -A CONFIGS=(
    ["head_linear"]="linear:gated_last_mean"
    ["head_mlp_512"]="mlp_512:gated_last_mean"
    ["head_dual_mlp"]="dual_mlp:gated_last_mean"
    ["pooling_last_token"]="dual_mlp:last_token"
    ["pooling_mean"]="dual_mlp:mean"
)

# 函数：创建配置文件
create_config() {
    local exp_name=$1
    local head_type=$2
    local pooling=$3
    local config_file="configs/w1_ablation_${exp_name}.yaml"
    
    cat > "$config_file" << 'CONFIGEOF'
amp: true
amp_dtype: bf16
arousal_anti_collapse:
  enabled: false
auxiliary_data:
  enabled: false
batch_size: 1
data_dir: data/DimABSA2026/task-dataset/track_a/subtask_1/jpn
dev_file: jpn_hotel_dev_task1.jsonl
device: auto
domain: hotel
eval_batch_size: 1
freeze_until: 24
grad_accum: 4
grad_clip: 1.0
CONFIGEOF

    # 添加head配置
    if [[ "$head_type" == "linear" ]]; then
        echo "head_type: linear" >> "$config_file"
    elif [[ "$head_type" == "mlp_512" ]]; then
        cat >> "$config_file" << 'CONFIGEOF'
head_type: mlp
head_hidden: 512
head_dropout: 0.1
CONFIGEOF
    elif [[ "$head_type" == "dual_mlp" ]]; then
        cat >> "$config_file" << 'CONFIGEOF'
head_type: dual_mlp
dual_head_mlp:
  shared_hidden: 512
  branch_hidden: 256
  dropout: 0.1
CONFIGEOF
    fi

    # 添加其余配置
    cat >> "$config_file" << CONFIGEOF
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
CONFIGEOF

    echo "✓ Created config: $config_file"
}

# 创建所有配置文件
echo "Creating configuration files..."
for exp_name in "${!CONFIGS[@]}"; do
    IFS=':' read -r head_type pooling <<< "${CONFIGS[$exp_name]}"
    create_config "$exp_name" "$head_type" "$pooling"
done
echo ""

# 运行实验（顺序执行，更稳定）
echo "Starting experiments..."
echo ""

for exp_name in "${!CONFIGS[@]}"; do
    echo "----------------------------------------"
    echo "Running: $exp_name"
    echo "----------------------------------------"
    
    python src/train/train_small_llm_va.py \
        --config "configs/w1_ablation_${exp_name}.yaml" \
        2>&1 | tee "logs/w1_ablation_${exp_name}.log"
    
    echo "✓ Completed: $exp_name"
    echo ""
done

echo "=========================================="
echo "All experiments completed!"
echo "=========================================="
echo ""
echo "Run analysis:"
echo "  python scripts/experiments/w1_architecture_ablation/analyze_results.py"
