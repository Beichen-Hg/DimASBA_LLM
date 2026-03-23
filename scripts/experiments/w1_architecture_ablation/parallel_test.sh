#!/bin/bash
# 并行架构测试脚本 - 同时在多个GPU上测试不同配置

set -e

PROJECT_ROOT="/home/zolihkmu/proposal/project"
cd "$PROJECT_ROOT"

# 配置
DATASET="jpn_hotel"
QUICK_EPOCHS=2
SEED=42

echo "=========================================="
echo "W1 Architecture Parallel Test"
echo "Dataset: $DATASET"
echo "Epochs: $QUICK_EPOCHS"
echo "=========================================="
echo ""

# 检查可用GPU
NUM_GPUS=$(nvidia-smi --list-gpus | wc -l)
echo "Available GPUs: $NUM_GPUS"
echo ""

if [ "$NUM_GPUS" -lt 2 ]; then
    echo "⚠️  Warning: Only $NUM_GPUS GPU available. Parallel testing requires multiple GPUs."
    echo "   Falling back to sequential testing..."
    bash scripts/experiments/w1_architecture_ablation/quick_test.sh
    exit 0
fi

# 创建日志目录
mkdir -p logs

# 函数: 在指定GPU上运行实验
run_on_gpu() {
    local gpu_id=$1
    local exp_name=$2
    local head_type=$3
    local pooling=$4
    
    echo "----------------------------------------"
    echo "GPU $gpu_id: Starting $exp_name"
    echo "  Head: $head_type"
    echo "  Pooling: $pooling"
    echo "----------------------------------------"
    
    # 创建临时配置
    local config_file="configs/w1_ablation_${exp_name}.yaml"
    
    cat > "$config_file" << EOF
amp: true
amp_dtype: bf16

arousal_anti_collapse:
  enabled: false

auxiliary_data:
  enabled: false

batch_size: 1
data_dir: data/DimABSA2026/task-dataset/track_a/subtask_1/jpn
dev_file: jpn_hotel_dev_task1.jsonl
device: cuda:$gpu_id
domain: hotel
eval_batch_size: 1
freeze_until: 24
grad_accum: 4
grad_clip: 1.0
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

    # 后台运行训练
    CUDA_VISIBLE_DEVICES=$gpu_id python src/train/train_small_llm_va.py \
        --config "$config_file" \
        > "logs/w1_ablation_${exp_name}.log" 2>&1 &
    
    local pid=$!
    echo "GPU $gpu_id: Started $exp_name (PID: $pid)"
    echo ""
    
    # 返回PID
    echo $pid
}

# 定义实验配置
declare -a EXPERIMENTS=(
    "head_linear:linear:gated_last_mean"
    "head_mlp_256:mlp:256:gated_last_mean"
    "head_mlp_512:mlp:512:gated_last_mean"
    "head_mlp_1024:mlp:1024:gated_last_mean"
    "head_dual_mlp:dual_mlp:gated_last_mean"
    "pooling_last_token:dual_mlp:last_token"
    "pooling_mean:dual_mlp:mean"
    "pooling_gated_last_mean:dual_mlp:gated_last_mean"
)

# 启动并行实验
echo "Starting parallel experiments..."
echo ""

PIDS=()
gpu_id=0

for exp_config in "${EXPERIMENTS[@]}"; do
    IFS=':' read -r exp_name head_type pooling <<< "$exp_config"
    
    # 如果head_type包含数字，说明是mlp:hidden格式
    if [[ "$head_type" == "mlp" ]]; then
        head_type="mlp:$pooling"
        pooling="${exp_config##*:}"
    fi
    
    # 在当前GPU上启动实验
    pid=$(run_on_gpu $gpu_id "$exp_name" "$head_type" "$pooling")
    PIDS+=($pid)
    
    # 轮换GPU
    gpu_id=$(( (gpu_id + 1) % NUM_GPUS ))
    
    # 如果所有GPU都在使用，等待一个完成
    if [ ${#PIDS[@]} -ge $NUM_GPUS ]; then
        echo "All GPUs busy, waiting for one to finish..."
        wait -n
        # 移除已完成的PID
        for i in "${!PIDS[@]}"; do
            if ! kill -0 "${PIDS[$i]}" 2>/dev/null; then
                unset 'PIDS[$i]'
            fi
        done
        PIDS=("${PIDS[@]}")  # 重新索引数组
    fi
    
    # 短暂延迟避免同时启动
    sleep 5
done

# 等待所有实验完成
echo ""
echo "Waiting for all experiments to complete..."
wait

echo ""
echo "=========================================="
echo "All parallel experiments completed!"
echo "=========================================="
echo ""
echo "Results saved in:"
echo "  - outputs/runs/*/metrics.json"
echo "  - logs/w1_ablation_*.log"
echo ""
echo "Run analysis:"
echo "  python scripts/experiments/w1_architecture_ablation/analyze_results.py"
