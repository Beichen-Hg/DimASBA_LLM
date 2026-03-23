#!/usr/bin/env bash
# launch_baseline_pure.sh — 启动 8 个纯净 LLM baseline 实验
# 纯净 baseline: Qwen3-8B-Base + LoRA, 无辅助数据、无 stage1、无任何增强方法
#
# 数据泄露防护:
#   - 每个数据集独立训练，无跨数据集数据混合
#   - 无辅助数据 (auxiliary_data.enabled=false)
#   - 无 pretrain_from (从零开始)
#   - train/dev/test ID 无重叠已验证
set -euo pipefail
cd "$(dirname "$0")/../../.."

CONFIGS_DIR="scripts/experiments/baseline_pure"
LOG_DIR="outputs/logs/baseline_pure"
mkdir -p "$LOG_DIR"

# 8 个数据集分配到可用 GPU
# GPU 0: ~63GB free → 3 个实验
# GPU 2: ~43GB free → 3 个实验
# GPU 3: ~33GB free → 2 个实验
# GPU 1: 几乎满，跳过

declare -A GPU_MAP=(
  ["jpn_hotel_baseline_pure"]=0
  ["eng_restaurant_baseline_pure"]=0
  ["deu_politics_baseline_pure"]=0
  ["eng_laptop_baseline_pure"]=2
  ["zho_laptop_baseline_pure"]=2
  ["ukr_restaurant_baseline_pure"]=2
  ["zho_restaurant_baseline_pure"]=3
  ["eng_env_baseline_pure"]=3
)

for config_file in "$CONFIGS_DIR"/*.yaml; do
  name=$(basename "$config_file" .yaml)
  gpu=${GPU_MAP[$name]:-0}
  log_file="$LOG_DIR/${name}.log"

  echo "[$(date '+%H:%M:%S')] Launching $name on GPU $gpu ..."

  CUDA_VISIBLE_DEVICES=$gpu nohup bash scripts/run_one.sh 42 "$config_file" \
    > "$log_file" 2>&1 &

  echo "  PID=$!, log=$log_file"
  # 错开 5 秒避免同时加载模型
  sleep 5
done

echo ""
echo "=== All 8 baseline experiments launched ==="
echo "Monitor: tail -f $LOG_DIR/*.log"
echo "Check progress: for f in $LOG_DIR/*.log; do echo \"=== \$(basename \$f) ===\"; tail -3 \"\$f\"; done"
