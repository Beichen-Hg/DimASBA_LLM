#!/usr/bin/env bash
set -euo pipefail

GPU_ID=${1:?usage: launch_full_suite.sh <gpu_id> <state_dir>}
STATE_DIR=${2:?usage: launch_full_suite.sh <gpu_id> <state_dir>}

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "$SCRIPT_DIR/../../.." && pwd)
RUN_TASK="$SCRIPT_DIR/run_task.sh"
SEED=${SEED:-42}
MEM_FREE_THRESHOLD_MB=${MEM_FREE_THRESHOLD_MB:-1000}
POLL_SECONDS=${POLL_SECONDS:-120}

TASKS=(
  qwen3_conflict_stage2_12ds_ref
  qwen3_conflict_stage2_12ds_loso_jpn_hotel
  qwen3_conflict_stage2_12ds_loso_jpn_finance
  qwen3_conflict_stage2_12ds_loso_rus_restaurant
  qwen3_conflict_stage2_12ds_loso_zho_finance
  qwen3_conflict_stage2_12ds_loso_zho_environmental_protection
  qwen3_conflict_stage2_12ds_loso_pcm_politics
  qwen3_conflict_stage2_12ds_restore_eng_environmental_protection
  qwen3_conflict_stage2_12ds_weight_added_half
  qwen3_conflict_stage2_12ds_weight_added_quarter
  qwen3_conflict_stage2_12ds_weight_cjk_soft
  qwen3_conflict_stage2_12ds_moe_ref
  qwen3_conflict_stage2_12ds_moe_added_half
)

timestamp() {
  date '+%F %T'
}

gpu_mem_used_mb() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sed -n "$((GPU_ID + 1))p"
}

wait_for_gpu_free() {
  while true; do
    local used_mb
    used_mb=$(gpu_mem_used_mb)
    if [[ -z "$used_mb" ]]; then
      echo "[$(timestamp)] failed to read GPU${GPU_ID} memory usage" >&2
      exit 1
    fi
    if (( used_mb < MEM_FREE_THRESHOLD_MB )); then
      echo "[$(timestamp)] GPU${GPU_ID} is free enough (${used_mb} MiB used)"
      return
    fi
    echo "[$(timestamp)] waiting for GPU${GPU_ID}; currently ${used_mb} MiB used, threshold=${MEM_FREE_THRESHOLD_MB}"
    sleep "$POLL_SECONDS"
  done
}

echo "[$(timestamp)] full suite queued on GPU${GPU_ID} state_dir=${STATE_DIR} seed=${SEED}"
mkdir -p "$STATE_DIR"

bash "$RUN_TASK" generate "$GPU_ID" "$STATE_DIR"
wait_for_gpu_free

echo "[$(timestamp)] starting isolated Stage1"
bash "$RUN_TASK" qwen3_conflict_stage1_12ds "$GPU_ID" "$STATE_DIR"

for task in "${TASKS[@]}"; do
  echo "[$(timestamp)] starting task ${task}"
  bash "$RUN_TASK" "$task" "$GPU_ID" "$STATE_DIR"
done

echo "[$(timestamp)] full suite finished"
