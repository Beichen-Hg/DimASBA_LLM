#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../../.."

LOG_DIR="outputs/logs/translation_pivot_jpn_hotel_minipilot"
QUEUE_LOG="${LOG_DIR}/run_jpn_hotel_remaining_minipilots_gpu1.queue.log"
GPU_ID="${GPU_ID:-1}"
SEED="${SEED:-42}"

mkdir -p "$LOG_DIR"

run_one_experiment() {
  local config_path="$1"
  local tag_name="$2"
  local log_path="${LOG_DIR}/${tag_name}_gpu${GPU_ID}.log"

  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] START ${tag_name} on GPU ${GPU_ID}" | tee -a "$QUEUE_LOG"
  env CUDA_VISIBLE_DEVICES="${GPU_ID}" PYTHONUNBUFFERED=1 \
    bash scripts/run_one.sh "${SEED}" "${config_path}" 2>&1 | tee "${log_path}"

  local latest_run
  latest_run="$(ls -td outputs/runs/*"${tag_name}"_seed"${SEED}" 2>/dev/null | head -1 || true)"
  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] DONE ${tag_name} latest_run=${latest_run}" | tee -a "$QUEUE_LOG"
}

echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Queue start on GPU ${GPU_ID}" | tee -a "$QUEUE_LOG"

run_one_experiment \
  "scripts/experiments/qwen3_w123_main_table/translation_pivot/jpn_hotel_w3_piv_sup_only_minipilot.yaml" \
  "jpn_hotel_w3_piv_sup_only_minipilot"

run_one_experiment \
  "scripts/experiments/qwen3_w123_main_table/translation_pivot/jpn_hotel_w2_base_minipilot.yaml" \
  "jpn_hotel_w2_base_minipilot"

run_one_experiment \
  "scripts/experiments/qwen3_w123_main_table/translation_pivot/jpn_hotel_w2_piv_sup_only_minipilot.yaml" \
  "jpn_hotel_w2_piv_sup_only_minipilot"

echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Queue finished on GPU ${GPU_ID}" | tee -a "$QUEUE_LOG"
