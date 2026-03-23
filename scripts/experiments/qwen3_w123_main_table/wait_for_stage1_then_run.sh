#!/usr/bin/env bash
set -euo pipefail

TASK_NAME=${1:?usage: wait_for_stage1_then_run.sh <task_name> <gpu_id> <state_dir>}
GPU_ID=${2:?usage: wait_for_stage1_then_run.sh <task_name> <gpu_id> <state_dir>}
STATE_DIR=${3:?usage: wait_for_stage1_then_run.sh <task_name> <gpu_id> <state_dir>}

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SLEEP_SECONDS=${SLEEP_SECONDS:-30}
TIMEOUT_SECONDS=${TIMEOUT_SECONDS:-172800}
START_TS=$(date +%s)
STAGE1_FILE="$STATE_DIR/shared/w2_stage1_run.txt"
FAILED_FILE="$STATE_DIR/shared/w2_stage1_failed.txt"

timestamp() {
  date '+%F %T'
}

echo "[$(timestamp)] wait task=$TASK_NAME gpu=$GPU_ID state_dir=$STATE_DIR"

while true; do
  if [[ -f "$FAILED_FILE" ]]; then
    echo "[$(timestamp)] detected stage1 failure marker: $FAILED_FILE" >&2
    exit 1
  fi
  if [[ -f "$STAGE1_FILE" ]]; then
    break
  fi
  NOW_TS=$(date +%s)
  if (( NOW_TS - START_TS > TIMEOUT_SECONDS )); then
    echo "[$(timestamp)] timeout waiting for $STAGE1_FILE" >&2
    exit 1
  fi
  sleep "$SLEEP_SECONDS"
done

echo "[$(timestamp)] detected stage1 artifact: $(cat "$STAGE1_FILE")"
bash "$SCRIPT_DIR/run_task.sh" "$TASK_NAME" "$GPU_ID" "$STATE_DIR"
