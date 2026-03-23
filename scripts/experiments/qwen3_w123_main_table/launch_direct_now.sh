#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "$SCRIPT_DIR/../../.." && pwd)

SEED=${SEED:-42}
RUN_ID=${RUN_ID:-direct_qwen3_w123_$(date '+%Y%m%d_%H%M%S')_seed${SEED}}
STATE_DIR=${STATE_DIR_OVERRIDE:-"$PROJECT_ROOT/outputs/launchers/qwen3_w123_main_table/$RUN_ID"}
LOG_DIR="$STATE_DIR/logs"
STATUS_DIR="$STATE_DIR/status"
PID_DIR="$STATE_DIR/pids"
mkdir -p "$LOG_DIR" "$STATUS_DIR" "$PID_DIR" "$STATE_DIR/shared"
SKIP_STAGE1=${SKIP_STAGE1:-0}
SKIP_BASELINE=${SKIP_BASELINE:-0}
SKIP_W1=${SKIP_W1:-0}
SKIP_W2_WAIT=${SKIP_W2_WAIT:-0}

timestamp() {
  date '+%F %T'
}

write_status() {
  local task="$1"
  local status="$2"
  local detail="${3:-}"
  {
    echo "task=$task"
    echo "status=$status"
    echo "updated_at=$(date --iso-8601=seconds)"
    if [[ -n "$detail" ]]; then
      echo "detail=$detail"
    fi
  } > "$STATUS_DIR/${task}.env"
}

launch_bg() {
  local task="$1"
  local command="$2"
  local log_path="$LOG_DIR/${task}.$(date '+%Y%m%d_%H%M%S').log"
  echo "[$(timestamp)] launch task=$task log=$log_path"
  nohup bash -lc "cd '$PROJECT_ROOT' && $command" >"$log_path" 2>&1 &
  local pid=$!
  {
    echo "task=$task"
    echo "pid=$pid"
    echo "log=$log_path"
    echo "started_at=$(date --iso-8601=seconds)"
  } > "$PID_DIR/${task}.env"
  write_status "$task" "running" "pid=$pid"
}

prompt_baseline_ready() {
  local metrics=(
    "$PROJECT_ROOT/outputs/prompt_baselines_qwen3_8b/jpn_hotel/qwen3_8b_base_test_metrics.json"
    "$PROJECT_ROOT/outputs/prompt_baselines_qwen3_8b/eng_restaurant/qwen3_8b_base_test_metrics.json"
    "$PROJECT_ROOT/outputs/prompt_baselines_qwen3_8b/zho_laptop/qwen3_8b_base_test_metrics.json"
  )
  local path
  for path in "${metrics[@]}"; do
    if [[ ! -f "$path" ]]; then
      return 1
    fi
  done
  return 0
}

printf '%s\n' "$RUN_ID" > "$STATE_DIR/run_id.txt"
printf '%s\n' "$SEED" > "$STATE_DIR/seed.txt"

if prompt_baseline_ready; then
  write_status "prompt_baseline" "cached" "existing test metrics found"
else
  write_status "prompt_baseline" "missing" "test metrics missing; not relaunched in direct mode"
fi

if [[ "$SKIP_BASELINE" != "1" ]]; then
  launch_bg \
    "baseline_pure_gpu0" \
    "bash '$SCRIPT_DIR/run_task.sh' baseline_pure 0 '$STATE_DIR'"
fi

if [[ "$SKIP_W1" != "1" ]]; then
  launch_bg \
    "w1_direct_then_w3_gpu1" \
    "bash '$SCRIPT_DIR/run_task.sh' w1_direct 1 '$STATE_DIR' && bash '$SCRIPT_DIR/wait_for_stage1_then_run.sh' w1_w2_w3 1 '$STATE_DIR'"
fi

if [[ "$SKIP_W2_WAIT" != "1" ]]; then
  launch_bg \
    "w1_w2_wait_gpu2" \
    "bash '$SCRIPT_DIR/wait_for_stage1_then_run.sh' w1_w2 2 '$STATE_DIR'"
fi

if [[ "$SKIP_STAGE1" != "1" ]]; then
  launch_bg \
    "w2_stage1_gpu3" \
    "bash '$SCRIPT_DIR/run_task.sh' w2_stage1_shared 3 '$STATE_DIR' || { touch '$STATE_DIR/shared/w2_stage1_failed.txt'; exit 1; }"
fi

echo "[$(timestamp)] launched direct plan in $STATE_DIR"
