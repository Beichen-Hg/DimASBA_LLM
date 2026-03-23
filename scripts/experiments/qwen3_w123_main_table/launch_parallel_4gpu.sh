#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "$SCRIPT_DIR/../../.." && pwd)

SEED=${SEED:-42}
GPU_LIST_RAW=${GPU_LIST:-0,1,2,3}
GPU_FREE_MEM_MAX_MIB=${GPU_FREE_MEM_MAX_MIB:-2048}
GPU_FREE_UTIL_MAX=${GPU_FREE_UTIL_MAX:-10}
POLL_SECONDS=${POLL_SECONDS:-60}

RUN_ID=${RUN_ID:-$(date '+%Y%m%d_%H%M%S')_seed${SEED}}
STATE_DIR="$PROJECT_ROOT/outputs/launchers/qwen3_w123_main_table/$RUN_ID"
LOG_DIR="$STATE_DIR/logs"
STATUS_DIR="$STATE_DIR/status"
PID_DIR="$STATE_DIR/pids"
SHARED_DIR="$STATE_DIR/shared"
mkdir -p "$LOG_DIR" "$STATUS_DIR" "$PID_DIR" "$SHARED_DIR"

IFS=',' read -r -a GPU_LIST <<< "$GPU_LIST_RAW"

declare -A TASK_STATUS
declare -A TASK_PID
declare -A TASK_GPU
declare -A TASK_LOG

PENDING_TASKS=("w2_stage1_shared" "baseline_pure" "w1_direct")
STAGE1_ENQUEUED=0

timestamp() {
  date '+%F %T'
}

task_status_file() {
  local task="$1"
  echo "$STATUS_DIR/${task}.env"
}

write_status() {
  local task="$1"
  local status="$2"
  local detail="${3:-}"
  TASK_STATUS["$task"]="$status"
  {
    echo "task=$task"
    echo "status=$status"
    echo "updated_at=$(date --iso-8601=seconds)"
    if [[ -n "${TASK_GPU[$task]:-}" ]]; then
      echo "gpu=${TASK_GPU[$task]}"
    fi
    if [[ -n "${TASK_PID[$task]:-}" ]]; then
      echo "pid=${TASK_PID[$task]}"
    fi
    if [[ -n "${TASK_LOG[$task]:-}" ]]; then
      echo "log=${TASK_LOG[$task]}"
    fi
    if [[ -n "$detail" ]]; then
      echo "detail=$detail"
    fi
  } > "$(task_status_file "$task")"
}

append_event() {
  local message="$1"
  echo "[$(timestamp)] $message" | tee -a "$STATE_DIR/launcher.log"
}

gpu_is_schedulable() {
  local gpu="$1"
  local line util mem apps
  line=$(nvidia-smi -i "$gpu" --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | head -1)
  util=$(echo "$line" | awk -F',' '{gsub(/ /, "", $1); print $1}')
  mem=$(echo "$line" | awk -F',' '{gsub(/ /, "", $2); print $2}')
  apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^$/d;/No running processes found/d')
  if [[ -n "$apps" ]]; then
    return 1
  fi
  if (( mem > GPU_FREE_MEM_MAX_MIB )); then
    return 1
  fi
  if (( util > GPU_FREE_UTIL_MAX )); then
    return 1
  fi
  return 0
}

gpu_has_our_active_job() {
  local gpu="$1"
  local task
  for task in "${!TASK_PID[@]}"; do
    if [[ "${TASK_STATUS[$task]:-}" == "running" && "${TASK_GPU[$task]:-}" == "$gpu" ]]; then
      return 0
    fi
  done
  return 1
}

task_exists_in_pending() {
  local needle="$1"
  local task
  for task in "${PENDING_TASKS[@]}"; do
    if [[ "$task" == "$needle" ]]; then
      return 0
    fi
  done
  return 1
}

prepend_pending_tasks() {
  local new_tasks=("$@")
  local merged=()
  local task
  for task in "${new_tasks[@]}"; do
    if [[ -n "$task" ]] \
      && ! task_exists_in_pending "$task" \
      && [[ "${TASK_STATUS[$task]:-pending}" != "success" ]] \
      && [[ "${TASK_STATUS[$task]:-pending}" != "failed" ]]; then
      merged+=("$task")
    fi
  done
  for task in "${PENDING_TASKS[@]}"; do
    merged+=("$task")
  done
  PENDING_TASKS=("${merged[@]}")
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

launch_task() {
  local task="$1"
  local gpu="$2"
  local log_path="$LOG_DIR/${task}.gpu${gpu}.$(date '+%Y%m%d_%H%M%S').log"
  append_event "launch task=$task gpu=$gpu log=$log_path"
  (
    cd "$PROJECT_ROOT"
    bash "$SCRIPT_DIR/run_task.sh" "$task" "$gpu" "$STATE_DIR"
  ) >"$log_path" 2>&1 &
  local pid=$!
  TASK_PID["$task"]="$pid"
  TASK_GPU["$task"]="$gpu"
  TASK_LOG["$task"]="$log_path"
  echo "$pid" > "$PID_DIR/${task}.pid"
  write_status "$task" "running" "launched by scheduler"
}

task_is_ready() {
  local task="$1"
  case "$task" in
    w1_w2|w1_w2_w3)
      [[ "${TASK_STATUS[w2_stage1_shared]:-pending}" == "success" ]]
      ;;
    *)
      return 0
      ;;
  esac
}

poll_active_tasks() {
  local task exit_code
  for task in "${!TASK_PID[@]}"; do
    if [[ "${TASK_STATUS[$task]:-}" != "running" ]]; then
      continue
    fi
    if kill -0 "${TASK_PID[$task]}" 2>/dev/null; then
      continue
    fi
    if wait "${TASK_PID[$task]}"; then
      exit_code=0
    else
      exit_code=$?
    fi
    if (( exit_code == 0 )); then
      append_event "finish task=$task gpu=${TASK_GPU[$task]} status=success"
      write_status "$task" "success" "completed"
      if [[ "$task" == "w2_stage1_shared" && "$STAGE1_ENQUEUED" -eq 0 ]]; then
        prepend_pending_tasks "w1_w2" "w1_w2_w3"
        STAGE1_ENQUEUED=1
        append_event "stage1 finished; queued dependent tasks w1_w2 and w1_w2_w3"
      fi
    else
      append_event "finish task=$task gpu=${TASK_GPU[$task]} status=failed exit_code=$exit_code"
      write_status "$task" "failed" "exit_code=$exit_code"
      if [[ "$task" == "w2_stage1_shared" ]]; then
        write_status "w1_w2" "failed" "dependency_failed:w2_stage1_shared"
        write_status "w1_w2_w3" "failed" "dependency_failed:w2_stage1_shared"
        append_event "stage1 failed; marked dependent tasks as failed"
      fi
    fi
  done
}

all_terminal() {
  local tasks=("$@")
  local task status
  for task in "${tasks[@]}"; do
    status="${TASK_STATUS[$task]:-pending}"
    if [[ "$status" == "pending" || "$status" == "running" ]]; then
      return 1
    fi
  done
  return 0
}

select_next_task() {
  local selected=""
  local remaining=()
  local task status
  for task in "${PENDING_TASKS[@]}"; do
    status="${TASK_STATUS[$task]:-pending}"
    if [[ "$status" == "success" || "$status" == "failed" || "$status" == "running" ]]; then
      continue
    fi
    if ! task_is_ready "$task"; then
      remaining+=("$task")
      continue
    fi
    if [[ -z "$selected" ]]; then
      selected="$task"
      continue
    fi
    remaining+=("$task")
  done
  if [[ -n "$selected" ]]; then
    PENDING_TASKS=("${remaining[@]}")
  fi
  echo "$selected"
}

main() {
  local tracked_tasks=("prompt_baseline" "baseline_pure" "w1_direct" "w2_stage1_shared" "w1_w2" "w1_w2_w3")
  local task gpu next_task

  printf '%s\n' "$RUN_ID" > "$STATE_DIR/run_id.txt"
  printf '%s\n' "$GPU_LIST_RAW" > "$STATE_DIR/gpu_list.txt"
  printf '%s\n' "$SEED" > "$STATE_DIR/seed.txt"

  if prompt_baseline_ready; then
    write_status "prompt_baseline" "cached" "existing test metrics found"
    append_event "prompt baseline metrics already exist; marked as cached"
  else
    PENDING_TASKS+=("prompt_baseline")
    write_status "prompt_baseline" "pending" "metrics missing; queued"
    append_event "prompt baseline metrics missing; queued for execution"
  fi

  for task in baseline_pure w1_direct w2_stage1_shared w1_w2 w1_w2_w3; do
    write_status "$task" "pending" "waiting in scheduler"
  done

  append_event "scheduler start state_dir=$STATE_DIR gpu_list=$GPU_LIST_RAW poll_seconds=$POLL_SECONDS"

  while true; do
    poll_active_tasks

    for gpu in "${GPU_LIST[@]}"; do
      if gpu_has_our_active_job "$gpu"; then
        continue
      fi
      if ! gpu_is_schedulable "$gpu"; then
        continue
      fi
      next_task=$(select_next_task)
      if [[ -z "$next_task" ]]; then
        continue
      fi
      launch_task "$next_task" "$gpu"
    done

    if all_terminal "${tracked_tasks[@]}"; then
      append_event "all tracked tasks reached terminal states"
      break
    fi

    sleep "$POLL_SECONDS"
  done

  append_event "scheduler done"
}

main "$@"
