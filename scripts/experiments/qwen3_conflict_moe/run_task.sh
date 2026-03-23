#!/usr/bin/env bash
set -euo pipefail

TASK_NAME=${1:?usage: run_task.sh <task_name|generate> <gpu_id> <state_dir>}
GPU_ID=${2:?usage: run_task.sh <task_name|generate> <gpu_id> <state_dir>}
STATE_DIR=${3:?usage: run_task.sh <task_name|generate> <gpu_id> <state_dir>}

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "$SCRIPT_DIR/../../.." && pwd)
GENERATED_DIR="$SCRIPT_DIR/generated"
GENERATOR="$SCRIPT_DIR/generate_stage2_conflict_configs.py"
SEED=${SEED:-42}
TARGETS=${TARGETS:-jpn_hotel,eng_restaurant,zho_laptop}

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

mkdir -p "$STATE_DIR/materialized" "$GENERATED_DIR"

timestamp() {
  date '+%F %T'
}

generate_configs() {
  (
    cd "$PROJECT_ROOT"
    python "$GENERATOR" --output_dir "$GENERATED_DIR"
  )
}

latest_run_dir_by_suffix() {
  local suffix="$1"
  find "$PROJECT_ROOT/outputs/runs" -maxdepth 1 -mindepth 1 -type d -name "*${suffix}" -printf '%T@ %p\n' 2>/dev/null \
    | sort -nr \
    | awk 'NR==1 {print $2}'
}

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "[$(timestamp)] missing required file: $path" >&2
    exit 1
  fi
}

run_train() {
  local config_path="$1"
  echo "[$(timestamp)] train start: $config_path"
  (
    cd "$PROJECT_ROOT"
    bash "$PROJECT_ROOT/scripts/run_one.sh" "$SEED" "$config_path"
  )
  echo "[$(timestamp)] train done: $config_path"
}

run_eval() {
  local checkpoint_run="$1"
  local output_dir="$2"
  echo "[$(timestamp)] eval start: $checkpoint_run -> $output_dir"
  (
    cd "$PROJECT_ROOT"
    python "$PROJECT_ROOT/scripts/eval_small_llm_unified_checkpoint.py" \
      --checkpoint_run "$checkpoint_run" \
      --targets "$TARGETS" \
      --run_test \
      --output_dir "$output_dir"
  )
  echo "[$(timestamp)] eval done: $output_dir"
}

ensure_stage1_run() {
  local state_file="$STATE_DIR/shared_stage1_run.txt"
  if [[ -f "$state_file" ]]; then
    cat "$state_file"
    return
  fi
  local fallback
  fallback=$(latest_run_dir_by_suffix "qwen3_conflict_stage1_12ds_seed${SEED}")
  if [[ -n "$fallback" ]]; then
    echo "$fallback" > "$state_file"
    cat "$state_file"
    return
  fi
  echo "[$(timestamp)] no stage1 run recorded; run qwen3_conflict_stage1_12ds first" >&2
  exit 1
}

run_stage1() {
  local config_path="$GENERATED_DIR/qwen3_conflict_stage1_12ds.yaml"
  require_file "$config_path"
  run_train "$config_path"
  local run_dir
  run_dir=$(latest_run_dir_by_suffix "qwen3_conflict_stage1_12ds_seed${SEED}")
  if [[ -z "$run_dir" ]]; then
    echo "[$(timestamp)] could not resolve stage1 run dir" >&2
    exit 1
  fi
  echo "$run_dir" > "$STATE_DIR/shared_stage1_run.txt"
  echo "[$(timestamp)] recorded stage1 run: $run_dir"
}

run_stage2_task() {
  local template_path="$GENERATED_DIR/${TASK_NAME}.yaml"
  require_file "$template_path"
  local stage1_run
  stage1_run=$(ensure_stage1_run)
  local materialized="$STATE_DIR/materialized/${TASK_NAME}.run.yaml"
  cp "$template_path" "$materialized"
  sed -i "s|__STAGE1_RUN__|$stage1_run|g" "$materialized"
  run_train "$materialized"
  local run_dir
  run_dir=$(latest_run_dir_by_suffix "${TASK_NAME}_seed${SEED}")
  if [[ -z "$run_dir" ]]; then
    echo "[$(timestamp)] could not resolve stage2 run dir for $TASK_NAME" >&2
    exit 1
  fi
  run_eval "$run_dir" "$PROJECT_ROOT/outputs/evals/qwen3_conflict_moe/${TASK_NAME}"
}

echo "[$(timestamp)] task=$TASK_NAME gpu=$GPU_ID state_dir=$STATE_DIR"
generate_configs

case "$TASK_NAME" in
  generate)
    ;;
  qwen3_conflict_stage1_12ds)
    run_stage1
    ;;
  *)
    run_stage2_task
    ;;
esac

echo "[$(timestamp)] task complete: $TASK_NAME"
