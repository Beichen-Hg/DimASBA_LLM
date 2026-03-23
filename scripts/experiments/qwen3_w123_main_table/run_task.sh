#!/usr/bin/env bash
set -euo pipefail

TASK_NAME=${1:?usage: run_task.sh <task_name> <gpu_id> <state_dir>}
GPU_ID=${2:?usage: run_task.sh <task_name> <gpu_id> <state_dir>}
STATE_DIR=${3:?usage: run_task.sh <task_name> <gpu_id> <state_dir>}

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "$SCRIPT_DIR/../../.." && pwd)
SEED=${SEED:-42}
TARGETS=${TARGETS:-jpn_hotel,eng_restaurant,zho_laptop}

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

mkdir -p "$STATE_DIR/materialized" "$STATE_DIR/shared"

timestamp() {
  date '+%F %T'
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

run_prompt_baseline() {
  local configs=(
    "configs/methods/small_llm_qwen3_8b_base_jpn_hotel.yaml"
    "configs/methods/small_llm_qwen3_8b_base_eng_restaurant.yaml"
    "configs/methods/small_llm_qwen3_8b_base_zho_laptop.yaml"
  )
  local names=("jpn_hotel" "eng_restaurant" "zho_laptop")
  local idx
  for idx in "${!configs[@]}"; do
    local cfg="${configs[$idx]}"
    local name="${names[$idx]}"
    local pred="$PROJECT_ROOT/outputs/prompt_baselines_qwen3_8b/$name/qwen3_8b_base_test.jsonl"
    local metric="$PROJECT_ROOT/outputs/prompt_baselines_qwen3_8b/$name/qwen3_8b_base_test_metrics.json"
    if [[ -f "$metric" ]]; then
      echo "[$(timestamp)] prompt baseline exists, skip: $metric"
      continue
    fi
    mkdir -p "$(dirname "$pred")"
    (
      cd "$PROJECT_ROOT"
      python "$PROJECT_ROOT/scripts/run_local_llm_prompt_baseline.py" \
        --config "$cfg" \
        --split test \
        --output "$pred" \
        --model_name "outputs/cache/hf_models/Qwen__Qwen3-8B-Base" \
        --prompt_version v2 \
        --temperature 0.3 \
        --max_new_tokens 512 \
        --failure_policy neutral

      python "$PROJECT_ROOT/scripts/eval_prompt_baseline_va.py" \
        --config "$cfg" \
        --predictions "$pred" \
        --split test
    )
  done
}

run_stage1_shared() {
  local config_path="$PROJECT_ROOT/scripts/experiments/qwen3_w123_main_table/search8_qwen3_w2_stage1.yaml"
  local suffix="search8_qwen3_w2_stage1_seed${SEED}"
  run_train "$config_path"
  local run_dir
  run_dir=$(latest_run_dir_by_suffix "$suffix")
  if [[ -z "$run_dir" ]]; then
    echo "[$(timestamp)] could not resolve stage1 run dir for suffix=$suffix" >&2
    exit 1
  fi
  echo "$run_dir" > "$STATE_DIR/shared/w2_stage1_run.txt"
  echo "[$(timestamp)] shared stage1 run: $run_dir"
}

run_stage2_task() {
  local task_name="$1"
  local template_name="$2"
  local suffix="$3"
  local eval_dir="$4"
  local stage1_run_file="$STATE_DIR/shared/w2_stage1_run.txt"
  require_file "$stage1_run_file"
  local stage1_run
  stage1_run=$(cat "$stage1_run_file")
  local materialized="$STATE_DIR/materialized/${task_name}.run.yaml"
  cp "$PROJECT_ROOT/scripts/experiments/qwen3_w123_main_table/$template_name" "$materialized"
  sed -i "s|__STAGE1_RUN__|$stage1_run|g" "$materialized"
  run_train "$materialized"
  local run_dir
  run_dir=$(latest_run_dir_by_suffix "$suffix")
  if [[ -z "$run_dir" ]]; then
    echo "[$(timestamp)] could not resolve run dir for suffix=$suffix" >&2
    exit 1
  fi
  run_eval "$run_dir" "$PROJECT_ROOT/$eval_dir"
}

run_sequential_stage_task() {
  local stage1_config_name="$1"
  local stage1_suffix="$2"
  local stage2_template_name="$3"
  local stage2_suffix="$4"
  local eval_dir="$5"
  local stage1_config="$PROJECT_ROOT/scripts/experiments/qwen3_w123_main_table/$stage1_config_name"
  local stage2_template="$PROJECT_ROOT/scripts/experiments/qwen3_w123_main_table/$stage2_template_name"

  run_train "$stage1_config"
  local stage1_run
  stage1_run=$(latest_run_dir_by_suffix "$stage1_suffix")
  if [[ -z "$stage1_run" ]]; then
    echo "[$(timestamp)] could not resolve stage1 run dir for suffix=$stage1_suffix" >&2
    exit 1
  fi

  local materialized="$STATE_DIR/materialized/${stage2_template_name%.yaml}.family_split.run.yaml"
  cp "$stage2_template" "$materialized"
  sed -i "s|__STAGE1_RUN__|$stage1_run|g" "$materialized"

  run_train "$materialized"
  local stage2_run
  stage2_run=$(latest_run_dir_by_suffix "$stage2_suffix")
  if [[ -z "$stage2_run" ]]; then
    echo "[$(timestamp)] could not resolve stage2 run dir for suffix=$stage2_suffix" >&2
    exit 1
  fi

  run_eval "$stage2_run" "$PROJECT_ROOT/$eval_dir"
}

run_single_stage_task() {
  local config_name="$1"
  local suffix="$2"
  local eval_dir="$3"
  local config_path="$PROJECT_ROOT/scripts/experiments/qwen3_w123_main_table/$config_name"
  run_train "$config_path"
  local run_dir
  run_dir=$(latest_run_dir_by_suffix "$suffix")
  if [[ -z "$run_dir" ]]; then
    echo "[$(timestamp)] could not resolve run dir for suffix=$suffix" >&2
    exit 1
  fi
  run_eval "$run_dir" "$PROJECT_ROOT/$eval_dir"
}

echo "[$(timestamp)] task=$TASK_NAME gpu=$GPU_ID state_dir=$STATE_DIR"
case "$TASK_NAME" in
  prompt_baseline)
    run_prompt_baseline
    ;;
  baseline_pure)
    run_single_stage_task \
      "search8_qwen3_baseline_pure.yaml" \
      "search8_qwen3_baseline_pure_seed${SEED}" \
      "outputs/evals/qwen3_w123_main_table/baseline_pure"
    ;;
  w1_direct)
    run_single_stage_task \
      "search8_qwen3_w1_direct.yaml" \
      "search8_qwen3_w1_direct_seed${SEED}" \
      "outputs/evals/qwen3_w123_main_table/w1_direct"
    ;;
  w2_stage1_shared)
    run_stage1_shared
    ;;
  w1_w2)
    run_stage2_task \
      "w1_w2" \
      "search8_qwen3_w2_stage2.yaml" \
      "search8_qwen3_w2_stage2_seed${SEED}" \
      "outputs/evals/qwen3_w123_main_table/w1_w2"
    ;;
  w1_w2_w3)
    run_stage2_task \
      "w1_w2_w3" \
      "search8_qwen3_w3_stage2.yaml" \
      "search8_qwen3_w3_stage2_seed${SEED}" \
      "outputs/evals/qwen3_w123_main_table/w1_w2_w3"
    ;;
  w1_w2_w3_ordinal)
    run_stage2_task \
      "w1_w2_w3_ordinal" \
      "search8_qwen3_w3_stage2_ordinal.yaml" \
      "search8_qwen3_w3_stage2_ordinal_seed${SEED}" \
      "outputs/evals/qwen3_w123_main_table/w1_w2_w3_ordinal"
    ;;
  family_split_alpha_to_cjk)
    run_sequential_stage_task \
      "search8_qwen3_family_split_stage1_alpha.yaml" \
      "search8_qwen3_family_split_stage1_alpha_seed${SEED}" \
      "search8_qwen3_family_split_stage2_cjk.yaml" \
      "search8_qwen3_family_split_stage2_cjk_seed${SEED}" \
      "outputs/evals/qwen3_w123_main_table/family_split_alpha_to_cjk"
    ;;
  *)
    echo "[$(timestamp)] unknown task: $TASK_NAME" >&2
    exit 1
    ;;
esac

echo "[$(timestamp)] task complete: $TASK_NAME"
