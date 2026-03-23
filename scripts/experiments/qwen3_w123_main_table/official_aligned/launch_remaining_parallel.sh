#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "$SCRIPT_DIR/../../../.." && pwd)
SEED=${SEED:-42}
GPUS_CSV=${GPUS:-0,2}
LOG_DIR=${LOG_DIR:-"$PROJECT_ROOT/outputs/logs/official_aligned_remaining"}

mkdir -p "$LOG_DIR"

DATASETS=(
  eng_laptop
  jpn_finance
  rus_restaurant
  tat_restaurant
  ukr_restaurant
  zho_restaurant
  zho_finance
  deu_politics
  eng_environmental_protection
  pcm_politics
  swa_politics
  zho_environmental_protection
)

IFS=',' read -r -a GPUS <<< "$GPUS_CSV"

timestamp() {
  date '+%F %T'
}

run_dataset() {
  local dataset="$1"
  local gpu="$2"
  local config="$SCRIPT_DIR/official_aligned_qwen3_${dataset}_baseline.yaml"
  local suffix="official_aligned_qwen3_${dataset}_baseline_seed${SEED}"

  echo "[$(timestamp)] [gpu${gpu}] train start: ${dataset}"
  (
    cd "$PROJECT_ROOT"
    export CUDA_VISIBLE_DEVICES="$gpu"
    export TOKENIZERS_PARALLELISM=false
    export PYTHONUNBUFFERED=1
    bash scripts/run_one.sh "$SEED" "$config"
  )

  local run_dir
  run_dir=$(cd "$PROJECT_ROOT" && ls -td outputs/runs/*"${suffix}" | head -1)
  if [[ -z "$run_dir" ]]; then
    echo "[$(timestamp)] [gpu${gpu}] missing run dir for ${dataset}" >&2
    return 1
  fi

  echo "[$(timestamp)] [gpu${gpu}] eval start: ${dataset} -> ${run_dir}"
  (
    cd "$PROJECT_ROOT"
    export CUDA_VISIBLE_DEVICES="$gpu"
    export TOKENIZERS_PARALLELISM=false
    export PYTHONUNBUFFERED=1
    python scripts/eval_small_llm_unified_checkpoint.py \
      --checkpoint_run "$run_dir" \
      --targets "$dataset" \
      --run_test \
      --output_dir "outputs/evals/official_aligned_baseline/${dataset}"
  )
  echo "[$(timestamp)] [gpu${gpu}] done: ${dataset}"
}

declare -a BUCKETS
for ((i=0; i<${#GPUS[@]}; i++)); do
  BUCKETS[$i]=''
done

for ((i=0; i<${#DATASETS[@]}; i++)); do
  bucket_idx=$((i % ${#GPUS[@]}))
  BUCKETS[$bucket_idx]+="${DATASETS[$i]}"$'\n'
done

for ((i=0; i<${#GPUS[@]}; i++)); do
  gpu="${GPUS[$i]}"
  bucket="${BUCKETS[$i]}"
  log_file="$LOG_DIR/gpu${gpu}.log"
  (
    while IFS= read -r dataset; do
      [[ -n "$dataset" ]] || continue
      run_dataset "$dataset" "$gpu"
    done <<< "$bucket"
  ) >"$log_file" 2>&1 &
  echo "[$(timestamp)] launched worker on gpu${gpu}, log=${log_file}"
done

wait
echo "[$(timestamp)] all remaining official-aligned runs finished"
