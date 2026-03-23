#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <gpu_id> <config1> [config2 ...]" >&2
  exit 1
fi

GPU_ID="$1"
shift

GPU_FREE_MB="${GPU_FREE_MB:-1000}"
PROJECT_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
LOG_DIR="$PROJECT_ROOT/outputs/logs/official_mimic"
mkdir -p "$LOG_DIR"

wait_for_gpu() {
  while true; do
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_ID" | tr -d ' ')"
    if [ "${used:-999999}" -le "$GPU_FREE_MB" ]; then
      break
    fi
    sleep 60
  done
}

cd "$PROJECT_ROOT"
wait_for_gpu

for cfg in "$@"; do
  base="$(basename "$cfg" .yaml)"
  log_file="$LOG_DIR/${base}.log"
  env CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONUNBUFFERED=1 \
    bash scripts/run_one.sh 42 "$cfg" 2>&1 | tee -a "$log_file"
done
