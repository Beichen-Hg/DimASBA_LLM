#!/bin/bash
# Run test set evaluation for baseline_pure checkpoints in parallel

set -e

PROJECT_ROOT="/home/zolihkmu/proposal/project"
cd "$PROJECT_ROOT"

# Define run directories and GPU assignments
declare -A RUNS=(
    ["jpn_hotel"]="outputs/runs/20260317_113320_jpn_hotel_baseline_pure_seed42"
    ["eng_restaurant"]="outputs/runs/20260317_113316_eng_restaurant_baseline_pure_seed42"
    ["zho_laptop"]="outputs/runs/20260317_120404_zho_laptop_baseline_pure_seed42"
)

# Get available GPUs
GPUS=(0 1 2 3 4 5 6 7)
NUM_GPUS=${#GPUS[@]}

echo "=========================================="
echo "Running Baseline Pure Test Set Evaluation"
echo "=========================================="
echo ""
echo "Datasets: ${!RUNS[@]}"
echo "Available GPUs: ${GPUS[@]}"
echo ""

# Launch jobs in parallel
PIDS=()
GPU_IDX=0

for dataset in "${!RUNS[@]}"; do
    run_dir="${RUNS[$dataset]}"
    gpu_id=${GPUS[$GPU_IDX]}

    echo "[$dataset] Starting on GPU $gpu_id: $run_dir"

    # Run in background
    CUDA_VISIBLE_DEVICES=$gpu_id python3 scripts/run_baseline_pure_test.py \
        --run_dir "$run_dir" \
        --device 0 \
        > "outputs/test_eval_${dataset}.log" 2>&1 &

    PIDS+=($!)

    # Cycle through GPUs
    GPU_IDX=$(( (GPU_IDX + 1) % NUM_GPUS ))

    # Small delay to avoid race conditions
    sleep 2
done

echo ""
echo "All jobs launched. Waiting for completion..."
echo ""

# Wait for all jobs and check status
FAILED=0
for i in "${!PIDS[@]}"; do
    pid=${PIDS[$i]}
    dataset=$(echo "${!RUNS[@]}" | cut -d' ' -f$((i+1)))

    if wait $pid; then
        echo "✅ [$dataset] Completed successfully (PID: $pid)"
    else
        echo "❌ [$dataset] Failed (PID: $pid)"
        FAILED=$((FAILED + 1))
    fi
done

echo ""
echo "=========================================="
echo "Summary"
echo "=========================================="
echo "Total jobs: ${#RUNS[@]}"
echo "Successful: $((${#RUNS[@]} - FAILED))"
echo "Failed: $FAILED"
echo ""

if [ $FAILED -eq 0 ]; then
    echo "✅ All test evaluations completed successfully!"
    echo ""
    echo "Results:"
    for dataset in "${!RUNS[@]}"; do
        run_dir="${RUNS[$dataset]}"
        metrics_file="$run_dir/metrics.json"

        if [ -f "$metrics_file" ]; then
            echo ""
            echo "[$dataset]"
            python3 -c "
import json
with open('$metrics_file') as f:
    m = json.load(f)
print(f\"  Dev:  RMSE_VA={m.get('rmse_va', 0):.4f}, PCC_V={m.get('pcc_v', 0):.4f}, PCC_A={m.get('pcc_a', 0):.4f}\")
if 'test_rmse_va' in m:
    print(f\"  Test: RMSE_VA={m['test_rmse_va']:.4f}, PCC_V={m['test_pcc_v']:.4f}, PCC_A={m['test_pcc_a']:.4f}\")
"
        fi
    done
else
    echo "⚠️ Some evaluations failed. Check logs in outputs/test_eval_*.log"
    exit 1
fi
