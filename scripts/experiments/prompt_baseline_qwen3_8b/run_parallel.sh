#!/bin/bash
# 在 GPU 0 和 GPU 3 上并行运行 dev set 和 test set

set -e

PROJECT_ROOT="/home/zolihkmu/proposal/project"
SCRIPT="${PROJECT_ROOT}/scripts/experiments/prompt_baseline_qwen3_8b/run_single_dataset.sh"
LOG_DIR="${PROJECT_ROOT}/outputs/prompt_baseline_logs"

mkdir -p "${LOG_DIR}"

echo "========================================="
echo "Parallel Prompt Baseline Execution"
echo "========================================="
echo ""
echo "GPU Assignment (sequential on each GPU):"
echo "  GPU 0: jpn_hotel dev → jpn_hotel test"
echo "  GPU 3: zho_laptop dev → zho_laptop test → eng_restaurant dev → eng_restaurant test"
echo ""
echo "Estimated time:"
echo "  GPU 0: ~3 hours (284 + 1092 samples)"
echo "  GPU 3: ~5 hours (558 + 1673 + 340 + 1504 samples)"
echo ""
echo "========================================="
echo ""

# GPU 0: jpn_hotel (dev then test, sequential)
echo "Starting jpn_hotel on GPU 0..."
(
    bash "${SCRIPT}" jpn_hotel dev 0 > "${LOG_DIR}/jpn_hotel_dev_gpu0.log" 2>&1
    bash "${SCRIPT}" jpn_hotel test 0 > "${LOG_DIR}/jpn_hotel_test_gpu0.log" 2>&1
) &
PID_GPU0=$!
echo "  GPU 0 pipeline: PID ${PID_GPU0}"

# GPU 3: zho_laptop then eng_restaurant (sequential)
echo "Starting zho_laptop and eng_restaurant on GPU 3..."
(
    bash "${SCRIPT}" zho_laptop dev 3 > "${LOG_DIR}/zho_laptop_dev_gpu3.log" 2>&1
    bash "${SCRIPT}" zho_laptop test 3 > "${LOG_DIR}/zho_laptop_test_gpu3.log" 2>&1
    bash "${SCRIPT}" eng_restaurant dev 3 > "${LOG_DIR}/eng_restaurant_dev_gpu3.log" 2>&1
    bash "${SCRIPT}" eng_restaurant test 3 > "${LOG_DIR}/eng_restaurant_test_gpu3.log" 2>&1
) &
PID_GPU3=$!
echo "  GPU 3 pipeline: PID ${PID_GPU3}"

echo ""
echo "========================================="
echo "All tasks started!"
echo "========================================="
echo ""
echo "Monitor progress:"
echo "  GPU 0: tail -f ${LOG_DIR}/jpn_hotel_dev_gpu0.log"
echo "  GPU 3: tail -f ${LOG_DIR}/zho_laptop_dev_gpu3.log"
echo ""
echo "Check GPU usage:"
echo "  watch -n 5 nvidia-smi"
echo ""
echo "Monitor all logs:"
echo "  tail -f ${LOG_DIR}/*.log"
echo ""

# 保存 PID 到文件
cat > "${LOG_DIR}/pids.txt" <<EOF
gpu0_pipeline: ${PID_GPU0}
gpu3_pipeline: ${PID_GPU3}
EOF

echo "PIDs saved to: ${LOG_DIR}/pids.txt"
echo ""
