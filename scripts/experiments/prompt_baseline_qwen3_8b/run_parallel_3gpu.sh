#!/bin/bash
# 在 GPU 0, 2, 3 上并行运行 dev set 和 test set（每个 GPU 一个数据集）

set -e

PROJECT_ROOT="/home/zolihkmu/proposal/project"
SCRIPT="${PROJECT_ROOT}/scripts/experiments/prompt_baseline_qwen3_8b/run_single_dataset.sh"
LOG_DIR="${PROJECT_ROOT}/outputs/prompt_baseline_logs"

mkdir -p "${LOG_DIR}"

echo "========================================="
echo "3-GPU Parallel Prompt Baseline Execution"
echo "========================================="
echo ""
echo "GPU Assignment (one dataset per GPU):"
echo "  GPU 0: jpn_hotel (dev → test)"
echo "  GPU 2: zho_laptop (dev → test)"
echo "  GPU 3: eng_restaurant (dev → test)"
echo ""
echo "Estimated time (all finish together):"
echo "  GPU 0: ~1.2 hours (284 + 1092 samples)"
echo "  GPU 2: ~2.5 hours (558 + 1673 samples)"
echo "  GPU 3: ~2.0 hours (340 + 1504 samples)"
echo ""
echo "Expected completion: ~2.5 hours (when GPU 2 finishes)"
echo "========================================="
echo ""

# GPU 0: jpn_hotel (dev then test, sequential)
echo "Starting jpn_hotel on GPU 0..."
(
    bash "${SCRIPT}" jpn_hotel dev 0 > "${LOG_DIR}/jpn_hotel_dev_gpu0.log" 2>&1
    bash "${SCRIPT}" jpn_hotel test 0 > "${LOG_DIR}/jpn_hotel_test_gpu0.log" 2>&1
) &
PID_GPU0=$!
echo "  GPU 0 (jpn_hotel): PID ${PID_GPU0}"

# GPU 2: zho_laptop (dev then test, sequential)
echo "Starting zho_laptop on GPU 2..."
(
    bash "${SCRIPT}" zho_laptop dev 2 > "${LOG_DIR}/zho_laptop_dev_gpu2.log" 2>&1
    bash "${SCRIPT}" zho_laptop test 2 > "${LOG_DIR}/zho_laptop_test_gpu2.log" 2>&1
) &
PID_GPU2=$!
echo "  GPU 2 (zho_laptop): PID ${PID_GPU2}"

# GPU 3: eng_restaurant (dev then test, sequential)
echo "Starting eng_restaurant on GPU 3..."
(
    bash "${SCRIPT}" eng_restaurant dev 3 > "${LOG_DIR}/eng_restaurant_dev_gpu3.log" 2>&1
    bash "${SCRIPT}" eng_restaurant test 3 > "${LOG_DIR}/eng_restaurant_test_gpu3.log" 2>&1
) &
PID_GPU3=$!
echo "  GPU 3 (eng_restaurant): PID ${PID_GPU3}"

echo ""
echo "========================================="
echo "All tasks started!"
echo "========================================="
echo ""
echo "Monitor progress:"
echo "  GPU 0: tail -f ${LOG_DIR}/jpn_hotel_dev_gpu0.log"
echo "  GPU 2: tail -f ${LOG_DIR}/zho_laptop_dev_gpu2.log"
echo "  GPU 3: tail -f ${LOG_DIR}/eng_restaurant_dev_gpu3.log"
echo ""
echo "Check GPU usage:"
echo "  watch -n 5 nvidia-smi"
echo ""
echo "Monitor all logs:"
echo "  tail -f ${LOG_DIR}/*.log"
echo ""

# 保存 PID 到文件
cat > "${LOG_DIR}/pids.txt" <<EOF
gpu0_jpn_hotel: ${PID_GPU0}
gpu2_zho_laptop: ${PID_GPU2}
gpu3_eng_restaurant: ${PID_GPU3}
EOF

echo "PIDs saved to: ${LOG_DIR}/pids.txt"
echo ""
echo "Speed comparison:"
echo "  Previous (2 GPUs): ~4.5 hours"
echo "  Current (3 GPUs): ~2.5 hours"
echo "  Speedup: 1.8x faster!"
echo ""
