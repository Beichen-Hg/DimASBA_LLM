#!/bin/bash
# Phase 3 主启动脚本：在GPU 3上启动Track B训练

set -e

PROJECT_ROOT="/home/zolihkmu/proposal/project"
cd ${PROJECT_ROOT}

LOG_DIR="${PROJECT_ROOT}/logs/parallel_training"
mkdir -p ${LOG_DIR}

TIMESTAMP=$(date +%Y%m%d_%H%M%S)

echo "=========================================="
echo "Phase 3 训练启动 - $(date)"
echo "=========================================="
echo "GPU 3: ENG env, DEU/PCM/SWA politics (12个运行)"
echo "=========================================="

# 后台启动GPU 3的训练任务
nohup bash scripts/parallel_training/phase3_gpu3.sh > ${LOG_DIR}/phase3_gpu3_${TIMESTAMP}.log 2>&1 &
PID_GPU3=$!
echo "GPU 3 启动 (PID: ${PID_GPU3})"

echo ""
echo "Phase 3 训练任务已启动！"
echo "=========================================="
echo "监控命令："
echo "  tail -f ${LOG_DIR}/phase3_gpu3_${TIMESTAMP}.log"
echo ""
echo "查看GPU使用："
echo "  watch -n 1 nvidia-smi"
echo "=========================================="

# 保存PID到文件
echo ${PID_GPU3} > ${LOG_DIR}/phase3_gpu3.pid

echo "PID已保存到 ${LOG_DIR}/phase3_gpu3.pid"
