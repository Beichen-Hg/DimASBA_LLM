#!/bin/bash
# Phase 2 主启动脚本：在GPU 1和2上并行启动扩展验证训练

set -e

PROJECT_ROOT="/home/zolihkmu/proposal/project"
cd ${PROJECT_ROOT}

LOG_DIR="${PROJECT_ROOT}/logs/parallel_training"
mkdir -p ${LOG_DIR}

TIMESTAMP=$(date +%Y%m%d_%H%M%S)

echo "=========================================="
echo "Phase 2 并行训练启动 - $(date)"
echo "=========================================="
echo "GPU 1: ZHO restaurant, ZHO laptop, ENG restaurant (9个运行)"
echo "GPU 2: ENG laptop, JPN hotel, TAT restaurant (9个运行)"
echo "总计: 18个运行"
echo "=========================================="

# 后台启动2个GPU的训练任务
nohup bash scripts/parallel_training/phase2_gpu1.sh > ${LOG_DIR}/phase2_gpu1_${TIMESTAMP}.log 2>&1 &
PID_GPU1=$!
echo "GPU 1 启动 (PID: ${PID_GPU1})"

nohup bash scripts/parallel_training/phase2_gpu2.sh > ${LOG_DIR}/phase2_gpu2_${TIMESTAMP}.log 2>&1 &
PID_GPU2=$!
echo "GPU 2 启动 (PID: ${PID_GPU2})"

echo ""
echo "Phase 2 训练任务已启动！"
echo "=========================================="
echo "监控命令："
echo "  tail -f ${LOG_DIR}/phase2_gpu1_${TIMESTAMP}.log"
echo "  tail -f ${LOG_DIR}/phase2_gpu2_${TIMESTAMP}.log"
echo ""
echo "查看进程："
echo "  ps aux | grep 'phase2_gpu'"
echo ""
echo "查看GPU使用："
echo "  watch -n 1 nvidia-smi"
echo "=========================================="

# 保存PID到文件
echo ${PID_GPU1} > ${LOG_DIR}/phase2_gpu1.pid
echo ${PID_GPU2} > ${LOG_DIR}/phase2_gpu2.pid

echo "PID已保存到 ${LOG_DIR}/phase2_gpu*.pid"
