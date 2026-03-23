#!/bin/bash
# 主启动脚本：在3个GPU上并行启动所有训练任务

set -e

PROJECT_ROOT="/home/zolihkmu/proposal/project"
cd ${PROJECT_ROOT}

LOG_DIR="${PROJECT_ROOT}/logs/parallel_training"
mkdir -p ${LOG_DIR}

TIMESTAMP=$(date +%Y%m%d_%H%M%S)

echo "=========================================="
echo "并行训练启动 - $(date)"
echo "=========================================="
echo "GPU 0: 中文数据集 (env, rest, lap)"
echo "GPU 1: 日语+俄语数据集"
echo "GPU 2: 乌克兰语+中文finance数据集"
echo "=========================================="

# 后台启动3个GPU的训练任务
nohup bash scripts/parallel_training/gpu0_zho.sh > ${LOG_DIR}/gpu0_${TIMESTAMP}.log 2>&1 &
PID_GPU0=$!
echo "GPU 0 启动 (PID: ${PID_GPU0})"

nohup bash scripts/parallel_training/gpu1_jpn_rus.sh > ${LOG_DIR}/gpu1_${TIMESTAMP}.log 2>&1 &
PID_GPU1=$!
echo "GPU 1 启动 (PID: ${PID_GPU1})"

nohup bash scripts/parallel_training/gpu2_ukr.sh > ${LOG_DIR}/gpu2_${TIMESTAMP}.log 2>&1 &
PID_GPU2=$!
echo "GPU 2 启动 (PID: ${PID_GPU2})"

echo ""
echo "所有训练任务已启动！"
echo "=========================================="
echo "监控命令："
echo "  tail -f ${LOG_DIR}/gpu0_${TIMESTAMP}.log"
echo "  tail -f ${LOG_DIR}/gpu1_${TIMESTAMP}.log"
echo "  tail -f ${LOG_DIR}/gpu2_${TIMESTAMP}.log"
echo ""
echo "查看进程："
echo "  ps aux | grep 'gpu[0-2]_'"
echo ""
echo "查看GPU使用："
echo "  watch -n 1 nvidia-smi"
echo "=========================================="

# 保存PID到文件，方便后续管理
echo ${PID_GPU0} > ${LOG_DIR}/gpu0.pid
echo ${PID_GPU1} > ${LOG_DIR}/gpu1.pid
echo ${PID_GPU2} > ${LOG_DIR}/gpu2.pid

echo "PID已保存到 ${LOG_DIR}/gpu*.pid"
