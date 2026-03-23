#!/bin/bash
# 监控并行训练进度

PROJECT_ROOT="/home/zolihkmu/proposal/project"
LOG_DIR="${PROJECT_ROOT}/logs/parallel_training"

echo "=========================================="
echo "并行训练监控 - $(date)"
echo "=========================================="

# 检查进程状态
echo ""
echo "=== 训练进程状态 ==="
if [ -f ${LOG_DIR}/gpu0.pid ]; then
    PID0=$(cat ${LOG_DIR}/gpu0.pid)
    if ps -p ${PID0} > /dev/null 2>&1; then
        echo "GPU 0 (PID ${PID0}): 运行中 ✓"
    else
        echo "GPU 0 (PID ${PID0}): 已完成或异常退出"
    fi
fi

if [ -f ${LOG_DIR}/gpu1.pid ]; then
    PID1=$(cat ${LOG_DIR}/gpu1.pid)
    if ps -p ${PID1} > /dev/null 2>&1; then
        echo "GPU 1 (PID ${PID1}): 运行中 ✓"
    else
        echo "GPU 1 (PID ${PID1}): 已完成或异常退出"
    fi
fi

if [ -f ${LOG_DIR}/gpu2.pid ]; then
    PID2=$(cat ${LOG_DIR}/gpu2.pid)
    if ps -p ${PID2} > /dev/null 2>&1; then
        echo "GPU 2 (PID ${PID2}): 运行中 ✓"
    else
        echo "GPU 2 (PID ${PID2}): 已完成或异常退出"
    fi
fi

# GPU使用情况
echo ""
echo "=== GPU使用情况 ==="
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | \
    awk -F', ' '{printf "GPU %s: %s | 使用率: %s%% | 显存: %s/%s MB\n", $1, $2, $3, $4, $5}'

# 已完成的运行数量
echo ""
echo "=== 训练进度统计 ==="
TOTAL_RUNS=$(find outputs/runs -maxdepth 1 -type d -name "d18*" 2>/dev/null | wc -l)
echo "已完成运行数: ${TOTAL_RUNS}"

# 最近的日志输出
echo ""
echo "=== 最近日志 (GPU 0) ==="
LATEST_LOG_GPU0=$(ls -t ${LOG_DIR}/gpu0_*.log 2>/dev/null | head -1)
if [ -n "${LATEST_LOG_GPU0}" ]; then
    tail -5 ${LATEST_LOG_GPU0}
fi

echo ""
echo "=== 最近日志 (GPU 1) ==="
LATEST_LOG_GPU1=$(ls -t ${LOG_DIR}/gpu1_*.log 2>/dev/null | head -1)
if [ -n "${LATEST_LOG_GPU1}" ]; then
    tail -5 ${LATEST_LOG_GPU1}
fi

echo ""
echo "=== 最近日志 (GPU 2) ==="
LATEST_LOG_GPU2=$(ls -t ${LOG_DIR}/gpu2_*.log 2>/dev/null | head -1)
if [ -n "${LATEST_LOG_GPU2}" ]; then
    tail -5 ${LATEST_LOG_GPU2}
fi

echo ""
echo "=========================================="
