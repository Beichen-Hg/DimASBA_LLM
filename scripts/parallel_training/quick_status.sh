#!/bin/bash
# 快速查看训练状态

PROJECT_ROOT="/home/zolihkmu/proposal/project"
LOG_DIR="${PROJECT_ROOT}/logs/parallel_training"

echo "=========================================="
echo "快速状态检查 - $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="

# 进程状态
echo ""
echo "进程状态:"
running=0
for i in 0 1 2; do
    if [ -f ${LOG_DIR}/gpu${i}.pid ]; then
        pid=$(cat ${LOG_DIR}/gpu${i}.pid)
        if ps -p $pid > /dev/null 2>&1; then
            echo "  GPU ${i}: ✓ 运行中"
            running=$((running + 1))
        else
            echo "  GPU ${i}: ✗ 已停止"
        fi
    fi
done

# 完成进度
completed=$(find ${PROJECT_ROOT}/outputs/runs -maxdepth 1 -type d -name "2026*d18*" 2>/dev/null | wc -l)
echo ""
echo "训练进度: ${completed} / 21 (${running} GPU运行中)"

# GPU使用
echo ""
echo "GPU使用:"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits | \
    awk -F', ' '{printf "  GPU %s: %3s%% 使用率, %5s MB 显存\n", $1, $2, $3}'

echo "=========================================="
