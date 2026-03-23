#!/bin/bash
# 监控Phase 2训练进度

LOG_DIR="/home/zolihkmu/proposal/project/logs/parallel_training"
PROJECT_ROOT="/home/zolihkmu/proposal/project"

echo "=========================================="
echo "Phase 2 训练监控 - $(date)"
echo "=========================================="

# GPU使用情况
echo ""
echo "=== GPU使用情况 ==="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | \
    awk -F', ' '{printf "GPU %s: 使用率 %3s%% | 显存 %5s/%5s MB\n", $1, $2, $3, $4}'

# 已完成的运行数量
echo ""
echo "=== 训练进度统计 ==="
TOTAL_TODAY=$(find ${PROJECT_ROOT}/outputs/runs -maxdepth 1 -type d -name "20260301*d18*" 2>/dev/null | wc -l)
echo "今天已完成运行数: ${TOTAL_TODAY}"

# Phase 2特定数据集统计
echo ""
echo "=== Phase 2 数据集进度 ==="
for dataset in d18_zho_rest d18_zho_lap d18_eng_rest d18_eng_lap d18_jpn_hotel d18_tat_rest; do
    count=$(find ${PROJECT_ROOT}/outputs/runs -maxdepth 1 -type d -name "20260301*${dataset}" 2>/dev/null | wc -l)
    status="⏳"
    if [ $count -ge 3 ]; then
        status="✅"
    elif [ $count -gt 0 ]; then
        status="🔄"
    fi
    printf "  %-20s %d/3 %s\n" "$dataset" "$count" "$status"
done

# 最近的日志输出
echo ""
echo "=== GPU 1 最新日志 ==="
LATEST_LOG_GPU1=$(ls -t ${LOG_DIR}/phase2_gpu1_*.log 2>/dev/null | head -1)
if [ -n "${LATEST_LOG_GPU1}" ]; then
    tail -2 ${LATEST_LOG_GPU1}
fi

echo ""
echo "=== GPU 2 最新日志 ==="
LATEST_LOG_GPU2=$(ls -t ${LOG_DIR}/phase2_gpu2_*.log 2>/dev/null | head -1)
if [ -n "${LATEST_LOG_GPU2}" ]; then
    tail -2 ${LATEST_LOG_GPU2}
fi

echo ""
echo "=========================================="
