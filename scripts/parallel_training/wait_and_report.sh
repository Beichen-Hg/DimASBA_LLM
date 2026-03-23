#!/bin/bash
# 等待所有训练完成并生成报告

LOG_DIR="/home/zolihkmu/proposal/project/logs/parallel_training"
PROJECT_ROOT="/home/zolihkmu/proposal/project"

echo "等待所有训练任务完成..."
echo "按 Ctrl+C 可以中断监控（不会停止训练）"
echo ""

while true; do
    all_done=true
    
    for i in 0 1 2; do
        if [ -f ${LOG_DIR}/gpu${i}.pid ]; then
            pid=$(cat ${LOG_DIR}/gpu${i}.pid)
            if ps -p $pid > /dev/null 2>&1; then
                all_done=false
                break
            fi
        fi
    done
    
    if [ "$all_done" = true ]; then
        echo "所有训练任务已完成！"
        break
    fi
    
    # 每分钟显示一次进度
    clear
    echo "=========================================="
    echo "并行训练监控 - $(date)"
    echo "=========================================="
    
    # 进程状态
    echo ""
    echo "=== 训练进程状态 ==="
    for i in 0 1 2; do
        if [ -f ${LOG_DIR}/gpu${i}.pid ]; then
            pid=$(cat ${LOG_DIR}/gpu${i}.pid)
            if ps -p $pid > /dev/null 2>&1; then
                echo "GPU ${i} (PID ${pid}): 运行中 ✓"
            else
                echo "GPU ${i} (PID ${pid}): 已完成"
            fi
        fi
    done
    
    # GPU使用
    echo ""
    echo "=== GPU使用情况 ==="
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | \
        awk -F', ' '{printf "GPU %s: 使用率 %3s%% | 显存 %5s/%5s MB\n", $1, $2, $3, $4}'
    
    # 已完成运行数
    echo ""
    echo "=== 训练进度 ==="
    completed=$(find ${PROJECT_ROOT}/outputs/runs -maxdepth 1 -type d -name "2026*d18*" 2>/dev/null | wc -l)
    echo "已完成运行: ${completed} / 21"
    
    # 最新日志片段
    echo ""
    echo "=== 最新训练日志 ==="
    for i in 0 1 2; do
        latest_log=$(ls -t ${LOG_DIR}/gpu${i}_*.log 2>/dev/null | head -1)
        if [ -n "$latest_log" ]; then
            echo "GPU ${i}:"
            tail -1 "$latest_log" | head -c 100
            echo ""
        fi
    done
    
    echo ""
    echo "下次更新: $(date -d '+60 seconds' '+%H:%M:%S')"
    echo "=========================================="
    
    sleep 60
done

# 所有训练完成后，生成汇总报告
echo ""
echo "=========================================="
echo "生成汇总报告..."
echo "=========================================="

cd ${PROJECT_ROOT}
python -m src.report.report

echo ""
echo "报告已生成:"
echo "  - reports/overall.csv"
echo "  - reports/summary.md"
echo ""
echo "查看结果:"
echo "  cat reports/summary.md"
