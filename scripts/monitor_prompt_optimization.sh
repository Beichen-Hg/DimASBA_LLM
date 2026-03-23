#!/bin/bash
# 监控 Prompt 优化训练进度

LOG_FILE="logs/prompt_optimization/jpn_hotel_prompt_baseline_style.log"

echo "========================================="
echo "Prompt 优化训练监控"
echo "========================================="
echo ""
echo "日志文件: $LOG_FILE"
echo ""

# 检查训练是否完成
check_completion() {
    if grep -q "Metrics:" "$LOG_FILE" 2>/dev/null; then
        return 0
    else
        return 1
    fi
}

# 显示当前进度
show_progress() {
    echo "最新进度:"
    echo "----------------------------------------"
    tail -20 "$LOG_FILE" 2>/dev/null | grep -E "epoch|train_loss|dev_rmse|Metrics" || echo "等待训练开始..."
    echo "----------------------------------------"
}

# 主循环
while true; do
    clear
    echo "========================================="
    echo "Prompt 优化训练监控"
    echo "时间: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "========================================="
    echo ""

    if check_completion; then
        echo "✅ 训练完成！"
        echo ""
        show_progress
        echo ""
        echo "查看完整结果:"
        echo "  tail -100 $LOG_FILE"
        echo ""
        echo "对比结果:"
        echo "  python scripts/compare_prompt_optimization.py"
        break
    else
        show_progress
        echo ""
        echo "训练进行中... (每 30 秒刷新)"
        echo "按 Ctrl+C 退出监控"
        sleep 30
    fi
done
