#!/bin/bash
# 清理 outputs/ 中的废弃目录

echo "=== 清理 outputs/ 废弃目录 ==="

# 删除废弃的 artifacts
rm -rf outputs/proto_artifacts/
rm -rf outputs/fn_artifacts/
rm -rf outputs/synthetic/
rm -rf outputs/logs/
rm -rf outputs/paper_scd_logs/
rm -rf outputs/cross_dataset_eval_*/

echo "已删除："
echo "  - proto_artifacts/ (D4 原型，已废弃)"
echo "  - fn_artifacts/ (D5 FN 治理，已废弃)"
echo "  - synthetic/ (合成数据，未使用)"
echo "  - logs/ (旧日志)"
echo "  - paper_scd_logs/ (论文日志)"

du -sh outputs/
