#!/bin/bash
# 清理 configs/methods/ 冗余配置

echo "=== 清理 configs/methods/ ==="

cd configs/methods/

# 统计清理前
before=$(ls -1 | wc -l)
echo "清理前：$before 个配置文件"

# 删除归档目录
if [ -d "archive" ]; then
  rm -rf archive/
  echo "✓ 删除 archive/ 目录"
fi

# 删除失败方法配置 (D19-D28)
rm -f d19*.yaml d20*.yaml d21*.yaml d22*.yaml d23*.yaml d24*.yaml d25*.yaml d26*.yaml d27*.yaml d28*.yaml
echo "✓ 删除 D19-D28 失败方法配置"

# 删除历史实验配置 (D4, D5, D12-D17)
rm -f d4*.yaml d5*.yaml d12*.yaml d13*.yaml d14*.yaml d16*.yaml d17*.yaml
echo "✓ 删除 D4/D5/D12-D17 历史配置"

# 删除变体配置（保留最终版本）
rm -f d15[a-f]_*.yaml d18[a-c]_*.yaml
echo "✓ 删除变体配置"

# 统计清理后
after=$(ls -1 | wc -l)
echo "清理后：$after 个配置文件"
echo "删除：$((before - after)) 个"

cd ../..
du -sh configs/
