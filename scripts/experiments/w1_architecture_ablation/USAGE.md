# W1 快速架构测试框架 - 使用指南

## 📦 已创建的文件

### 测试脚本
1. **`test_one.sh`** - 单个实验测试（推荐用于验证）
2. **`quick_test.sh`** - 顺序测试所有配置
3. **`parallel_test.sh`** - 并行测试（需要多GPU）
4. **`simple_test.sh`** - 简化版测试
5. **`analyze_results.py`** - 结果分析脚本

### 配置文件
已自动生成在 `configs/` 目录：
- `w1_ablation_head_linear.yaml`
- `w1_ablation_head_mlp_512.yaml`
- `w1_ablation_head_dual_mlp.yaml`

## 🚀 快速开始

### 方案1: 单个实验测试（推荐）

```bash
cd /home/zolihkmu/proposal/project

# 测试单个配置（约1小时）
bash scripts/experiments/w1_architecture_ablation/test_one.sh
```

### 方案2: 顺序测试所有配置

```bash
# 测试3个head类型（约3小时）
for exp in head_linear head_mlp_512 head_dual_mlp; do
    python src/train/train_small_llm_va.py \
        --config configs/w1_ablation_${exp}.yaml \
        2>&1 | tee logs/w1_ablation_${exp}.log
done
```

### 方案3: 手动并行测试（如果有多GPU）

```bash
# 在不同GPU上同时运行
CUDA_VISIBLE_DEVICES=0 python src/train/train_small_llm_va.py \
    --config configs/w1_ablation_head_linear.yaml &

CUDA_VISIBLE_DEVICES=1 python src/train/train_small_llm_va.py \
    --config configs/w1_ablation_head_mlp_512.yaml &

CUDA_VISIBLE_DEVICES=2 python src/train/train_small_llm_va.py \
    --config configs/w1_ablation_head_dual_mlp.yaml &

wait
```

## 📊 监控进度

### 检查训练状态
```bash
# 查看日志
tail -f logs/w1_ablation_head_linear.log

# 查看GPU使用
watch -n 1 nvidia-smi

# 查看进程
ps aux | grep train_small_llm_va
```

### 检查结果
```bash
# 查看metrics
cat outputs/runs/*w1_ablation*/metrics.json

# 运行分析
python scripts/experiments/w1_architecture_ablation/analyze_results.py
```

## 📈 预期结果

### 时间估算
- 单个实验: ~1小时（2 epochs）
- 3个实验顺序: ~3小时
- 3个实验并行: ~1小时（需要3个GPU）

### 输出文件
```
outputs/runs/
├── *_w1_ablation_head_linear_seed42/
│   ├── metrics.json
│   └── checkpoint.pt
├── *_w1_ablation_head_mlp_512_seed42/
│   └── metrics.json
└── *_w1_ablation_head_dual_mlp_seed42/
    └── metrics.json

logs/
├── w1_ablation_head_linear.log
├── w1_ablation_head_mlp_512.log
└── w1_ablation_head_dual_mlp.log
```

## 🔍 分析结果

运行分析脚本后，会输出：

```
Head Type Ablation Analysis
----------------------------------------
Head Type            RMSE_VA      PCC_A      std_gap_a    Best Epoch
linear               0.9500       0.5800     0.4000       1
mlp_512              0.9200       0.6100     0.3700       1
dual_mlp             0.9000       0.6300     0.3500       2

✓ Best Head Type: dual_mlp
  RMSE_VA: 0.9000

Recommendations
----------------------------------------
✓ Best Head Type: dual_mlp
  RMSE_VA: 0.9000
  PCC_A: 0.6300

Next Steps:
1. 在完整数据集上验证推荐配置
2. 测试推荐配置的组合效果
3. 如果效果好，在所有数据集上运行
```

## 🎯 下一步

### 如果找到更好的配置

1. **在完整数据上验证**
```bash
# 修改配置，增加epochs和辅助数据
cp configs/w1_ablation_head_dual_mlp.yaml \
   configs/w1_optimized.yaml

# 编辑配置
# - n_epochs: 2 → 4
# - auxiliary_data.enabled: false → true

# 运行完整训练
python src/train/train_small_llm_va.py \
    --config configs/w1_optimized.yaml
```

2. **在所有数据集上测试**
```bash
for dataset in jpn_hotel eng_restaurant zho_laptop; do
    # 创建数据集特定配置
    # 运行训练
done
```

### 如果改善有限

说明架构不是主要瓶颈，考虑：
1. 优化学习率和训练策略
2. 改进数据增强
3. 尝试其他方向（如Prompt优化）

## 🛠️ 故障排除

### 问题1: ModuleNotFoundError
```bash
# 设置Python路径
export PYTHONPATH="/home/zolihkmu/proposal/project:$PYTHONPATH"
```

### 问题2: GPU内存不足
```bash
# 减小batch size或使用gradient accumulation
# 在配置中修改:
# batch_size: 1
# grad_accum: 8  # 增加这个值
```

### 问题3: 训练太慢
```bash
# 减少epochs或使用更小的数据集
# n_epochs: 2 → 1
# 或者只用primary数据，不用auxiliary
```

## 📝 配置说明

### Head类型对比

| Head Type | 参数量 | 复杂度 | 适用场景 |
|-----------|--------|--------|---------|
| linear | 8K | 最简单 | Baseline |
| mlp_512 | 520K | 中等 | 平衡性能和速度 |
| dual_mlp | 2.4M | 最复杂 | 最大表达能力 |

### 关键配置参数

```yaml
# 快速测试配置
n_epochs: 2              # 快速验证
auxiliary_data.enabled: false  # 只用primary数据
batch_size: 1
grad_accum: 4

# 完整训练配置
n_epochs: 4              # 充分训练
auxiliary_data.enabled: true   # 使用辅助数据
batch_size: 1
grad_accum: 8
```

## 💡 最佳实践

1. **先测试单个配置** - 验证脚本和环境正常
2. **监控第一个epoch** - 确保loss在下降
3. **并行测试** - 如果有多GPU，充分利用
4. **保存日志** - 便于后续分析和调试
5. **及时分析** - 不要等所有实验完成才看结果

## 📞 需要帮助？

如果遇到问题：
1. 检查日志文件: `logs/w1_ablation_*.log`
2. 检查GPU状态: `nvidia-smi`
3. 检查进程状态: `ps aux | grep train`
4. 查看错误信息并根据提示修复

---

**创建时间**: 2026-03-23
**作者**: Claude (linux-do-4.5)
**状态**: 已部署，等待实验结果
