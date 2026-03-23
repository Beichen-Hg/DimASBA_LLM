# W1 Architecture Ablation Study

快速测试不同架构组件的消融实验框架。

## 架构组件

### 1. Head类型
- `linear`: 简单线性层 (8K参数)
- `mlp`: 单层MLP (1M参数)
- `dual_mlp`: V/A分支MLP (2.4M参数)
- `bottleneck`: 沙漏形MLP (待实现)
- `attention_head`: 带attention的head (待实现)

### 2. Pooling策略
- `last_token`: 只用最后一个token
- `mean`: 平均所有token
- `gated_last_mean`: 门控加权平均
- `attention`: 学习attention权重 (待实现)
- `multi_head`: 多头attention pooling (待实现)

### 3. 特征提取
- `last_layer`: 只用最后一层
- `last_2_layers`: 最后2层加权融合 (待实现)
- `last_3_layers`: 最后3层加权融合 (待实现)

## 快速测试流程

### 方案A: 小规模快速验证 (推荐)
```bash
# 1. 在jpn_hotel上快速测试 (2-3小时/实验)
bash scripts/experiments/w1_architecture_ablation/quick_test.sh

# 2. 只训练1-2个epoch，快速看趋势
# 3. 选出最好的2-3个配置
# 4. 在完整数据上验证
```

### 方案B: 并行测试 (如果有多GPU)
```bash
# 同时测试多个配置
bash scripts/experiments/w1_architecture_ablation/parallel_test.sh
```

### 方案C: 从checkpoint恢复 (最快)
```bash
# 从已有的W1 checkpoint开始
# 只替换head，重新训练head
bash scripts/experiments/w1_architecture_ablation/head_only_test.sh
```

## 实验配置模板

所有配置都基于原版W1，只改变一个组件：

```
configs/
├── head_ablation/
│   ├── linear.yaml          # baseline
│   ├── mlp_256.yaml         # hidden=256
│   ├── mlp_512.yaml         # hidden=512
│   ├── mlp_1024.yaml        # hidden=1024
│   ├── dual_mlp.yaml        # V/A分支
│   └── bottleneck.yaml      # 沙漏形
├── pooling_ablation/
│   ├── last_token.yaml      # baseline
│   ├── mean.yaml
│   ├── gated_last_mean.yaml
│   └── attention.yaml       # 待实现
└── layer_ablation/
    ├── last_layer.yaml      # baseline
    ├── last_2_layers.yaml   # 待实现
    └── last_3_layers.yaml   # 待实现
```

## 预期时间

| 方案 | 单个实验 | 总时间 (10个配置) | GPU需求 |
|------|---------|------------------|---------|
| 快速验证 (1 epoch) | 30分钟 | 5小时 | 1 GPU |
| 快速验证 (2 epochs) | 1小时 | 10小时 | 1 GPU |
| 完整训练 (4 epochs) | 2-3小时 | 20-30小时 | 1 GPU |
| 并行测试 (4 epochs) | 2-3小时 | 2-3小时 | 4 GPU |

## 评估指标

快速评估只看Dev性能：
- RMSE_VA (主要指标)
- PCC_A (Arousal相关性)
- std_gap_a (Arousal collapse)

## 使用示例

```bash
# 1. 快速测试所有head类型
cd /home/zolihkmu/proposal/project
bash scripts/experiments/w1_architecture_ablation/test_heads.sh

# 2. 快速测试所有pooling策略
bash scripts/experiments/w1_architecture_ablation/test_pooling.sh

# 3. 分析结果
python scripts/experiments/w1_architecture_ablation/analyze_results.py
```
