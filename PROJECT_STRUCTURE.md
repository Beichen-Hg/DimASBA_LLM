# 项目结构说明

**更新日期**: 2026-03-02
**状态**: 清理整合后

---

## 目录结构

```
project/
├── configs/
│   └── methods/
│       ├── core/                    # 核心配置 (2 个)
│       │   ├── d18d_arousal_amplify.yaml
│       │   └── d15g_zho3_jpn2.yaml
│       └── archive/                 # 归档配置 (224 个)
│           ├── failed_methods/      # 失败方法 (D19-D28)
│           ├── historical/          # 历史实验 (D12-D17)
│           └── variants/            # 方法变体
│
├── docs/                            # 核心文档 (14 个)
│   ├── FINAL_SUMMARY.md            # ⭐ 项目总结
│   ├── EFFECTIVE_METHODS.md        # ⭐ 有效方法详解
│   ├── FAILED_METHODS.md           # ⭐ 失败方法分析
│   ├── CROSS_DATASET_FINAL.md      # 跨数据集验证
│   ├── D28E_POSTMORTEM.md          # D28e 失败分析
│   ├── CONTRASTIVE_LEARNING_ANALYSIS.md
│   ├── CLEANUP_PLAN.md
│   └── archive/                     # 归档文档 (20 个)
│
├── src/
│   ├── models/
│   │   ├── encoder.py              # XLM-R encoder
│   │   ├── heads.py                # VA regression head
│   │   └── losses.py               # Loss functions
│   ├── train/
│   │   ├── train_dimasr.py         # 主训练脚本
│   │   └── calibration.py          # Post-hoc 校准
│   └── data/
│       └── dataset.py              # 数据加载
│
├── tests/                           # 核心测试 (2 个)
│   ├── test_d7_teacher.py
│   ├── test_d7_va_bins.py
│   └── archive/                     # 归档测试 (6 个)
│
├── scripts/
│   ├── run_one.sh                  # 单次训练
│   └── setup_conda.sh              # 环境配置
│
├── outputs/
│   └── runs/                        # 训练输出
│
├── CLEANUP_SUMMARY.md              # 清理总结
├── PROJECT_STRUCTURE.md            # 本文档
└── backup_before_cleanup_20260302.tar.gz  # 完整备份
```

---

## 核心文件说明

### 配置文件

#### configs/methods/core/d18d_arousal_amplify.yaml
- **用途**: 最优方法配置
- **性能**: test_rmse_va = 0.5510 ± 0.0055
- **组成**: D15g + ordinal regression + pairwise ranking
- **使用**: `bash scripts/run_one.sh 42 d18d_arousal_amplify`

#### configs/methods/core/d15g_zho3_jpn2.yaml
- **用途**: D18d 的基础配置
- **组成**: XLM-R + teacher distillation + auxiliary data
- **使用**: 作为 D18d 的依赖

### 文档

#### docs/FINAL_SUMMARY.md ⭐
- **内容**: 项目完整总结
- **包含**: 历程、成果、方法详解、失败分析、教训
- **适合**: 快速了解整个项目

#### docs/EFFECTIVE_METHODS.md ⭐
- **内容**: 有效方法详细说明
- **包含**: D18d 实现、辅助组件、配置指南、超参数调优
- **适合**: 理解和使用 D18d

#### docs/FAILED_METHODS.md ⭐
- **内容**: 失败方法分析
- **包含**: 10 个失败方法、原因分析、教训总结
- **适合**: 避免重复错误

### 代码

#### src/train/train_dimasr.py
- **用途**: 主训练脚本
- **功能**: 数据加载、模型训练、评估、保存
- **集成**: D18d ordinal + ranking loss

#### src/models/losses.py
- **用途**: Loss 函数定义
- **包含**: MSE, ordinal regression, pairwise ranking
- **核心**: D18d 的两个辅助 loss

#### src/train/calibration.py
- **用途**: Post-hoc 校准
- **方法**: OLS, mean shift, constrained
- **效果**: ~1-2% RMSE 改善

### 测试

#### tests/test_d7_teacher.py
- **用途**: Teacher distillation 测试
- **覆盖**: 加载、join、权重计算

#### tests/test_d7_va_bins.py
- **用途**: VA bins 测试
- **覆盖**: 区域划分、重加权

---

## 快速开始

### 1. 环境配置
```bash
bash scripts/setup_conda.sh
```

### 2. 运行最优方法
```bash
# 单次运行
bash scripts/run_one.sh 42 d18d_arousal_amplify

# 3-seed 验证
for seed in 42 123 456; do
  bash scripts/run_one.sh $seed d18d_arousal_amplify
done
```

### 3. 查看结果
```bash
cat outputs/runs/*/metrics.json | jq '.test_rmse_va'
```

### 4. 运行测试
```bash
pytest -q
```

---

## 归档说明

### 为什么归档？
- 保留历史记录
- 避免混淆（不使用失败方法）
- 保持代码库清晰

### 归档内容

#### configs/methods/archive/failed_methods/
- D19-D28 失败方法配置 (39 个)
- 包含所有超参数变体

#### configs/methods/archive/historical/
- D12-D17 历史实验配置 (17 个)
- 早期探索阶段的实验

#### configs/methods/archive/variants/
- D10/D11/D15/D18 方法变体 (168 个)
- 不同数据集、不同超参数的配置

#### docs/archive/
- D23/D24/D26/D27/D28 相关文档 (20 个)
- 实验过程文档、进度报告

#### tests/archive/
- D19/D20/D21/D23/D24/D26/D28 测试 (6 个)
- 失败方法的单元测试

### 如何恢复归档文件？
```bash
# 从归档恢复特定配置
cp configs/methods/archive/failed_methods/d28*.yaml configs/methods/

# 或恢复完整备份
tar -xzf backup_before_cleanup_20260302.tar.gz
```

---

## 开发指南

### 添加新方法
1. 在 `src/models/losses.py` 添加新 loss
2. 在 `src/train/train_dimasr.py` 集成
3. 创建配置文件 `configs/methods/dXX_method_name.yaml`
4. 添加测试 `tests/test_dXX_method.py`
5. 运行验证 `bash scripts/run_one.sh 42 dXX_method_name`

### 修改现有方法
1. 修改对应的 loss/head/module
2. 更新配置文件
3. 运行测试确保不破坏现有功能
4. 3-seed 验证性能

### 文档更新
- 修改核心组件 → 更新 `docs/EFFECTIVE_METHODS.md`
- 新增失败方法 → 更新 `docs/FAILED_METHODS.md`
- 项目里程碑 → 更新 `docs/FINAL_SUMMARY.md`

---

## 常见问题

### Q: 如何找到最优配置？
A: `configs/methods/core/d18d_arousal_amplify.yaml`

### Q: 如何理解 D18d 方法？
A: 阅读 `docs/EFFECTIVE_METHODS.md`

### Q: 为什么某个方法失败了？
A: 查看 `docs/FAILED_METHODS.md`

### Q: 如何恢复归档的文件？
A: 从 `configs/methods/archive/` 或 `backup_before_cleanup_20260302.tar.gz` 恢复

### Q: 测试失败怎么办？
A: 运行 `pytest -v` 查看详细错误信息

---

## 维护建议

### 定期清理
- 每月归档过时的实验配置
- 每季度更新核心文档
- 每半年创建新的完整备份

### 文档更新
- 新方法验证后立即更新文档
- 失败方法及时记录到 FAILED_METHODS.md
- 保持 FINAL_SUMMARY.md 与项目状态同步

### 代码质量
- 所有改动必须通过测试
- 新方法必须有单元测试
- 保持代码简洁，避免过度工程

---

**最后更新**: 2026-03-02 22:00
**维护者**: 项目团队
