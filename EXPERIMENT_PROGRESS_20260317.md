# 实验进度报告 (2026-03-17 14:05)

## 总体状态

- **实验名称**: baseline_pure (纯 baseline，无辅助数据)
- **开始时间**: 2026-03-17 11:32
- **完成时间**: 2026-03-17 14:00
- **总耗时**: ~2.5 小时
- **状态**: ✅ 已完成

## 实验配置

- **模型**: XLM-RoBERTa-Large
- **任务**: small_llm_va (VA 回归)
- **训练设置**: 
  - Epochs: 3
  - Learning rate: 0.0002
  - Loss: Huber
  - Max length: 192
  - Pooling: mean
- **数据**: 仅使用目标数据集，无辅助数据

## 完成的实验 (8/8)

| 数据集 | 语言 | 领域 | RMSE_VA | std_gap_a | std_gap_v | 完成时间 |
|--------|------|------|---------|-----------|-----------|----------|
| zho_laptop | ZHO | laptop | 0.7253 | 0.143 | 0.110 | 12:04 |
| zho_restaurant | ZHO | restaurant | 0.7512 | 0.213 | 0.313 | 14:00 |
| jpn_hotel | JPN | hotel | 0.9096 | 0.404 | 0.236 | 12:28 |
| eng_restaurant | ENG | restaurant | 0.9677 | 0.008 | 0.030 | 12:40 |
| eng_laptop | ENG | laptop | 1.0532 | 0.256 | 0.422 | 12:59 |
| ukr_restaurant | UKR | restaurant | 1.1586 | 0.286 | 0.055 | 12:15 |
| deu_politics | DEU | politics | 1.3498 | 0.317 | 0.303 | 11:59 |
| eng_env | ENG | environmental_protection | 1.7957 | 0.255 | 0.199 | 12:19 |

## 关键发现

### 1. 性能排序（从好到差）
```
1. zho_laptop:      0.7253  (最优)
2. zho_restaurant:  0.7512
3. jpn_hotel:       0.9096
4. eng_restaurant:  0.9677
5. eng_laptop:      1.0532
6. ukr_restaurant:  1.1586
7. deu_politics:    1.3498
8. eng_env:         1.7957  (最差)
```

### 2. Arousal 方差坍缩分析

**严重坍缩 (std_gap_a > 0.3)**:
- jpn_hotel: 0.404 (最严重)
- deu_politics: 0.317

**中等坍缩 (0.2 < std_gap_a < 0.3)**:
- ukr_restaurant: 0.286
- eng_laptop: 0.256
- eng_env: 0.255
- zho_restaurant: 0.213

**轻微坍缩 (std_gap_a < 0.2)**:
- zho_laptop: 0.143
- eng_restaurant: 0.008 (几乎无坍缩)

### 3. 语言差异

**中文 (ZHO)**: 性能最好
- zho_laptop: 0.7253
- zho_restaurant: 0.7512
- 平均: 0.7383

**日语 (JPN)**: 中等
- jpn_hotel: 0.9096

**英语 (ENG)**: 差异大
- eng_restaurant: 0.9677 (好)
- eng_laptop: 1.0532 (中)
- eng_env: 1.7957 (差)
- 平均: 1.2722

**其他语言**: 较差
- ukr_restaurant: 1.1586
- deu_politics: 1.3498

### 4. 领域差异

**Restaurant**: 
- zho: 0.7512
- eng: 0.9677
- ukr: 1.1586
- 平均: 0.9592

**Laptop**:
- zho: 0.7253
- eng: 1.0532
- 平均: 0.8893

**其他**:
- jpn_hotel: 0.9096
- deu_politics: 1.3498
- eng_env: 1.7957

## 与 D40 系列对比

### JPN Hotel
```
D40a (baseline + aux):     0.8799
baseline_pure (no aux):    0.9096  (+3.4% 恶化)
```
**结论**: 辅助数据有效（-3.4%）

### ENG Env
```
D40a (baseline + aux):     1.6719
baseline_pure (no aux):    1.7957  (+7.4% 恶化)
```
**结论**: 辅助数据显著有效（-7.4%）

## 数据集特征分析

### 训练集大小
```
zho_restaurant:  8523 (最大)
zho_laptop:      6502
eng_laptop:      5773
eng_restaurant:  3659
jpn_hotel:       2846
ukr_restaurant:  2487
eng_env:         2059
deu_politics:    1335 (最小)
```

**观察**: 数据集大小与性能**不完全相关**
- zho_restaurant (8523) → 0.7512 (好)
- eng_env (2059) → 1.7957 (差)
- 说明数据质量和分布比数量更重要

### Arousal 分布特征

**从 metrics.json 提取的统计**:

| 数据集 | true_std_a | pred_std_a | std_gap_a |
|--------|-----------|-----------|-----------|
| eng_restaurant | 0.829 | 0.821 | 0.008 |
| zho_laptop | 0.675 | 0.533 | 0.143 |
| eng_env | 1.047 | 0.792 | 0.255 |
| jpn_hotel | 0.821 | 0.417 | 0.404 |

**关键洞察**:
- eng_restaurant 的 arousal 分布最健康（std_gap 仅 0.008）
- jpn_hotel 的 arousal 坍缩最严重（std_gap 0.404）
- 坍缩程度与数据集大小无关

## 下一步建议

### 1. 立即行动：分析 eng_restaurant 为什么不坍缩

**可能原因**:
- 数据标注质量更高
- Arousal 分布更均匀
- 文本特征更明显

**行动**:
```bash
python scripts/analyze_annotation_distribution.py \
  --dataset eng_restaurant \
  --compare jpn_hotel
```

### 2. 验证辅助数据的价值

**对比实验**:
```
baseline_pure vs D40a (baseline + aux)
- JPN Hotel: -3.4%
- ENG Env:   -7.4%
```

**结论**: 辅助数据确实有效，但效果因数据集而异

### 3. 探索新方案

基于 baseline_pure 的结果，推荐：

**方案 1: Quantile Regression**
- 针对 arousal 坍缩问题
- 预期改善: std_gap_a 从 0.3 → 0.2

**方案 2: 数据增强**
- 针对小数据集（deu_politics, eng_env）
- 使用合成数据或跨语言迁移

**方案 3: 领域自适应**
- 针对 eng_env 的极差性能
- 使用 domain adaptation 技术

## 实验文件

- **配置**: `scripts/experiments/baseline_pure/*.yaml` (8 个)
- **日志**: `outputs/logs/baseline_pure/*.log` (8 个)
- **结果**: `outputs/runs/20260317_*_baseline_pure_seed42/` (9 个目录)
- **报告**: `reports/overall.csv` (已更新)

## 资源消耗

- **GPU 时间**: ~2.5 小时 (H800)
- **磁盘空间**: ~3.6 GB (模型 checkpoints)
- **并行度**: 串行执行（避免 GPU 冲突）

---

**报告生成时间**: 2026-03-17 14:05
**报告生成者**: Claude Code
**状态**: ✅ 实验完成，数据已整理
