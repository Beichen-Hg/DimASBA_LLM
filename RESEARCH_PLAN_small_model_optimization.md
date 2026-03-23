# 研究计划：小模型 VA 回归优化

**目标**：如何让 XLM-RoBERTa-Large (560M) 在 VA 回归任务上达到接近 SOTA 的性能

**当前基线**：D18d test_rmse_va = 0.5502±0.006 (3-seed)

---

## 核心挑战

1. **数据稀缺**：ZHO environmental_protection 仅 1091 训练样本
2. **A 维度坍缩**：预测 std 仅为 gold 的 44%（raw），校准后更严重
3. **跨语言迁移失败**：D12 实验证明跨语言辅助数据有害
4. **标注噪声**：VA 标注主观性强，存在不一致

---

## 实验路线图

### Phase 1：正则化增强（P0，1-2 天）

#### D23 — R-Drop
**动机**：Dropout 一致性正则化，强制模型在不同 dropout mask 下预测一致

**实现**：
- 每个 batch 前向两次（不同 dropout mask）
- 添加 KL 散度 loss：`KL(p1 || p2) + KL(p2 || p1)`
- 零额外参数，仅增加 ~30% 训练时间

**配置**：
```yaml
rdrop:
  enabled: true
  alpha: 5.0  # R-Drop loss weight
  # 对 VA 回归，使用 MSE 代替 KL
  mode: "mse"  # or "kl" for distribution
```

**预期**：+2-5% RMSE 改善（基于 NLP 任务经验）

---

#### D24 — Focal Loss for A_high
**动机**：自适应样本加权，重点关注 A_high 区域（坍缩严重）

**实现**：
- 替换 MSE 为 Focal MSE：`(1 - exp(-|pred - target|))^gamma * MSE`
- 或基于 VA 区域的动态权重：A_high 样本权重 × 3

**配置**：
```yaml
focal_loss:
  enabled: true
  gamma: 2.0
  # 或使用 region-based
  region_based: true
  a_high_weight: 3.0
```

**预期**：改善 A 维度 pcc，可能略微牺牲 V 维度

---

#### D25 — Longer Training (10-15 epochs)
**动机**：当前 5 epochs 可能欠拟合，尤其是辅助数据量大时

**实现**：
- 延长到 10 epochs
- 添加 early stopping（patience=3）
- 监控 dev 指标，避免过拟合

**配置**：
```yaml
n_epochs: 10
early_stopping:
  enabled: true
  patience: 3
  metric: "rmse_va"
  mode: "min"
```

**预期**：如果当前欠拟合，可能有 1-3% 改善

---

### Phase 2：参数高效微调（P1，3-5 天）

#### D26 — LoRA Fine-tuning
**动机**：减少可训练参数，提升泛化能力，避免过拟合

**实现**：
- 冻结 XLM-R 主体，仅训练 LoRA 低秩矩阵
- rank=8, alpha=16
- 应用到 query/value 投影层

**配置**：
```yaml
lora:
  enabled: true
  rank: 8
  alpha: 16
  target_modules: ["query", "value"]
  dropout: 0.1
```

**预期**：
- 可训练参数：560M → ~2M (0.4%)
- 训练速度提升 ~30%
- 泛化能力提升，可能 +1-3% RMSE 改善

---

#### D27 — Supervised Contrastive Learning (Enhanced)
**动机**：利用 VA 区域作为伪标签，学习更好的表示

**实现**：
- 基于 D10 框架，但增强：
  1. 使用更细粒度的 VA 区域（5×5 = 25 类）
  2. 添加 hard negative mining
  3. 使用 momentum encoder

**配置**：
```yaml
contrastive:
  enabled: true
  loss_weight: 0.2
  temperature: 0.05
  n_regions_v: 5
  n_regions_a: 5
  hard_negative_mining: true
  momentum: 0.999
```

**预期**：改善表示质量，+2-4% RMSE 改善

---

#### D28 — Multi-task Learning (VA + Sentiment)
**动机**：联合训练 VA 回归和情感分类，共享表示

**实现**：
- 添加情感分类头（3 类：neg/neu/pos）
- 基于 V 维度自动生成伪标签：V<4→neg, 4≤V≤6→neu, V>6→pos
- 多任务 loss：`L = L_va + alpha * L_sentiment`

**配置**：
```yaml
multitask:
  enabled: true
  sentiment_weight: 0.3
  sentiment_from_v: true
  v_thresholds: [4.0, 6.0]
```

**预期**：改善 V 维度预测，+1-2% RMSE 改善

---

### Phase 3：数据增强（P1，3-5 天）

#### D29 — Mixup in Embedding Space
**动机**：特征空间插值，增加训练样本多样性

**实现**：
- 在 encoder 输出层做 mixup：`h_mix = lambda * h1 + (1-lambda) * h2`
- 对应的 VA 也做插值：`va_mix = lambda * va1 + (1-lambda) * va2`
- lambda ~ Beta(alpha, alpha)

**配置**：
```yaml
mixup:
  enabled: true
  alpha: 0.2
  prob: 0.5  # 50% 的 batch 使用 mixup
```

**预期**：+1-3% RMSE 改善，提升泛化

---

#### D30 — Back-Translation Augmentation
**动机**：通过回译生成同义样本，扩充训练集

**实现**：
- 使用 MarianMT (zho→eng→zho)
- 保留原始 VA 标注
- 仅对训练集增强，不改变 dev/test

**配置**：
```yaml
augmentation:
  enabled: true
  method: "back_translation"
  target_lang: "eng"
  augment_ratio: 0.5  # 每个样本生成 0.5 个增强样本
```

**预期**：+2-5% RMSE 改善（取决于回译质量）

---

### Phase 4：高级方法（P2，1-2 周）

#### D31 — Adversarial Training (FGM)
**动机**：对抗性扰动提升鲁棒性

**实现**：
- Fast Gradient Method (FGM)
- 在 embedding 层添加对抗扰动
- epsilon=1.0

**配置**：
```yaml
adversarial:
  enabled: true
  method: "fgm"
  epsilon: 1.0
  attack_layers: ["embeddings"]
```

**预期**：+1-3% RMSE 改善

---

#### D32 — Distribution Matching Loss (MMD)
**动机**：显式匹配预测分布和真实分布

**实现**：
- 添加 Maximum Mean Discrepancy (MMD) loss
- 分别对 V 和 A 维度计算
- 使用 RBF kernel

**配置**：
```yaml
distribution_matching:
  enabled: true
  loss_weight: 0.1
  kernel: "rbf"
  bandwidth: 1.0
```

**预期**：改善 A 维度坍缩，+2-4% RMSE 改善

---

#### D33 — Ensemble (Top-K Models)
**动机**：多模型融合，提升稳定性

**实现**：
- 选择 top-3 单模型（不同 seed/配置）
- 简单平均或加权平均
- 可选：stacking

**预期**：+3-5% RMSE 改善（基于 D18d ensemble 经验）

---

## 实验优先级与时间规划

### Week 1：快速验证（P0）
- **Day 1-2**: D23 R-Drop
- **Day 3**: D24 Focal Loss
- **Day 4**: D25 Longer Training
- **Day 5**: 分析结果，选择最优方法

### Week 2：中等投入（P1）
- **Day 1-2**: D26 LoRA
- **Day 3-4**: D27 Contrastive Learning
- **Day 5**: D28 Multi-task Learning

### Week 3：数据增强（P1）
- **Day 1-2**: D29 Mixup
- **Day 3-5**: D30 Back-Translation

### Week 4：高级方法（P2）
- **Day 1-2**: D31 Adversarial Training
- **Day 3-4**: D32 Distribution Matching
- **Day 5**: D33 Ensemble

---

## 成功指标

### 短期目标（Week 1-2）
- test_rmse_va < 0.54 (-2% vs D18d)
- test_pcc_a > 0.71 (+2% vs D18d)

### 中期目标（Week 3-4）
- test_rmse_va < 0.52 (-5% vs D18d)
- test_pcc_a > 0.73 (+5% vs D18d)

### 长期目标（1-2 月）
- test_rmse_va < 0.50 (-10% vs D18d)
- test_pcc_a > 0.75 (+8% vs D18d)
- 接近或超越 SemEval-2026 Task 3 排行榜前 3

---

## 风险与应对

### 风险 1：过拟合
- **表现**：dev 指标持续改善，test 指标下降
- **应对**：early stopping, 更强正则化, 数据增强

### 风险 2：训练不稳定
- **表现**：loss 震荡，指标方差大
- **应对**：降低学习率，gradient clipping，warmup

### 风险 3：方法无效
- **表现**：多个方法尝试后无改善
- **应对**：回归基础，分析 error case，寻找新方向

---

## 下一步行动

1. **立即开始**：实现 D23 R-Drop（最简单，最可能有效）
2. **并行准备**：设计 D24 Focal Loss 和 D25 Longer Training 配置
3. **代码审查**：确保 D18d 基线可复现，无遗漏组件

**预计开始时间**：2026-03-01 下午
**负责人**：Claude + User
**预计完成时间**：2026-03-29（4 周）
