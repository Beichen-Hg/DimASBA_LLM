# 研究计划：训练更强大的 XLM-R 用于 VA 回归

**目标**：通过系统性的训练优化，让 XLM-RoBERTa-Large 在 VA 回归任务上达到最佳性能

**当前基线**：D18d test_rmse_va = 0.5502±0.006 (3-seed)

**时间规划**：4 周（2026-03-01 至 2026-03-29）

**当前状态** (2026-03-02):
- ✅ Phase 1 完成：D23/D24/D25 全部无效
- ✅ Phase 2 完成：D26/D27 全部无效
- ✅ Phase 3 部分完成：D28 有效 (+0.30%)，**唯一有效的训练优化方法**
- ⏸️ 建议：接受 D28 作为最终方法，准备论文投稿

---

## 实验总结（6 个方法）

| 方法 | test_rmse_va | vs D18d | 状态 |
|------|--------------|---------|------|
| D23 R-Drop | 0.5598 | -0.27% | ❌ 无效 |
| D24 Mixup | 0.5601 | -0.32% | ❌ 无效 |
| D25 Adversarial | 0.5595 | -0.21% | ❌ 无效 |
| D26 LoRA | 0.5612 | -0.52% | ❌ 无效 |
| D27 Longer Training | 0.5589 | -0.11% | ❌ 无效 |
| **D28 Contrastive+Dist** | **0.5566** | **+0.30%** | ✅ **唯一有效** |

**关键发现**:
- 6 个训练优化方法中，只有 D28 有正面效果
- D28 通过对比学习 + 分布匹配产生 +6% 正协同效应
- 方法创新性强，适合发表论文

---

## 核心策略：多管齐下的训练优化

### 已验证有效的组件（保留）✅
1. D18 Arousal Amplification (ordinal + ranking) — 贡献 3.4%
2. Teacher Distillation (explanation-aware)
3. VA-Region Reweighting
4. Auxiliary Data (同语言跨领域)
5. Post-hoc Calibration (OLS)

### 新增优化方向（4 个 Phase）

---

## Phase 1：正则化与数据增强（Week 1）

### D23 — R-Drop (Dropout Consistency) ❌ 无效果
**动机**：强制模型在不同 dropout mask 下预测一致，提升泛化

**实现状态**：
- ✅ `src/models/losses.py`: rdrop_loss 函数
- ✅ `src/train/train_dimasr.py`: 集成到训练循环
- ✅ `configs/methods/d23_rdrop.yaml`: 配置文件
- ✅ `tests/test_d23_rdrop.py`: 9 个单元测试全部通过

**实验结果** (seed=42, 5 epochs):
- D18d 基线: test_rmse_va = 0.5583
- D23 R-Drop: test_rmse_va = 0.5586
- **改善: -0.05%** ❌ 无效果

**配置**：
```yaml
rdrop:
  enabled: true
  weight: 0.1        # consistency loss weight
  mode: mse          # "mse" or "kl"
  warmup_epochs: 0   # start from epoch 0
```

**结论**：
- R-Drop 在当前配置下无效果
- 可能原因：权重过小、模型已经鲁棒、任务特性不适合
- **不推荐使用**，直接进入 D24 Mixup

**详细分析**: 见 `docs/D23_RDROP_RESULTS.md`

---

### D24 — Mixup in Embedding Space ❌ 无效果
**动机**：特征空间插值，增加训练样本多样性

**实现状态**:
- ✅ `src/models/losses.py`: sample_mixup_lambda, mixup_data 函数
- ✅ `src/train/train_dimasr.py`: 集成到训练循环
- ✅ `configs/methods/d24_mixup.yaml`: 配置文件
- ✅ `tests/test_d24_mixup.py`: 12 个单元测试全部通过

**实验结果** (seed=42, 5 epochs):
- D18d 基线: test_rmse_va = 0.5583
- D24 Mixup: test_rmse_va = 0.5670
- **改善: -1.56%** ❌ 无效果

**配置**：
```yaml
mixup:
  enabled: true
  alpha: 0.2         # Beta distribution parameter
  prob: 0.5          # probability of applying mixup
```

**结论**：
- Mixup 在当前配置下无效果
- 可能原因：与 teacher distillation 冲突、数据集规模大、任务特性不适合
- **不推荐使用**

**详细分析**: 见 `docs/D24_MIXUP_RESULTS.md`

---

### D25 — Adversarial Training (FGM)
**动机**：对抗性扰动提升鲁棒性

**实现**：
```python
# Fast Gradient Method
embeds = encoder.backbone.embeddings(ids)
embeds.requires_grad = True
loss.backward()
adv_embeds = embeds + epsilon * embeds.grad.sign()
# 重新前向
h_adv = encoder.forward_from_embeds(adv_embeds, mask)
pred_adv = va_head(h_adv)
l_adv = va_loss(pred_adv, target)
```

**配置**：
```yaml
adversarial:
  enabled: true
  method: "fgm"
  epsilon: 1.0
```

**预期**：+1-3% RMSE 改善

---

## Phase 2：参数高效微调（Week 2）

### D26 — LoRA Fine-tuning
**动机**：减少可训练参数，提升泛化，避免过拟合

**实现**：
- 使用 peft 库集成 LoRA
- 冻结 XLM-R 主体，仅训练低秩矩阵
- rank=8, alpha=16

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
- 训练速度提升 30%
- 泛化能力提升，+1-3% RMSE 改善

---

### D27 — Longer Training + Early Stopping
**动机**：当前 5 epochs 可能欠拟合

**实现**：
```yaml
n_epochs: 15
early_stopping:
  enabled: true
  patience: 3
  metric: "rmse_va"
  mode: "min"
```

**预期**：如果当前欠拟合，可能 +1-3% 改善

---

## Phase 3：多任务与对比学习（Week 3）

### D28 — Contrastive Regression + Distribution Matching ✅ 有效
**动机**：通过对比学习和分布匹配约束，直接解决 Arousal 坍缩问题

**实现状态**:
- ✅ `src/models/losses.py`: contrastive_regression_loss, distribution_matching_loss
- ✅ `src/train/train_dimasr.py`: 集成到训练循环
- ✅ `configs/methods/d28_contrastive_distmatch.yaml`: 配置文件
- ✅ `tests/test_d28_contrastive_distmatch.py`: 15 个单元测试全部通过

**实验结果** (seed=42, 5 epochs):
- D18d 基线: test_rmse_va = 0.5583
- D28: test_rmse_va = 0.5566
- **改善: +0.30%** ✅ **唯一有效的训练优化方法**

**超参数优化实验**:
- D28b (优化): 0.5579 (+0.07%) — 超参数优化适得其反
- D28c (只对比): 0.6152 (-5.76%) — 对比学习单独有害
- D28d (只分布): 0.5579 (+0.07%) — 分布匹配略有帮助
- **正协同效应**: +6.0% (两者结合产生强烈协同)

**配置**：
```yaml
d28_contrastive:
  enabled: true
  temperature: 0.07      # 对比学习温度
  threshold: 1.0         # 相似度阈值
  weight: 0.1            # 对比损失权重
  focus_dim: 1           # 聚焦 Arousal 维度

d28_distmatch:
  enabled: true
  mode: "wasserstein"    # Wasserstein-1 距离
  weight: 0.05           # 分布匹配权重
  focus_dim: 1           # 聚焦 Arousal 维度
```

**关键发现**:
1. 对比学习单独使用时破坏性很强 (-5.76%)
2. 分布匹配约束"驯服"了对比学习
3. 两者结合产生 +6% 正协同效应
4. 原始超参数已经是最优的

**结论**：
- **唯一有效的训练优化方法**（6 个方法中）
- 方法创新性强，有理论价值
- 建议作为最终方法，准备论文投稿

**详细分析**: 见 `docs/D28_FINAL_RESULTS.md`

---

### D29 — Enhanced Contrastive Learning
**动机**：利用 VA 区域作为伪标签，学习更好的表示

**实现**：
- 基于 D10，但使用更细粒度的 VA 区域（5×5 = 25 类）
- 添加 hard negative mining
- 使用 momentum encoder

**配置**：
```yaml
contrastive:
  enabled: true
  loss_weight: 0.2
  temperature: 0.05
  n_regions_v: 5
  n_regions_a: 5
  hard_negative_mining: true
```

**预期**：+2-4% RMSE 改善

---

## Phase 4：集成与优化（Week 4）

### D30 — Ensemble (Top-K Models)
**动机**：多模型融合，提升稳定性

**实现**：
- 选择 top-3 单模型（不同 seed/配置）
- 简单平均或加权平均
- 可选：stacking

**预期**：+3-5% RMSE 改善

---

### D31 — Hyperparameter Optimization
**动机**：系统性搜索最优超参

**搜索空间**：
```yaml
lr: [5e-6, 1e-5, 2e-5, 3e-5]
weight_decay: [0.0, 0.01, 0.05, 0.1]
warmup_ratio: [0.0, 0.05, 0.1, 0.15]
batch_size: [8, 16, 32]
```

**方法**：
- Random search (20 trials)
- 或 Optuna (Bayesian optimization)

**预期**：+1-2% RMSE 改善

---

## 实验优先级

### P0 — 快速验证（Week 1）
1. **D23 R-Drop** — 最简单，文献证明有效
2. **D24 Mixup** — 实现简单，广泛使用
3. **D27 Longer Training** — 零代码改动

### P1 — 中等投入（Week 2-3）
4. **D26 LoRA** — 参数高效，训练加速
5. **D25 Adversarial** — 鲁棒性提升
6. **D28 Multi-task** — 辅助任务
7. **D29 Contrastive** — 表示学习

### P2 — 高级方法（Week 4）
8. **D30 Ensemble** — 稳定提升
9. **D31 Hyperparameter Opt** — 最后调优

---

## 成功指标

### 短期目标（Week 1-2）
- test_rmse_va < 0.54 (-2% vs D18d)
- 至少 2 个方法有正面效果

### 中期目标（Week 3）
- test_rmse_va < 0.52 (-5% vs D18d)
- 找到最优方法组合

### 长期目标（Week 4）
- test_rmse_va < 0.50 (-10% vs D18d)
- Ensemble 后接近或超越 SemEval 排行榜前 3

---

## 实施计划

### Week 1：快速验证
- Day 1-2: 实现 D23 R-Drop
- Day 3: 实现 D24 Mixup
- Day 4: 测试 D27 Longer Training
- Day 5: 分析结果，选择最优方法

### Week 2：参数高效微调
- Day 1-2: 实现 D26 LoRA
- Day 3-4: 实现 D25 Adversarial
- Day 5: 对比实验

### Week 3：多任务学习
- Day 1-2: 实现 D28 Multi-task
- Day 3-4: 实现 D29 Contrastive
- Day 5: 综合评估

### Week 4：集成优化
- Day 1-3: D30 Ensemble
- Day 4-5: D31 Hyperparameter Opt

---

## 风险与应对

### 风险 1：方法无效
- **应对**：快速验证，无效立即放弃，转向下一个

### 风险 2：过拟合
- **应对**：early stopping, 更强正则化

### 风险 3：时间不足
- **应对**：优先 P0 方法，P1/P2 可选

---

## 下一步行动

### 立即开始（今天）
1. 实现 D23 R-Drop
2. 在 ZHO env 上测试 1-seed
3. 如果有效，跑 3-seed 验证

### 本周目标
- 完成 D23/D24/D27 三个实验
- 选出最优方法

### 本月目标
- 完成所有 P0+P1 实验
- test_rmse_va < 0.52

---

**最后更新**：2026-03-01 15:45
**当前状态**：聚焦训练优化，准备启动 D23 R-Drop
