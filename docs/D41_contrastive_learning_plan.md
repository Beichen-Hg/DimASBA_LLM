# D41: Contrastive Learning for VA Regression

## 概述

D41 是一个基于对比学习的创新方案，专门针对 VA (Valence-Arousal) 回归中的 **arousal 方差坍缩问题**。该方案整合了 2021-2024 年间对比学习领域的最新研究成果，是首次将这些技术系统地应用于情感维度回归任务。

## 核心创新

### 1. 问题诊断

**Arousal 坍缩的本质:**
- 不是 loss 函数的问题（M3v3 的各种 loss 都失败了）
- 不是 head 架构的问题（D18d 的 dual MLP 已经很好）
- **根本原因**: 特征空间中不同 arousal 的样本没有被有效分离
- 模型学到的特征在 arousal 维度上缺乏区分度

**证据:**
- std_gap_a ~45% (预测方差远小于真实方差)
- 所有间接 loss 方法 (ordinal, ranking, variance penalty) 都无法解决
- 说明需要直接优化特征空间的几何结构

### 2. 解决方案

**对比学习的优势:**
- **直接优化特征空间** - 不依赖于 loss 函数的间接引导
- **强制特征分离** - 显式地拉近相似样本，推远不同样本
- **防止坍缩** - VICReg 等方法直接惩罚方差坍缩
- **理论保证** - 在图像、语音等领域已被证明有效

## 方法详解

### D41a: Soft Contrastive Loss (基础版)

**核心思想:**
- 使用高斯核计算连续相似度，而不是硬性的正负样本划分
- arousal 相近的样本在特征空间中应该接近
- arousal 差异大的样本应该远离

**数学表达:**

```
arousal_sim(i, j) = exp(-|a_i - a_j|^2 / (2σ^2))

L_contrastive = -log(Σ_pos exp(sim(i,j)/τ) / Σ_all exp(sim(i,k)/τ))
```

**关键参数:**
- `sigma`: 控制相似度敏感度
  - σ=0.3: 严格相似 (|Δa| < 0.3 才算相似)
  - σ=0.5: 中等相似 (推荐)
  - σ=0.8: 宽松相似
- `temperature`: 对比学习温度 (default: 0.07)
- `weight`: 辅助任务权重 (0.1-0.2)

**文献依据:**
- "Similarity contrastive estimation for image and video soft contrastive self-supervised learning" (2023)
- 证明了软相似度比硬划分更适合连续目标

**实验配置:**
```yaml
contrastive_loss:
  enabled: true
  type: soft_contrastive
  weight: 0.1  # or 0.2
  temperature: 0.07
  sigma: 0.5  # or 0.3, 0.8
  use_hard_negatives: true
  hard_neg_threshold: 1.0
```

### D41b: Ranking-Enhanced Contrastive Loss (进阶版)

**核心思想:**
- 在对比学习基础上添加 ranking 约束
- 如果 arousal[i] > arousal[j]，则 feature[i] 应该更接近高 arousal 锚点

**数学表达:**

```
L_ranking = Σ max(0, margin + sim(j,k) - sim(i,k))
  where arousal[i] > arousal[j] and arousal[k] > arousal[i]

L_total = L_contrastive + λ_rank * L_ranking
```

**优势:**
- 显式建模 arousal 的序关系
- 比纯对比学习提供更强的监督信号

**文献依据:**
- "Ranking Enhanced Supervised Contrastive Learning for Regression" (2024)
- 首次将 ranking 约束引入对比学习回归

**实验配置:**
```yaml
contrastive_loss:
  enabled: true
  type: ranking_enhanced
  weight: 0.15  # or 0.25
  temperature: 0.07
  margin: 0.2
  ranking_weight: 0.3  # or 0.5
```

### D41c: VICReg Variance Regularization (最直接)

**核心思想:**
- 直接惩罚特征方差的坍缩
- 三个正则化项:
  1. **Variance**: 强制每个特征维度的 std >= 1
  2. **Invariance**: 相似 arousal → 相似特征
  3. **Covariance**: 去相关，防止维度坍缩

**数学表达:**

```
L_var = mean(relu(1 - std(features, dim=0)))  # 惩罚 std < 1

L_cov = (Σ_i≠j cov[i,j]^2) / D  # 惩罚非对角协方差

L_inv = Σ arousal_sim(i,j) * ||feat_i - feat_j||_2

L_total = λ_var * L_var + λ_cov * L_cov + λ_inv * L_inv
```

**优势:**
- **最直接** - 直接针对方差坍缩问题
- **理论最强** - VICReg 在 ImageNet 上达到 SOTA
- **可解释** - 每个 loss 项都有明确的物理意义

**文献依据:**
- "VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning" (Bardes et al., ICLR 2022)
- "Variance-Covariance Regularization Improves Representation Learning" (2023)

**实验配置:**
```yaml
contrastive_loss:
  enabled: true
  type: vicreg
  weight: 0.2  # or 0.3
  lambda_var: 1.0  # or 2.0 (更强的方差惩罚)
  lambda_cov: 0.04
  lambda_inv: 1.0
  sigma: 0.5
```

### D41d: Multi-Scale Contrastive Loss (多尺度)

**核心思想:**
- 使用多个 sigma 值捕捉不同尺度的相似度
- 小 sigma: 严格相似 (局部结构)
- 大 sigma: 宽松相似 (全局结构)

**数学表达:**

```
L_total = Σ_s w_s * L_contrastive(sigma=σ_s)
  where σ_s ∈ {0.3, 0.5, 0.8}, w_s ∈ {0.3, 0.5, 0.2}
```

**优势:**
- 捕捉多尺度结构
- 对 sigma 选择不敏感

**文献依据:**
- "A Contrastive Learning Strategy for Speech Emotion Recognition" (2024)
- 在语音情感识别中使用多尺度时间窗口

**实验配置:**
```yaml
contrastive_loss:
  enabled: true
  type: multiscale
  weight: 0.15  # or 0.25
  temperature: 0.07
  sigmas: [0.3, 0.5, 0.8]
  scale_weights: [0.3, 0.5, 0.2]
```

### D41e: Hybrid (Contrastive + VICReg) - 最强组合

**核心思想:**
- 结合对比学习和 VICReg 的优势
- 对比学习: 学习判别性特征
- VICReg: 防止方差坍缩

**数学表达:**

```
L_total = w_c * L_contrastive + w_v * L_vicreg
```

**优势:**
- **最强组合** - 同时获得两种方法的优势
- **互补性** - 对比学习关注相对关系，VICReg 关注绝对方差

**实验配置:**
```yaml
contrastive_loss:
  enabled: true
  type: hybrid
  weight: 0.2  # or 0.3 (总权重)
  temperature: 0.07
  sigma: 0.5
  lambda_var: 1.0
  lambda_cov: 0.04
  lambda_inv: 1.0
  contrastive_weight: 0.5  # 对比学习权重
  vicreg_weight: 0.5  # VICReg 权重
```

## 实验设计

### 实验矩阵

| 方法 | 变体数 | jpn_hotel | eng_env | 总计 |
|------|--------|-----------|---------|------|
| D41a (Soft Contrastive) | 6 | 6 | 6 | 12 |
| D41b (Ranking-Enhanced) | 4 | 4 | 4 | 8 |
| D41c (VICReg) | 4 | 4 | 4 | 8 |
| D41d (Multi-Scale) | 2 | 2 | 2 | 4 |
| D41e (Hybrid) | 8 | 8 | 8 | 16 |
| **总计** | **24** | **24** | **24** | **48** |

### 推荐优先级

**Phase 1: 快速验证 (4 个实验, ~20 小时)**
1. **D41c (VICReg)** - jpn_hotel, lambda_var=1.0, weight=0.2
2. **D41c (VICReg)** - eng_env, lambda_var=1.0, weight=0.2
3. **D41e (Hybrid)** - jpn_hotel, c_w=0.5, v_w=0.5, total_w=0.2
4. **D41e (Hybrid)** - eng_env, c_w=0.5, v_w=0.5, total_w=0.2

**理由:**
- D41c 最直接，理论最强
- D41e 最强组合，预期效果最好
- 如果这 4 个都失败，说明对比学习方向不可行

**Phase 2: 全面扫描 (如果 Phase 1 成功)**
- 运行所有 48 个实验
- 找到最优超参数组合

### 预期结果

**成功标准:**
- jpn_hotel: dev RMSE < 0.88 (vs baseline 0.8933)
- eng_env: dev RMSE < 1.70 (vs baseline 1.7360)
- std_gap_a < 40% (vs 当前 ~45%)

**最有希望的方法:**
1. **D41c (VICReg)** - 直接针对方差坍缩
2. **D41e (Hybrid)** - 最强组合
3. **D41b (Ranking-Enhanced)** - 额外的 ranking 监督

## 创新性分析

### 学术创新

1. **首次将对比学习应用于 VA 回归**
   - 现有研究主要关注分类任务
   - 我们的软对比学习适配了连续目标

2. **首次将 VICReg 应用于情感计算**
   - VICReg 原本用于自监督学习
   - 我们将其改造为监督回归任务

3. **创新的 arousal-aware 相似度度量**
   - 使用高斯核建模连续相似度
   - 比硬性正负样本划分更合理

### 工程创新

1. **模块化设计**
   - 所有 loss 函数独立实现
   - 易于组合和扩展

2. **完整的实验框架**
   - 自动生成 48 个实验配置
   - 系统化的超参数搜索

## 与现有方法的对比

| 方法 | 类型 | 是否直接优化特征空间 | 理论支持 | 实现复杂度 |
|------|------|---------------------|----------|-----------|
| M3v3 (Ordinal) | 间接 loss | ❌ | 中等 | 低 |
| D39 (Polarity Aux) | 辅助任务 | ❌ | 弱 | 低 |
| D40 (VA Region) | 辅助任务 | 部分 | 中等 | 中 |
| **D41a (Soft Contrastive)** | **对比学习** | **✓** | **强** | **中** |
| **D41c (VICReg)** | **方差正则化** | **✓** | **很强** | **中** |
| **D41e (Hybrid)** | **组合方法** | **✓** | **很强** | **中** |

## 文献支持

### 核心论文

1. **VICReg (ICLR 2022)**
   - Bardes, A., Ponce, J., & LeCun, Y.
   - "VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning"
   - 证明了方差正则化的有效性

2. **Soft Contrastive Learning (2023)**
   - "Similarity contrastive estimation for image and video soft contrastive self-supervised learning"
   - 提出了软相似度度量

3. **Ranking-Enhanced SCL (2024)**
   - "Ranking Enhanced Supervised Contrastive Learning for Regression"
   - 首次将 ranking 引入对比学习回归

4. **Speech Emotion Recognition (2024)**
   - "A Contrastive Learning Strategy for Speech Emotion Recognition"
   - 在情感识别中应用对比学习

### 相关研究

- TractoSCR (2024): 监督对比回归框架
- Continuous Contrastive Learning (2023): 长尾半监督识别
- Variance-Covariance Regularization (2023): 改进表示学习

## 实现细节

### 代码结构

```
src/models/
├── contrastive_losses.py  # 新增: 所有对比学习 loss 函数
├── losses.py              # 现有: 基础 loss 函数
└── heads.py               # 现有: 模型 head

src/train/
└── train_small_llm_va.py  # 需要修改: 集成对比学习 loss

scripts/experiments/d41_contrastive/
├── generate_d41_configs.py  # 配置生成脚本
└── *.yaml                   # 48 个实验配置
```

### 集成到训练循环

需要在 `train_small_llm_va.py` 中添加:

```python
# 1. 提取特征 (在 head 之前)
features = model.get_features(input_ids, attention_mask)  # [B, D]

# 2. 计算对比学习 loss
if cfg.get("contrastive_loss", {}).get("enabled", False):
    cl_cfg = cfg["contrastive_loss"]
    cl_type = cl_cfg["type"]

    if cl_type == "soft_contrastive":
        cl_loss = soft_contrastive_loss_arousal(
            features, arousal_targets,
            temperature=cl_cfg["temperature"],
            sigma=cl_cfg["sigma"],
        )
    elif cl_type == "vicreg":
        cl_loss = vicreg_arousal_loss(
            features, arousal_targets,
            lambda_var=cl_cfg["lambda_var"],
            lambda_cov=cl_cfg["lambda_cov"],
            lambda_inv=cl_cfg["lambda_inv"],
        )
    elif cl_type == "hybrid":
        cl_loss = hybrid_contrastive_vicreg_loss(
            features, arousal_targets,
            **cl_cfg
        )

    total_loss = total_loss + cl_cfg["weight"] * cl_loss
```

### 特征提取

需要在模型中添加 `get_features()` 方法:

```python
def get_features(self, input_ids, attention_mask):
    """Extract features before the regression head."""
    # 1. LLM backbone
    hidden = self.backbone(input_ids, attention_mask)

    # 2. Pooling
    features = self.pooling(hidden, attention_mask)

    # 3. Optional projection (before head)
    if hasattr(self, "feature_proj"):
        features = self.feature_proj(features)

    return features
```

## 下一步行动

### 立即行动 (如果 D40 失败)

1. **实现特征提取接口** (~1 小时)
   - 在模型中添加 `get_features()` 方法
   - 测试特征维度和形状

2. **集成对比学习 loss** (~2 小时)
   - 修改 `train_small_llm_va.py`
   - 添加 loss 计算和日志记录

3. **运行 Phase 1 实验** (~20 小时)
   - 4 个实验: D41c × 2 + D41e × 2
   - 验证方法可行性

4. **分析结果** (~2 小时)
   - 检查 std_gap_a 是否改善
   - 可视化特征空间分布

### 如果 Phase 1 成功

1. **运行 Phase 2 全面扫描** (~5-7 天)
   - 48 个实验
   - 找到最优超参数

2. **消融实验** (~2-3 天)
   - 分析每个 loss 项的贡献
   - 理解为什么有效

3. **撰写论文** (~1-2 周)
   - 强调创新性: 首次将对比学习应用于 VA 回归
   - 理论分析: 为什么对比学习能解决方差坍缩
   - 实验验证: 在两个数据集上的改善

## 风险评估

### 可能失败的原因

1. **特征空间已经足够好**
   - 问题不在特征，而在 head 或 loss
   - 缓解: 可视化特征空间，验证假设

2. **对比学习需要更多数据**
   - jpn_hotel 只有 2846 样本
   - 缓解: 使用辅助数据增强

3. **超参数敏感**
   - sigma, temperature, weight 需要仔细调整
   - 缓解: 系统化的超参数搜索

### 备选方案

如果 D41 全面失败:

1. **Mixture Density Network (MDN)**
   - 预测分布而不是点估计
   - 理论更强，但实现更复杂

2. **Quantile Regression**
   - 预测多个分位数
   - 简单有效

3. **Adversarial Training**
   - 使用 discriminator 检测方差坍缩
   - 训练不稳定

## 总结

D41 是一个基于对比学习的系统化方案，整合了 2021-2024 年间的最新研究成果。它直接针对 arousal 方差坍缩的根本原因 - 特征空间缺乏区分度，通过显式优化特征几何结构来解决问题。

**核心优势:**
- ✓ 理论支持强 (VICReg, Soft Contrastive Learning)
- ✓ 直接针对问题根源 (特征空间优化)
- ✓ 创新性高 (首次应用于 VA 回归)
- ✓ 实现复杂度适中 (~200 行代码)

**推荐策略:**
1. 等待 D40 sweep 完成 (明天上午)
2. 如果 D40 效果不佳,立即启动 D41 Phase 1 (4 个实验)
3. 优先测试 D41c (VICReg) 和 D41e (Hybrid)
4. 如果成功,这将是论文的核心创新点

**预期影响:**
- 如果成功,可以发表在 ACL/EMNLP/NAACL 等顶会
- 创新点: 首次系统地将对比学习应用于情感维度回归
- 理论贡献: 证明方差坍缩是特征空间问题,而非 loss 函数问题
