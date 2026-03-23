# 研究计划：VA 回归中的预测坍缩与 Shrinkage-Aware Calibration

**目标会议**：ACL/EMNLP 2026  
**论文类型**：Long Paper (8 pages)  
**预计完成时间**：4 周（2026-03-01 至 2026-03-29）

---

## 核心研究问题

**为什么深度学习模型在 VA 回归任务中会系统性地产生坍缩预测（shrinkage prediction）？**

### 现象描述
- **A 维度坍缩严重**：预测 std 仅为 gold 的 44%（raw），校准后更严重（43%）
- **V 维度相对健康**：预测 std 为 gold 的 86%（raw），校准后 88%
- **校准加剧坍缩**：OLS 校准的 slope < 1 进一步压缩分布

### 研究假设
1. **标注噪声假设**：VA 标注主观性强，模型学习保守策略以最小化 MSE
2. **Loss 设计假设**：MSE loss 对极端预测惩罚过重，导致回归均值
3. **校准副作用假设**：传统 OLS 校准假设预测无偏，但实际预测已坍缩

---

## 主要贡献

### 1. 理论贡献
- **首次系统性分析** VA 回归中的预测坍缩现象
- **多数据集验证**：在 19 个数据集（6 语言 × 3 领域）上验证普遍性
- **理论解释**：从 loss landscape、gradient flow、标注噪声三个角度分析根因

### 2. 方法贡献
- **Shrinkage-Aware Calibration**：考虑预测坍缩的校准方法
  - Ridge-to-Identity Calibrator：在 OLS 和 identity 之间插值
  - Reliability-Gated Calibration：基于预测可靠性自适应调整校准强度
- **对比多种缓解方法**：ordinal regression、distribution matching、uncertainty modeling

### 3. 实验贡献
- **大规模验证**：19 个数据集 × 3 种方法 × 3 seeds = 171 个实验
- **消融实验**：分析各组件的贡献
- **泛化性验证**：在其他回归任务（age prediction）上验证

---

## 实验设计

### Phase 1：问题验证与分析（Week 1）

#### 1.1 多数据集坍缩现象验证
**目标**：证明坍缩是普遍现象，不是个例

**数据集**：
- Track A: 6 语言 × 3 领域 = 18 个数据集
  - 语言：eng, zho, jpn, rus, ukr, deu
  - 领域：finance, restaurant, laptop
- Track B: zho × environmental_protection = 1 个数据集

**指标**：
- `std_ratio_raw = std(pred_raw) / std(gold)`
- `std_ratio_cal = std(pred_cal) / std(gold)`
- 分别计算 V 和 A 维度

**预期结果**：
- A 维度 std_ratio < 0.6（坍缩严重）
- V 维度 std_ratio > 0.8（相对健康）
- 校准后 std_ratio 进一步下降

---

#### 1.2 理论分析：为什么坍缩？

**1.2.1 Loss Landscape 可视化**
- 方法：在 (pred_v, pred_a) 平面上绘制 loss 等高线
- 观察：loss 在均值附近是否有"盆地"（basin）
- 工具：matplotlib 3D surface plot

**1.2.2 Gradient Flow 分析**
- 方法：记录训练过程中预测分布的变化
- 观察：预测是否逐渐向均值收缩
- 指标：每个 epoch 的 std_ratio

**1.2.3 标注噪声影响分析**
- 方法：人工添加不同程度的高斯噪声到标注
- 观察：噪声如何影响坍缩程度
- 实验：noise_std = [0.0, 0.5, 1.0, 1.5, 2.0]

---

### Phase 2：方法提出与验证（Week 2-3）

#### 2.1 Shrinkage-Aware Calibration

**2.1.1 Ridge-to-Identity Calibrator**
```python
# 已实现在 src/train/calibration.py
class RidgeToIdentityCalibrator:
    def __init__(self, lambda_ridge=20.0):
        self.lambda_ridge = lambda_ridge
    
    def fit(self, pred, target):
        # OLS: pred_cal = slope * pred + intercept
        slope_ols, intercept_ols = fit_ols(pred, target)
        
        # Ridge: 向 identity (slope=1, intercept=0) 收缩
        slope = (slope_ols + lambda_ridge) / (1 + lambda_ridge)
        intercept = intercept_ols / (1 + lambda_ridge)
        
        return slope, intercept
```

**超参搜索**：
- lambda_ridge = [0, 5, 10, 20, 50, 100]
- 在 dev 上选择最优 lambda

---

**2.1.2 Reliability-Gated Calibration**
```python
# 已实现
class ReliabilityGatedCalibrator:
    def fit(self, pred, target):
        # 计算预测可靠性（r²）
        r2 = compute_r2(pred, target)
        
        # 基于 James-Stein 估计器计算收缩强度
        lambda_adaptive = SS_x * (1 - r2) / r2
        
        # 自适应校准
        slope = (slope_ols + lambda_adaptive) / (1 + lambda_adaptive)
        intercept = intercept_ols / (1 + lambda_adaptive)
        
        return slope, intercept
```

**优势**：
- 高可靠性预测（r² 高）→ 弱收缩（接近 OLS）
- 低可靠性预测（r² 低）→ 强收缩（接近 identity）

---

#### 2.2 对比方法

**2.2.1 Ordinal Regression（D18 已实现）**
- 将 A 维度离散化为 K 个区间
- 使用 ordinal classification loss
- 优势：显式建模 A 的顺序关系

**2.2.2 Distribution Matching（新实现）**
- 添加 MMD loss：`L = L_mse + alpha * MMD(pred, target)`
- 显式匹配预测分布和真实分布
- 使用 RBF kernel

**2.2.3 Uncertainty Modeling（已实现）**
- 预测 (mu, sigma)，使用 Gaussian NLL loss
- 高 uncertainty 样本降低权重
- 优势：显式建模标注噪声

---

### Phase 3：大规模实验（Week 3）

#### 3.1 主实验：19 数据集 × 3 方法

**基线方法**：
1. Vanilla (MSE + OLS calibration)
2. Ordinal Regression (D18)
3. Distribution Matching (MMD)

**提出方法**：
4. Ridge-to-Identity (lambda=20)
5. Reliability-Gated

**评估指标**：
- RMSE (主指标)
- PCC (相关系数)
- std_ratio (坍缩程度)

**实验设置**：
- 每个方法 3 seeds
- 总计：19 × 5 × 3 = 285 个实验

---

#### 3.2 消融实验

**3.2.1 Lambda 敏感性分析**
- lambda_ridge = [0, 5, 10, 20, 50, 100]
- 在 3 个代表性数据集上测试
- 绘制 RMSE vs lambda 曲线

**3.2.2 校准方法对比**
- OLS (baseline)
- Mean Shift (intercept only)
- Constrained OLS (slope ∈ [0.8, 1.2])
- Ridge-to-Identity (ours)
- Reliability-Gated (ours)

**3.2.3 V vs A 维度分析**
- 分别报告 V 和 A 的 std_ratio
- 分析为什么 A 更容易坍缩

---

### Phase 4：论文撰写（Week 4）

#### 4.1 论文结构

**1. Introduction (1 page)**
- 动机：VA 回归在情感分析中的重要性
- 问题：预测坍缩现象及其危害
- 贡献：理论分析 + Shrinkage-Aware Calibration

**2. Related Work (0.5 page)**
- VA 回归方法
- 校准方法（temperature scaling, Platt scaling, isotonic regression）
- 回归中的坍缩问题（age prediction, rating prediction）

**3. Problem Analysis (1.5 pages)**
- 3.1 坍缩现象的多数据集验证
- 3.2 理论分析：loss landscape / gradient flow / label noise
- 3.3 传统校准的局限

**4. Method (1.5 pages)**
- 4.1 Ridge-to-Identity Calibrator
- 4.2 Reliability-Gated Calibration
- 4.3 理论保证（bias-variance trade-off）

**5. Experiments (2.5 pages)**
- 5.1 实验设置（19 数据集）
- 5.2 主实验结果（表格 + 图表）
- 5.3 消融实验
- 5.4 案例分析

**6. Conclusion (0.5 page)**
- 总结贡献
- 未来工作

---

## 预期结果

### 短期目标（Week 1-2）
- ✅ 在 19 个数据集上验证坍缩现象
- ✅ 完成理论分析（loss landscape / gradient flow）
- ✅ 实现并验证 Shrinkage-Aware Calibration

### 中期目标（Week 3）
- ✅ 完成 285 个实验
- ✅ Ridge-to-Identity 在多数数据集上优于 OLS
- ✅ 平均 std_ratio 提升 5-10%

### 长期目标（Week 4）
- ✅ 完成论文初稿
- ✅ 准备投稿 ACL/EMNLP 2026
- ✅ 代码和数据开源

---

## 风险与应对

### 风险 1：方法无效
- **表现**：Ridge-to-Identity 无法改善 std_ratio
- **应对**：
  1. 调整 lambda 范围
  2. 尝试其他收缩策略（exponential / adaptive）
  3. 如果仍无效，转向纯分析论文（问题分析 + 负面结果）

### 风险 2：实验量过大
- **表现**：285 个实验耗时过长
- **应对**：
  1. 优先完成 5 个代表性数据集
  2. 使用 GPU 并行加速
  3. 减少 seeds 到 1（快速验证）

### 风险 3：理论分析不足
- **表现**：Reviewer 要求更深入的理论解释
- **应对**：
  1. 添加数学推导（bias-variance decomposition）
  2. 引用相关理论（James-Stein estimator）
  3. 补充仿真实验（synthetic data）

---

## 下一步行动

### 立即开始（Day 1-2）
1. **准备数据**：下载并整理 19 个数据集
2. **实现脚本**：批量运行实验的脚本
3. **基线实验**：在 5 个代表性数据集上跑 Vanilla baseline

### 本周目标（Week 1）
- 完成 Phase 1：问题验证与分析
- 生成坍缩现象的可视化图表
- 完成理论分析的初步结论

### 本月目标（Week 1-4）
- 完成全部实验
- 完成论文初稿
- 准备投稿材料

---

**最后更新**：2026-03-01 15:00  
**当前状态**：研究计划已制定，准备启动 Phase 1
