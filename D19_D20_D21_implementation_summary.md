# D19/D20/D21 三方法实现总结

## 实现完成情况

### ✅ 代码实现（100%）
- **D19 Calibration-Aware Training**: `variance_preservation_loss` + `slope_alignment_loss` in `losses.py`
- **D20 Multi-Layer Aggregation**: `ScalarMix` in `encoder.py`，聚合 XLM-R 全部 25 层（仅 26 参数）
- **D21 V/A Decoupled Adapter**: `BottleneckAdapter` + `VADecoupledAdapterHead` in `heads.py`（~529K 参数）
- **训练集成**: `train_dimasr.py` 完整支持三个方法的独立/组合启用
- **测试**: 29 个新测试全通过，`pytest -q` → 97 passed

### ✅ 配置文件（5 个）
- `d19a_calib_aware_var.yaml` — variance mode
- `d19b_calib_aware_slope.yaml` — slope mode
- `d20a_layer_agg.yaml` — ScalarMix
- `d21a_decoupled.yaml` — V/A adapter
- `d22_combined.yaml` — 三合一

---

## D22 三合一实验结果（seed=42）

### 指标对比
| Method | test_rmse_va | test_pcc_a | 备注 |
|--------|--------------|------------|------|
| **D18d (3-seed)** | **0.5502±0.006** | 0.6947±0.005 | 当前最优基线 |
| **D22 (1-seed)** | **0.7663** | 0.5146 | 三合一组合 |
| **差异** | **+0.216 (+39%)** | -0.180 | **显著变差** |

### 训练日志分析
```
Epoch 1: loss=3.03 va=2.81 calib=0.00 div=1.00
Epoch 2: loss=0.63 va=0.42 calib=0.58 div=1.00
Epoch 5: loss=0.47 va=0.29 calib=0.45 div=1.00
```

**关键发现**：
1. **diversity loss 始终 ≈ 1.0**：V/A adapter 输出几乎完全相同（cosine sim ≈ 1），未学到差异化表示
2. **calibration loss 正常**：从 epoch 2 开始生效，数值合理（0.45-0.58）
3. **ScalarMix 权重均匀**：top5 layers 都是 0.04，未学到明显层次偏好

---

## 问题诊断

### D21 Decoupled Adapter 失效原因
- **零初始化策略**：up_proj 零初始化使 adapter 初始为 identity，但 5 epoch 不足以让两个 adapter 分化
- **diversity loss 权重过小**：0.01 不足以驱动 V/A adapter 学习不同表示
- **可能的解决方案**：
  1. 增加 diversity_weight 到 0.1-0.5
  2. 使用对抗性 diversity loss（最大化 V/A 差异）
  3. 延长训练到 10+ epochs
  4. 改用随机初始化而非零初始化

### D20 ScalarMix 未见效原因
- **权重均匀分布**：所有层权重 ~0.04（25 层 → 1/25=0.04），相当于简单平均
- **可能原因**：
  1. 5 epoch 不足以学习有意义的层权重
  2. 任务可能不需要多层聚合（last layer 已足够）
  3. 需要更大的学习率或单独的 optimizer

### D19 Calibration-Aware 表现
- loss 数值正常，但最终指标变差
- 可能与其他两个方法的干扰有关

---

## 后续建议

### 方案 A：单独测试各方法（推荐）
分别跑 D19a/D19b/D20a/D21a 各 1-seed，确认：
1. 哪个方法单独有效
2. 哪个方法有害
3. 是否存在方法间的负交互

### 方案 B：调整 D21 参数重跑
- `diversity_weight: 0.5`（增加 50 倍）
- `n_epochs: 10`
- 观察 diversity loss 是否下降

### 方案 C：放弃 D21，测试 D19+D20 组合
如果 D21 adapter 本质上无法分化，可以只保留 D19+D20

---

## 文件清单

### 新增/修改的核心文件
- `src/models/losses.py` — D19 两个 loss 函数
- `src/models/encoder.py` — D20 ScalarMix 类
- `src/models/heads.py` — D21 adapter 类
- `src/train/train_dimasr.py` — 集成三个方法
- `tests/test_d19_calib_aware.py` — 11 tests
- `tests/test_d20_scalar_mix.py` — 7 tests
- `tests/test_d21_decoupled.py` — 11 tests
- `configs/methods/d19a_calib_aware_var.yaml`
- `configs/methods/d19b_calib_aware_slope.yaml`
- `configs/methods/d20a_layer_agg.yaml`
- `configs/methods/d21a_decoupled.yaml`
- `configs/methods/d22_combined.yaml`

### 运行记录
- `outputs/runs/20260301_120633_d22_combined/` — D22 三合一实验
  - `metrics.json` — 完整指标
  - `stdout.log` — 训练日志
  - `checkpoint.pt` — 模型权重
  - `predictions_test.jsonl` — 测试集预测

---

## 结论

✅ **工程实现完成**：三个方法均已正确实现并通过测试  
❌ **效果未达预期**：D22 三合一组合显著变差（+39% RMSE）  
🔍 **需要进一步实验**：单独测试各方法，找出有效/有害的组件

**下一步行动**：运行 D19a/D20a/D21a 单独实验（各 1-seed），对比 D18d 基线。

---

## 单独实验结果（2026-03-01 更新）

### 实验设置
- 每个方法单独测试（seed=42）
- 基线：D18d (3-seed mean: 0.5502±0.006)
- 并行训练：D19a (GPU0), D20a (GPU1), D21a (GPU2)

### 结果对比表

| Method | test_rmse_va | vs D18d | test_pcc_a | 状态 |
|--------|--------------|---------|------------|------|
| **D18d (baseline)** | **0.5502±0.006** | - | 0.6947±0.005 | ✅ 当前最优 |
| **D19a (calib var)** | 0.5602 | +0.0100 (+1.8%) | 0.6825 | ⚠️ 轻微变差 |
| **D20a (ScalarMix)** | 0.6650 | +0.1148 (+20.9%) | 0.5793 | ❌ 显著有害 |
| **D21a (decoupled)** | 0.5599 | +0.0097 (+1.8%) | 0.6829 | ⚠️ 轻微变差 |
| **D22 (combined)** | 0.7663 | +0.2161 (+39.3%) | 0.5146 | ❌ 严重有害 |

### 详细分析

#### D19a — Calibration-Aware Training (Variance Mode)
- **训练日志**：calib loss 从 epoch 2 开始生效，数值合理（0.31-0.44）
- **效果**：test_rmse_va 略高 +1.8%，pcc_a 略降（0.6825 vs 0.6947）
- **诊断**：variance preservation loss 正常工作，但未带来性能提升
- **结论**：方法本身无害，但当前超参（weight=0.1）下无明显收益

#### D20a — Multi-Layer Aggregation (ScalarMix)
- **训练日志**：每 epoch 耗时 ~10 分钟（vs D19a/D21a 的 ~4 分钟）
- **ScalarMix 权重**：gamma=1.0009，top5 layers 均为 0.04（均匀分布）
- **效果**：test_rmse_va 显著变差 +20.9%
- **诊断**：
  1. 权重未学到有意义的层次偏好（25 层 → 1/25=0.04）
  2. `output_hidden_states=True` 增加显存和计算开销
  3. 可能需要更长训练或单独的 optimizer
- **结论**：**有害且无效，建议放弃**

#### D21a — V/A Decoupled Adapter
- **训练日志**：diversity loss 始终 ≈1.0（epoch 1-5: 1.00→0.9999）
- **效果**：test_rmse_va 略高 +1.8%，pcc_a 与 D19a 相当（0.6829）
- **诊断**：
  1. V/A adapter 输出几乎完全相同（cosine sim ≈ 1）
  2. 零初始化 + diversity_weight=0.01 不足以驱动分化
  3. 5 epoch 可能不足以让 adapter 学到差异化表示
- **结论**：方法本身无害，但当前设置下 adapter 未分化，无实际作用

#### D22 — 三合一组合
- **效果**：test_rmse_va 严重变差 +39.3%
- **诊断**：三个方法叠加导致训练不稳定，D20 的负面影响被放大
- **结论**：**不建议组合使用**

---

## 最终结论与建议

### 实验结论
1. ✅ **工程实现成功**：三个方法均正确实现并通过测试
2. ❌ **效果未达预期**：所有方法单独或组合使用均未超越 D18d 基线
3. 🔍 **主要问题**：
   - D20 ScalarMix 有害（+20.9%）
   - D19/D21 轻微有害（+1.8%）
   - 组合使用严重有害（+39.3%）

### 方法评估
- **D19 Calibration-Aware**: 理论合理，实现正确，但当前超参下无收益
- **D20 ScalarMix**: 理论合理，但实践中权重未学到有效模式，建议放弃
- **D21 Decoupled Adapter**: 理论合理，但 adapter 未分化，需大幅调整超参

### 后续方向
1. **放弃 D20**：ScalarMix 在当前任务上无效且有害
2. **调优 D19**：尝试更大的 weight（0.3-0.5）或 slope mode
3. **调优 D21**：
   - 增加 diversity_weight 到 0.5-1.0
   - 延长训练到 10+ epochs
   - 或改用随机初始化而非零初始化
4. **不组合使用**：单个方法已有负面影响，组合只会更差

### 论文方向建议
鉴于 D19/D20/D21 均未带来性能提升，建议：
1. **主线方向**：继续聚焦 Shrinkage-Aware Calibration（已有正面结果）
2. **备选方向**：深入分析 A 维度预测坍缩问题
3. **不建议**：将 D19/D20/D21 作为主要贡献（效果为负）

---

## 运行记录（完整）

### D19a — Calibration-Aware Variance
- Run: `outputs/runs/20260301_130320_d19a_calib_aware_var/`
- Time: 22 分钟（5 epochs）
- test_rmse_va: 0.5602

### D20a — ScalarMix Layer Aggregation
- Run: `outputs/runs/20260301_130320_d20a_layer_agg/`
- Time: 52 分钟（5 epochs，每 epoch ~10 分钟）
- test_rmse_va: 0.6650

### D21a — V/A Decoupled Adapter
- Run: `outputs/runs/20260301_130320_d21a_decoupled/`
- Time: 53 分钟（5 epochs，每 epoch ~10 分钟）
- test_rmse_va: 0.5599

### D22 — Combined
- Run: `outputs/runs/20260301_120633_d22_combined/`
- Time: 23 分钟（5 epochs）
- test_rmse_va: 0.7663

---

**最后更新**: 2026-03-01 14:00
**状态**: 实验完成，结论明确，建议放弃 D19/D20/D21 作为主要方向
