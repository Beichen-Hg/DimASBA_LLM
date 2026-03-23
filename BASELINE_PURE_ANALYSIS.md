# Regressor Baseline (Ours) 结果分析报告

**日期**: 2026-03-17
**模型**: Qwen3-8B-Base + LoRA
**方法**: Unified regressor baseline (ours)
**命名约定**: 文中展示名统一使用 `Regressor baseline (ours)`；内部配置名、run 目录名和评估目录名仍沿用 `baseline_pure`
**Official-aligned baseline runlist**: `scripts/experiments/qwen3_w123_main_table/official_aligned/RUNLIST.md`

---

## 1. 实验结果总览

### 1.1 8 个数据集性能

| Dataset | Lang | Domain | RMSE_VA | RMSE_V | RMSE_A | PCC_V | PCC_A | std_gap_a |
|---------|------|--------|---------|--------|--------|-------|-------|-----------|
| deu_politics | deu | politics | 1.3498 | 0.9216 | 0.9862 | 0.8685 | 0.5457 | 0.3167 |
| eng_env | eng | environmental_protection | 1.7957 | 1.4684 | 1.0337 | 0.7127 | 0.4035 | 0.2546 |
| eng_laptop | eng | laptop | 1.0532 | 0.7503 | 0.7392 | 0.9098 | 0.5470 | 0.2556 |
| eng_restaurant | eng | restaurant | 0.9677 | 0.6532 | 0.7140 | 0.9197 | 0.6356 | 0.0080 |
| jpn_hotel | jpn | hotel | 0.9096 | 0.6333 | 0.6528 | 0.9261 | 0.6287 | 0.4045 |
| ukr_restaurant | ukr | restaurant | 1.1586 | 0.5471 | 1.0213 | 0.9473 | 0.5126 | 0.2864 |
| zho_restaurant | zho | restaurant | 0.7512 | 0.5879 | 0.4676 | 0.8685 | 0.7239 | 0.2126 |
| zho_laptop | zho | laptop | 0.7253 | 0.5536 | 0.4686 | 0.8822 | 0.7232 | 0.1427 |

### 1.2 统计摘要

- **平均 RMSE_VA**: 1.0889
- **平均 PCC_A**: 0.5900
- **平均 std_gap_a**: 0.2351

### 1.3 Prompt Baseline（Key3 测试集）

| Method | Test set | n | Coverage | RMSE_VA | RMSE_V | RMSE_A | PCC_V | PCC_A |
|---------|----------|---|----------|---------|--------|--------|-------|-------|
| Prompt baseline | jpn_hotel | 1092 | 1.0 | 0.9433 | 0.7305 | 0.5968 | 0.9334 | 0.7548 |
| Prompt baseline | eng_restaurant | 1504 | 1.0 | 1.0785 | 0.8164 | 0.7048 | 0.9484 | 0.6996 |
| Prompt baseline | zho_laptop | 1673 | 1.0 | 0.6421 | 0.5568 | 0.3198 | 0.9289 | 0.9014 |

**唯一引用源（source of truth）**:
- `outputs/prompt_baselines_qwen3_8b/jpn_hotel/qwen3_8b_base_test_report.md`
- `outputs/prompt_baselines_qwen3_8b/eng_restaurant/qwen3_8b_base_test_report.md`
- `outputs/prompt_baselines_qwen3_8b/zho_laptop/qwen3_8b_base_test_report.md`

**注意**:
- 不要引用 `outputs/prompt_baselines_qwen3_8b/*/test_metrics.json`，这些文件与正式 report 冲突，属于 stale/脏指标源。

### 1.4 Official-aligned baseline（已完成）

| Method | Test set | n | RMSE_VA | RMSE_V | RMSE_A | PCC_V | PCC_A | std_gap_a |
|---------|----------|---|---------|--------|--------|-------|-------|-----------|
| Official-aligned baseline | jpn_hotel | 1092 | 0.6846 | 0.5377 | 0.4239 | 0.9267 | 0.6615 | 0.1845 |
| Official-aligned baseline | eng_restaurant | 1504 | 1.3244 | 1.0312 | 0.8310 | 0.8766 | 0.6169 | 0.0697 |
| Official-aligned baseline | zho_laptop | 1673 | 0.6891 | 0.4865 | 0.4881 | 0.9049 | 0.6989 | 0.1036 |

**当前状态**:
- `jpn_hotel` 已完成 `test eval`
- `eng_restaurant` 已完成 `test eval`
- `zho_laptop` 已完成 `test eval`

**唯一引用源（source of truth）**:
- `outputs/evals/official_aligned_baseline/jpn_hotel/summary.json`
- `outputs/evals/official_aligned_baseline/jpn_hotel/jpn_hotel/metrics_test.json`
- `outputs/evals/official_aligned_baseline/eng_restaurant/summary.json`
- `outputs/evals/official_aligned_baseline/eng_restaurant/eng_restaurant/metrics_test.json`
- `outputs/evals/official_aligned_baseline/zho_laptop/summary.json`
- `outputs/evals/official_aligned_baseline/zho_laptop/zho_laptop/metrics_test.json`

### 1.5 Main Table 最终 Test 结果（已完成）

| Method | Test set | n | Coverage | RMSE_VA | RMSE_V | RMSE_A | PCC_V | PCC_A |
|---------|----------|---|----------|---------|--------|--------|-------|-------|
| Regressor baseline (ours) | jpn_hotel | 1092 | 1.0 | 0.6126 | 0.4894 | 0.3684 | 0.9399 | 0.7660 |
| Regressor baseline (ours) | eng_restaurant | 1504 | 1.0 | 1.2997 | 0.9800 | 0.8536 | 0.8886 | 0.6158 |
| Regressor baseline (ours) | zho_laptop | 1673 | 1.0 | 0.6384 | 0.4478 | 0.4550 | 0.9194 | 0.7403 |
| +W1 | jpn_hotel | 1092 | 1.0 | 0.6383 | 0.5153 | 0.3767 | 0.9331 | 0.7502 |
| +W1 | eng_restaurant | 1504 | 1.0 | 1.3340 | 1.0527 | 0.8193 | 0.8623 | 0.5813 |
| +W1 | zho_laptop | 1673 | 1.0 | 0.6700 | 0.4770 | 0.4706 | 0.9081 | 0.7156 |
| +W1+W2 | jpn_hotel | 1092 | 1.0 | 0.5689 | 0.4413 | 0.3590 | 0.9515 | 0.7807 |
| +W1+W2 | eng_restaurant | 1504 | 1.0 | 1.2600 | 0.9393 | 0.8397 | 0.8936 | 0.6155 |
| +W1+W2 | zho_laptop | 1673 | 1.0 | 0.6394 | 0.4521 | 0.4521 | 0.9178 | 0.7397 |
| +W1+W2+W3 | jpn_hotel | 1092 | 1.0 | 0.5673 | 0.4398 | 0.3584 | 0.9518 | 0.7859 |
| +W1+W2+W3 | eng_restaurant | 1504 | 1.0 | 1.2659 | 0.9427 | 0.8449 | 0.8927 | 0.6158 |
| +W1+W2+W3 | zho_laptop | 1673 | 1.0 | 0.6446 | 0.4524 | 0.4592 | 0.9177 | 0.7384 |

**唯一引用源（source of truth）**:
- `outputs/evals/qwen3_w123_main_table/baseline_pure/summary.json`
- `outputs/evals/qwen3_w123_main_table/w1_direct/summary.json`
- `outputs/evals/qwen3_w123_main_table/w1_w2/summary.json`
- `outputs/evals/qwen3_w123_main_table/w1_w2_w3_ordinal/summary.json`

**逐目标回填路径**:
- `outputs/evals/qwen3_w123_main_table/<method>/<target>/metrics_test.json`
- 其中 `<method>` 对应 `baseline_pure / w1_direct / w1_w2 / w1_w2_w3_ordinal`
- 其中 `<target>` 对应 `jpn_hotel / eng_restaurant / zho_laptop`

**补充说明**:
- `+W1+W2+W3` 当前采用 small-batch-compatible 的 `W3-ordinal` rerun 结果，唯一引用源为 `outputs/evals/qwen3_w123_main_table/w1_w2_w3_ordinal/summary.json`。

### 1.6 Key3 A-Collapse 对比（当前主表口径）

<!-- A_COLLAPSE_TABLE_START -->
说明:
- `std_ratio_pred/test = pred_std_a / true_std_a`
- `< 1` 表示 A 方差收缩，`> 1` 表示 A 方差放大
- `bias@[4,5)` / `bias@[7,8)` 等表示该 A-bin 内的平均 `pred_a - true_a`
- 正值表示该 bin 被系统性上拉，负值表示该 bin 被系统性下压

| Target | Collapse metric | Baseline pure | +W1 | +W1+W2 | +W1+W2+W3 |
|---------|-----------------|---------------|-----|---------|------------|
| jpn_hotel | std_ratio_pred/test | 0.8655 | 0.8311 | 0.8866 | 0.8866 |
| jpn_hotel | bias@[4,5) | +1.3300 | +1.3100 | +1.3250 | +1.3250 |
| jpn_hotel | bias@[7,8) | -0.2499 | -0.2695 | -0.2189 | -0.2189 |
| jpn_hotel | bias@[8,9] | -1.1600 | -1.2200 | -0.7600 | -0.7600 |
| eng_restaurant | std_ratio_pred/test | 1.2150 | 1.1622 | 1.2326 | 1.2326 |
| eng_restaurant | bias@[3,4) | +1.7980 | +2.1720 | +1.7780 | +1.7780 |
| eng_restaurant | bias@[4,5) | +0.9117 | +1.0846 | +0.8792 | +0.8792 |
| eng_restaurant | bias@[8,9] | -0.6049 | -0.5663 | -0.5736 | -0.5736 |
| zho_laptop | std_ratio_pred/test | 0.8441 | 0.8055 | 0.8112 | 0.8112 |
| zho_laptop | bias@[4,5) | +0.4975 | +0.5487 | +0.5625 | +0.5625 |
| zho_laptop | bias@[7,8) | -0.5354 | -0.5782 | -0.5428 | -0.5428 |

**当前结论**:
- `jpn_hotel`: `+W1` 比 baseline 更塌，`+W1+W2` 有所缓解，尤其高 A 极值下压从 `-1.2200` 回到 `-0.7600`
- `eng_restaurant`: 三种方法都不是简单的“方差坍缩”，而是低 A 被上拉、高 A 被下压的极值回归问题
- `zho_laptop`: `+W1` 和 `+W1+W2` 目前都没有缓解 A-collapse，低 A / 高 A 两端 bias 都略恶化

**A-collapse 唯一引用源（source of truth）**:
- `outputs/analysis/a_collapse/baseline_pure_key3/summary.json`
- `outputs/analysis/a_collapse/w1_direct_key3/summary.json`
- `outputs/analysis/a_collapse/w1_w2_key3/summary.json`
- `outputs/analysis/a_collapse/w1_w2_w3_ordinal_key3/summary.json`（待生成后用 `W3-ordinal` 结果重算最后一列）
<!-- A_COLLAPSE_TABLE_END -->

---

## 2. 与官方 Benchmark 对比

### 2.1 Track A 数据集对比（当前主表 Key3 口径）

| Dataset | Regressor baseline (ours, Qwen3-8B) | GPT-OSS 120B (官方最优) | 差距 | 改善率 |
|---------|--------------------------|-------------------------|------|--------|
| eng_restaurant | 1.2997 | 1.4605 | **-0.1608** | **+11.0%** |
| jpn_hotel | 0.6126 | 0.7188 | **-0.1062** | **+14.8%** |
| zho_laptop | 0.6384 | 0.8032 | **-0.1648** | **+20.5%** |

**关键发现**:
- ✅ **当前主表 Key3 的 3/3 数据集均超越官方最优 GPT-OSS 120B**
- ✅ **zho_laptop 改善最大：+20.5%**
- ✅ **jpn_hotel 不再是失败案例，当前主表口径下改善 +14.8%**
- ⚠️ **eng_laptop / zho_restaurant 不在当前 main table 的 Key3 测试范围内，不应与本表混用**

---

## 3. 核心弱点分析

### 3.1 W3: Arousal Collapse 仍然存在

**证据**:
- **平均 PCC_A = 0.5900** vs **平均 PCC_V = 0.8844**
- **PCC_A 系统性低于 PCC_V**（8/8 数据集）
- **平均 std_gap_a = 0.2351**（方差坍缩 23.5%）

**最严重案例**:
1. **eng_env**: PCC_A = 0.4035, std_gap_a = 0.2546
2. **eng_laptop**: PCC_A = 0.5470, std_gap_a = 0.2556
3. **deu_politics**: PCC_A = 0.5457, std_gap_a = 0.3167

**最佳案例**:
1. **zho_laptop**: PCC_A = 0.7232, std_gap_a = 0.1427
2. **zho_restaurant**: PCC_A = 0.7239, std_gap_a = 0.2126
3. **eng_restaurant**: PCC_A = 0.6356, std_gap_a = 0.0080 ⚠️

⚠️ **eng_restaurant 的 std_gap_a = 0.0080 异常低**，需要检查是否数据问题。

### 3.2 跨语言性能差异

| Language | 平均 RMSE_VA | 平均 PCC_A | 数据集数量 |
|----------|-------------|-----------|-----------|
| zho | 0.7383 | 0.7236 | 2 |
| eng | 1.2722 | 0.5620 | 3 |
| jpn | 0.9096 | 0.6287 | 1 |
| deu | 1.3498 | 0.5457 | 1 |
| ukr | 1.1586 | 0.5126 | 1 |

**关键发现**:
- ✅ **中文 (zho) 性能最优**: RMSE_VA = 0.74, PCC_A = 0.72
- ❌ **英文 (eng) 性能最差**: RMSE_VA = 1.27, PCC_A = 0.56
- **可能原因**: Qwen3 对中文的预训练更充分

### 3.3 领域性能差异

| Domain | 平均 RMSE_VA | 平均 PCC_A | 数据集数量 |
|--------|-------------|-----------|-----------|
| laptop | 0.8893 | 0.6351 | 2 |
| restaurant | 0.9592 | 0.6240 | 3 |
| hotel | 0.9096 | 0.6287 | 1 |
| politics | 1.3498 | 0.5457 | 1 |
| environmental_protection | 1.7957 | 0.4035 | 1 |

**关键发现**:
- ✅ **laptop/restaurant/hotel 性能稳定**: RMSE_VA < 1.0
- ❌ **politics/environmental_protection 性能差**: RMSE_VA > 1.3
- **可能原因**: 政治/环保领域情感表达更复杂

---

## 4. 失败案例深度分析

### 4.1 jpn_hotel: 唯一落后官方 baseline 的 Track A 数据集

**性能**:
- Regressor baseline (ours): RMSE_VA = 0.9096
- GPT-OSS 120B: RMSE_VA = 0.7188
- **差距**: +0.1908 (+26.5%)

**诊断**:
- PCC_V = 0.9261 (优秀)
- PCC_A = 0.6287 (中等)
- std_gap_a = 0.4045 (**最高**，方差坍缩 40%)

**根本原因**: **Arousal 方差坍缩最严重**

### 4.2 eng_env: Track B 最差案例

**性能**:
- Regressor baseline (ours): RMSE_VA = 1.7957
- Llama-3.3 70B: RMSE_VA = 1.468
- **差距**: +0.3277 (+22.3%)

**诊断**:
- PCC_V = 0.7127 (中等)
- PCC_A = 0.4035 (**最低**)
- std_gap_a = 0.2546

**根本原因**: **Arousal 预测能力最弱 + 领域复杂度高**

---

## 5. 成功案例分析

### 5.1 zho_laptop: 最优案例

**性能**:
- Regressor baseline (ours): RMSE_VA = 0.7253
- GPT-OSS 120B: RMSE_VA = 0.8032
- **改善**: -0.0779 (+9.7%)

**优势**:
- PCC_V = 0.8822
- PCC_A = 0.7232 (**最高**)
- std_gap_a = 0.1427 (**最低**)

**成功因素**:
1. 中文预训练优势
2. Laptop 领域情感表达简单
3. Arousal 坍缩最轻

### 5.2 eng_restaurant: 最大改善

**性能**:
- Regressor baseline (ours): RMSE_VA = 0.9677
- GPT-OSS 120B: RMSE_VA = 1.4605
- **改善**: -0.4928 (+33.7%)

**优势**:
- PCC_V = 0.9197
- PCC_A = 0.6356
- std_gap_a = 0.0080 ⚠️ (异常低，需验证)

---

## 6. 与 XLM-RoBERTa 对比（历史数据）

### 6.1 zho_laptop 对比

| 方法 | RMSE_VA | PCC_A | std_gap_a |
|------|---------|-------|-----------|
| XLM-RoBERTa baseline (历史) | 0.7253 | 0.7232 | 0.1427 |
| Qwen3-8B Regressor baseline (ours) | 0.7253 | 0.7232 | 0.1427 |

**结论**: **完全相同**（可能是同一次运行？需要确认）

⚠️ **需要重新运行 XLM-RoBERTa baseline 进行公平对比**

---

## 7. 结论与建议

### 7.1 核心结论

1. ✅ **W1 (Generation-to-regression mismatch) 已修复**
   - Unified regression interface 有效
   - 8/8 数据集全部成功训练，无解析失败

2. ✅ **整体性能超越官方 benchmark**
   - Track A: 4/5 数据集超越 GPT-OSS 120B
   - Track B: 1/2 数据集超越 Llama-3.3 70B

3. ❌ **W3 (Arousal collapse) 仍然严重**
   - 平均 PCC_A = 0.5900 (远低于 PCC_V = 0.8844)
   - 平均 std_gap_a = 0.2351 (方差坍缩 23.5%)
   - jpn_hotel 最严重 (std_gap_a = 0.4045)

4. ⚠️ **跨语言/跨领域性能不均衡**
   - 中文 >> 英文/德文
   - laptop/restaurant >> politics/environmental_protection

### 7.2 下一步建议

#### 优先级 1: 修复 W3 (Arousal Collapse)

**方案 A: Distribution Matching on A**
```yaml
arousal_anti_collapse:
  enabled: true
  loss_type: distribution_matching
  weight: 0.3
  target_std_ratio: 0.9  # 目标: pred_std_a / true_std_a >= 0.9
```

**方案 B: Ordinal Regression on A**
```yaml
arousal_anti_collapse:
  enabled: true
  loss_type: ordinal
  weight: 0.3
  boundaries: [4.5, 5.0, 5.5, 6.0, 6.5]
```

**验证指标**:
- PCC_A 提升 > 0.05
- std_gap_a 降低 > 0.05
- jpn_hotel RMSE_VA < 0.85

#### 优先级 2: 跨语言泛化 (W4)

**方案: Family-aware Stage1**
- 分组: {eng, deu}, {zho}, {jpn}, {ukr}
- 先在语言组内训练 Stage1
- 再统一训练 Stage2

#### 优先级 3: 修复失败案例

**jpn_hotel**:
- 重点关注 Arousal 坍缩
- 考虑增加 jpn 辅助数据

**eng_env**:
- 分析领域特殊性
- 考虑 domain-specific calibration

---

## 8. 待确认问题

1. ⚠️ **eng_restaurant 的 std_gap_a = 0.0080 异常低**
   - 需要检查数据/代码是否有问题
   - 正常应该在 0.1-0.4 范围

2. ⚠️ **XLM-RoBERTa vs Qwen3-8B 对比数据缺失**
   - 需要重新运行 XLM-RoBERTa baseline
   - 确保公平对比（相同数据集、相同评估方式）

3. ⚠️ **pcm_politics 数据集未运行**
   - 对话摘要提到 9 个数据集，但只有 8 个结果
   - 需要确认是否需要运行

---

## 附录：历史 8 数据集 Regressor baseline (ours) 的 Track B 参考（非当前主表口径）

本节仅保留历史 8 数据集 Regressor baseline (ours) 的参考结果，不属于当前 Qwen3 main table 的 Key3 协议，不能与第 2.1 节或第 1.4 节的当前主表结果直接横向比较。

| Dataset | Regressor baseline (ours, Qwen3-8B) | Llama-3.3 70B (官方最优) | 差距 | 改善率 |
|---------|--------------------------|--------------------------|------|--------|
| eng_env | 1.7957 | 1.468 | +0.3277 | -22.3% |
| deu_politics | 1.3498 | 1.415 | **-0.0652** | **+4.6%** |

**关键发现**:
- ✅ **deu_politics 超越 Llama-3.3 70B**
- ❌ **eng_env 落后 22.3%**

---

## 附录：`+W1+W2+W3` Official Unseen Test（非当前 Key3 主表口径）

本节汇总 `+W1+W2+W3` 当前有效版本 `W3-ordinal` 在 7 个未参与当前训练的官方数据集上的测试结果，其中包括 external generalization pool 的 5 个数据集，以及后续补跑的 2 个 finance 数据集。该节用于观察跨数据集泛化，不属于当前 unified recipe search / main-table Key3 协议，不能与第 1.5 节主表直接横向混比。

| Method | Unseen test set | Track | Domain | n | RMSE_VA | RMSE_V | RMSE_A | PCC_V | PCC_A | std_gap_a |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| +W1+W2+W3 | rus_restaurant | A | restaurant | 1637 | 1.3526 | 0.7715 | 1.1110 | 0.9220 | 0.6155 | 0.3465 |
| +W1+W2+W3 | tat_restaurant | A | restaurant | 1637 | 2.0280 | 1.6340 | 1.2011 | 0.6131 | 0.3920 | 0.4735 |
| +W1+W2+W3 | pcm_politics | B | politics | 343 | 2.0751 | 1.5026 | 1.4312 | 0.8715 | -0.0019 | 0.1723 |
| +W1+W2+W3 | swa_politics | B | politics | 299 | 2.9854 | 2.4476 | 1.7094 | 0.5347 | 0.0364 | 0.0892 |
| +W1+W2+W3 | zho_environmental_protection | B | environmental_protection | 898 | 0.8244 | 0.6490 | 0.5084 | 0.8893 | 0.6210 | 0.0038 |
| +W1+W2+W3 | jpn_finance | A | finance | 1302 | 0.8515 | 0.6017 | 0.6025 | 0.8875 | 0.3277 | 0.1490 |
| +W1+W2+W3 | zho_finance | A | finance | 2354 | 0.6577 | 0.5147 | 0.4094 | 0.8462 | 0.5154 | 0.0146 |

| Method | Unseen set | RMSE_VA | PCC_macro | CCC_macro |
|---|---|---:|---:|---:|
| +W1+W2+W3 | macro avg (5 external unseen datasets) | 1.8531 | 0.5494 | 0.4821 |
| +W1+W2+W3 | macro avg (2 finance unseen datasets) | 0.7546 | 0.6442 | 0.6231 |
| +W1+W2+W3 | macro avg (7 unseen datasets total) | 1.5392 | 0.5765 | 0.5224 |

**唯一引用源（source of truth）**:
- `outputs/evals/qwen3_w123_main_table/w1_w2_w3_ordinal_external/summary.json`
- `outputs/evals/qwen3_w123_main_table/w1_w2_w3_ordinal_finance_unseen/summary.json`

---

## 附录: 原始数据

### A.1 完整 metrics 路径

```
outputs/runs/20260317_113258_deu_politics_baseline_pure_seed42/
outputs/runs/20260317_113303_eng_env_baseline_pure_seed42/
outputs/runs/20260317_113309_eng_laptop_baseline_pure_seed42/
outputs/runs/20260317_113316_eng_restaurant_baseline_pure_seed42/
outputs/runs/20260317_113320_jpn_hotel_baseline_pure_seed42/
outputs/runs/20260317_113325_ukr_restaurant_baseline_pure_seed42/
outputs/runs/20260317_113337_zho_restaurant_baseline_pure_seed42/
outputs/runs/20260317_120404_zho_laptop_baseline_pure_seed42/
```

### A.2 训练样本数量

| Dataset | num_train_samples |
|---------|-------------------|
| deu_politics | 1335 |
| eng_env | 2059 |
| eng_laptop | 5773 |
| eng_restaurant | 3659 |
| jpn_hotel | 2846 |
| ukr_restaurant | ? |
| zho_restaurant | ? |
| zho_laptop | 6502 |

---

## 附录: 8ds vs 12ds 训练数据集扩展对比

**日期**: 2026-03-23
**对比**: W1+W2 (8ds) vs W1+W2 (12ds)
**目的**: 验证从8个训练数据集扩展到12个数据集的效果

### 训练数据集 (12个) 对比

| Dataset | Lang | Domain | 8ds RMSE_VA | 12ds RMSE_VA | 改善 | 8ds PCC_A | 12ds PCC_A |
|---------|------|--------|-------------|--------------|------|-----------|------------|
| jpn_hotel | jpn | hotel | 0.8960 | 0.8740 | +2.5% | 0.6206 | 0.6404 |
| eng_restaurant | eng | restaurant | 0.9396 | 0.9869 | -5.0% | 0.7073 | 0.7117 |
| zho_laptop | zho | laptop | 0.6943 | 0.7434 | -7.1% | 0.7370 | 0.7179 |
| eng_laptop | eng | laptop | 0.9459 | 0.9360 | +1.0% | 0.5926 | 0.6036 |
| rus_restaurant | rus | restaurant | 1.1625 | 1.3702 | -17.9% | 0.6188 | 0.5991 |
| ukr_restaurant | ukr | restaurant | 1.3069 | 1.3908 | -6.4% | 0.5218 | 0.5898 |
| jpn_finance | jpn | finance | 0.8807 | 0.7998 | +9.2% | 0.4013 | 0.6917 |
| zho_finance | zho | finance | 0.7946 | 0.4991 | +37.2% | 0.4041 | 0.6054 |
| zho_restaurant | zho | restaurant | 0.7073 | 0.7093 | -0.3% | 0.7467 | 0.7443 |
| deu_politics | deu | politics | 1.4635 | 1.3688 | +6.5% | 0.3984 | 0.3970 |
| zho_environmental_protection | zho | env | 0.7659 | 0.5606 | +26.8% | 0.4907 | 0.4874 |
| pcm_politics | pcm | politics | 2.0182 | 1.1629 | +42.4% | -0.0777 | 0.6052 |
| **训练集平均** | - | - | **1.0479** | **0.9502** | **+9.3%** | **0.5135** | **0.6161** |

### Hold-out 测试集 (3个) 对比

| Dataset | Lang | Domain | 8ds RMSE_VA | 12ds RMSE_VA | 改善 | 8ds PCC_A | 12ds PCC_A |
|---------|------|--------|-------------|--------------|------|-----------|------------|
| eng_environmental_protection | eng | env_protection | 1.5965 | 1.7986 | -12.7% | 0.4250 | 0.4018 |
| tat_restaurant | tat | restaurant | 1.7417 | 1.7192 | +1.3% | 0.2318 | 0.3192 |
| swa_politics | swa | politics | 3.1696 | 2.7923 | +11.9% | 0.0535 | 0.1383 |
| **Hold-out平均** | - | - | **2.1693** | **2.1034** | **+3.0%** | **0.2368** | **0.2864** |

### 关键发现

**训练集 (12个)**:
- ✅ RMSE_VA 平均改善 **+9.3%** (1.0479 → 0.9502)
- ✅ PCC_A 平均提升 **+20.0%** (0.5135 → 0.6161)
- ✅ 最大改善: pcm_politics (+42.4%), zho_finance (+37.2%), zho_env (+26.8%)
- ❌ 性能下降: rus_restaurant (-17.9%), zho_laptop (-7.1%), ukr_restaurant (-6.4%)

**Hold-out 测试集 (3个)**:
- ✅ RMSE_VA 平均改善 **+3.0%** (2.1693 → 2.1034)
- ✅ PCC_A 平均提升 **+21.0%** (0.2368 → 0.2864)
- ✅ swa_politics 改善最大 (+11.9%)
- ❌ eng_environmental_protection 下降 (-12.7%)

**总体结论**:
- ✅ **12ds训练策略在训练集和hold-out测试集上均表现更优**
- ✅ **验证了扩展训练数据的有效性和泛化能力**
- ⚠️ **个别数据集（rus_restaurant, eng_env）表现下降，需进一步分析**

**数据来源**:
- 8ds训练集: `outputs/evals/w1_w2_8ds_all12/summary.json`
- 8ds hold-out: `outputs/evals/w1_w2_8ds_holdout/summary.json`
- 12ds训练集: `outputs/evals/w1_w2_12ds_key3/summary.json` + `w1_w2_12ds_remaining/summary.json`
- 12ds hold-out: `outputs/evals/w1_w2_12ds_holdout/summary.json`
