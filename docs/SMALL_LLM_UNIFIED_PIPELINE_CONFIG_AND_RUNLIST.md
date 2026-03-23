# Small-LLM Problem-Driven Pipeline Config and Runbook

**版本**: 2026-03-14  
**用途**: 只保留当前正确的 problem-driven small-LLM 主线配置、实验边界与阶段性结论。

---

## 0. Official paper benchmark record

- 完整官方论文 benchmark 已整理到 `project/docs/OFFICIAL_PAPER_BENCHMARK_TABLES.md`。
- Track A 主比较口径：`Table 3 / DimASR / GPT-OSS 120B`。
- Track B 主比较口径：`Table 4 / LLM regressors / Llama-3.3 70B`。
- 后续若写 `official baseline`、`paper benchmark`、`vs GPT-OSS/Llama`，统一以该文档为准。

---

## 1. Weakness-driven 设计原则

从这一版开始，这份 runlist 不再服务于“多配方并行搜索”，而只服务于 weakness-driven pipeline：

1. **先证明 weakness，再引入 module**，禁止先有 recipe 再补解释。  
2. **主线只保留 3 个实验**：`W1 interface mismatch`、`W2 optimization instability`、`W3 arousal collapse`。  
3. **`family-aware co-training` 只作为 appendix-level 子命题**，在 `M3` 闭合前不消耗新增主线预算。  
4. **停止 recipe 组合爆炸**：不再把 `freeze / domain-aware / aux / teacher / calibration` 当作当前主线变量。  
5. **评估不能只看 RMSE**，必须同时报告 `PCC/CCC`，并对 W3 记录 `pred_std_a` 等 collapse diagnostics。  
6. **统一 checkpoint 优先于单数据集最优**；所有主实验都要回答“它修复了哪个 weakness”。
7. **新增实验预算默认全部投给 `M3-v2`**；`A1` 只在 `M3` 收口后做一次 appendix 级确认。

### 1.1 2026-03-19 决策更新

- `family split / family-aware co-training` 线路当前正式**停线**。
- 原因不是“证据不足”，而是现有 `family_split_alpha_to_cjk` 已给出**负结果**，且对主表关键 target `eng_restaurant` 出现明显退化。
- 从现在开始，`family-aware` 相关配置与结果只保留作**归档证据**，不再消耗新增主线预算，不再作为 proposal / paper 主方法候选。
- 后续默认执行口径：主线只剩 `W1 + W2 + W3`；`W4 / family-aware` 不再继续推进。

## 2. 数据集划分


### 2.1 Recipe-search / final unified training pool

这些数据集参与 unified Stage1 / Stage2：

| Dataset | Language | Domain |
|---|---|---|
| `jpn_hotel` | jpn | hotel |
| `eng_restaurant` | eng | restaurant |
| `deu_politics` | deu | politics |
| `eng_laptop` | eng | laptop |
| `zho_laptop` | zho | laptop |
| `ukr_restaurant` | ukr | restaurant |
| `zho_restaurant` | zho | restaurant |
| `eng_environmental_protection` | eng | environmental_protection |

### 2.2 External generalization pool

这些数据集**不参与 unified recipe search**，只用于外部泛化验证：

| Dataset | Language | Domain |
|---|---|---|
| `rus_restaurant` | rus | restaurant |
| `tat_restaurant` | tat | restaurant |
| `pcm_politics` | pcm | politics |
| `swa_politics` | swa | politics |
| `zho_environmental_protection` | zho | environmental_protection |

---

## 2.3 评估指标协议（必须统一）

对于 VA 连续回归，**RMSE 不是充分指标**。后续所有主表、附表与 checkpoint 选择应遵守下面的协议：

- **主选择指标**：`dev_macro_rmse_search8`
- **主结果表指标**：`RMSE + CCC`
- **趋势一致性补充指标**：`PCC`
- **collapse 诊断指标**：预测均值、预测标准差、target-prediction std gap

这样可以同时回答两个问题：

1. 模型的**绝对误差**是否下降？
2. 模型是否真的学到了 VA 变化趋势，而不是只做均值回归？

## 2.4 Family-aware 的明确定义

本文中的 `family-aware` 不再只表示“相近数据多采样”，而是被提升为一个更严格的 appendix-level 子命题：

> 2026-03-19 状态更新：该子命题已停止继续扩跑。下面的定义仅作为历史归档，用于解释旧实验，不再驱动后续预算分配。

> **相似语言一起训练是否能减少 multilingual regression 中的梯度冲突，从而形成更稳定的局部 affect geometry？**

其最小 formalization 为：

- **Weakness**
  - 多语言混训时，不同语言/脚本/domain 的更新方向可能彼此冲突；
  - small LLM 在连续 VA 回归中更容易被这种冲突放大。
- **Mechanism**
  - 语言亲缘性更近的样本，可能共享更接近的 token statistics、语义表达和 affect geometry；
  - 因此先让相似语言共同形成局部稳定几何，再做全局 hardening，理论上比完全均匀混训更稳。
- **Module**
  - 论文口径统一写成 `family-aware co-training`；
  - 首选实现是 `family-grouped Stage1`；
  - 当前可运行的最小代理实现是 `family-aware sampling / weighting`。
- **Validation**
  - 正确对照应为：
    - `uniform Stage1 -> fixed Stage2`
    - `family-grouped Stage1 -> fixed Stage2`
  - 必须固定总训练 budget、Stage2 配方与评估集，只比较“相似语言共同 warmup”是否带来更低方差、更高 `CCC/PCC`。

当前联合权重规则可写为：

- `language_weight`：same language > related family / nearby script > distant language
- `same_domain_bonus`：相同 domain 额外加权
- `joint_weight = language_weight + same_domain_bonus`

这套规则只是 `family-aware co-training` 的**最小工程实现**，不等同于完整学术命题本身。

---

## 3. Unified Stage1 配置方案

### 3.1 Stage1 的目标

Stage1 不再是当前那种“固定 warmup 小集合”，而是：

> **Unified multilingual warmup**：让 small multilingual LLM 在全部 recipe-search 数据上先学到基础 VA 几何。

### 3.2 Stage1 应承担的工作

- 学到基础 multilingual affect geometry
- 对不同语言 / 领域建立共享表征
- 不引入 target-specific 偏置
- 结构尽量简单、稳定，避免过早把太多增强项叠进去

### 3.3 Stage1 推荐配置

**训练池**
- 使用 recipe-search 8 个数据集的全部 train
- 不做 target-primary
- mixing 原则：主线默认使用 **uniform multilingual mixing**
- `family-grouped Stage1` 只属于 `A1` appendix-level 对照，不进入当前主线默认配置

**模型结构**
- backbone: `Qwen3-8B-Base`
- pooling: `last_token`
- head: `linear`
- freeze: `0`
- LoRA: `enabled`
- target normalization: `true`
- teacher: `off`
- calibration: `off`

**优化设置**
- `n_epochs: 2`
- `lr: 1e-4`
- `weight_decay: 0.05`
- `scheduler: cosine`
- `warmup_ratio: 0.1`
- `loss: huber`
- `batch_size: 1`
- `grad_accum: 8`（若显存紧张可退回 `4`，若稳定性差优先尝试 `16`）
- `effective_batch_size >= 8` 作为 unified multilingual 默认建议
- `max_len: 192`
- `amp_dtype: bf16`

### 3.4 Stage1 监控指标

Stage1 的模型选择不能再依赖单一 dev file，而应使用：

> **macro-average dev RMSE over all 8 search-group dev sets**

推荐记录：
- `dev_macro_rmse_search8`
- `dev_macro_ccc_search8`
- `dev_macro_pcc_search8`
- `dev_std_search8`
- `pred_std_v`, `pred_std_a`（collapse 诊断）
- `effective_batch_size`（实验记录项，用于解释 multilingual gradient noise）

### 3.5 Stage1 -> Stage2 权重继承约束（必须明确）

Stage2 与 Stage1 的结构并不完全相同：

- Stage1: `last_token + linear`
- Stage2: `gated_last_mean + dual_mlp`

因此，`Stage1 -> Stage2` 不能被实现为“整模型无脑加载 checkpoint”。正确做法必须是：

1. **只继承 backbone 参数**
   - `Qwen3-8B-Base` 底座参数
   - LoRA 权重（若 Stage1 已启用）
2. **重新初始化 Stage2 新增模块**
   - `gated_last_mean` pooling 参数
   - `dual_mlp` head 参数
3. **保持 Stage2 warmup_ratio = 0.1**
   - 一方面让全新初始化的 pooling/head 平滑接管训练
   - 另一方面避免 hardening 早期破坏 Stage1 已形成的基础 VA 几何

换言之，Stage2 的价值不是“直接沿用 Stage1 的头”，而是：

> 在继承基础 multilingual VA geometry 的 backbone 之上，换上更适合连续回归的 readout 结构，并用 warmup 平滑接管训练。

### 3.6 Stage1 YAML 形态（建议）

```yaml
task: small_llm_va
stage_name: unified_stage1
selection_metric: dev_macro_rmse_search8
run_test: false

train_pool:
  - jpn_hotel
  - eng_restaurant
  - deu_politics
  - eng_laptop
  - zho_laptop
  - ukr_restaurant
  - zho_restaurant
  - eng_environmental_protection

dev_pool:
  - jpn_hotel
  - eng_restaurant
  - deu_politics
  - eng_laptop
  - zho_laptop
  - ukr_restaurant
  - zho_restaurant
  - eng_environmental_protection

mixing:
  mode: uniform

small_llm:
  model_name: outputs/cache/hf_models/Qwen__Qwen3-8B-Base
  pooling: last_token

head_type: linear
freeze_until: 0
va_target_normalization: true
teacher:
  enabled: false
auxiliary_data:
  enabled: false
```

---

## 4. Unified Stage2 配置方案

### 4.1 Stage2 的目标

Stage2 不再是 `target-primary adaptation`，而是：

> **Unified multilingual hardening**：在统一 multilingual 训练池上，使用更强的 regression-friendly recipe，把模型进一步训练成更稳的 multilingual VA regressor。

### 4.2 Stage2 应承担的工作

- 在统一训练池上强化连续回归能力
- 引入已验证有效的结构与优化组件
- 让提升来自统一 multilingual hardening，而不是单数据集偏置

### 4.3 Stage2 推荐默认主配方

当前主线默认候选：

- mixing: `fixed multilingual mixing (default: uniform)`
- pooling: `gated_last_mean`
- head: `dual_mlp`
- freeze: `24`
- LoRA: `enabled`
- target normalization: `true`
- `A-specific anti-collapse objective`: `off` in `M2` baseline, `on` in `M3-v2` sweeps
- teacher: `off`（主线先不开）
- calibration: `off`（训练期不开，后处理单独分析）

### 4.4 Stage2 推荐配置

**训练池**
- 与 Stage1 相同：全部 8 个 recipe-search 数据集 train
- 不设 target-primary
- 所有数据都作为 unified multilingual training pool
- mixing 规则在 `M1/M2/M3` 主线上保持固定；`family-grouped Stage1` / `family-aware sampling` 只属于 `A1` appendix-level 对照

**优化设置**
- `n_epochs: 3`
- `lr: 2e-4`（若不稳，可回退 `1e-4`）
- `weight_decay: 0.01`
- `scheduler: cosine`
- `warmup_ratio: 0.1`
- `loss: huber`
- `batch_size: 1`
- `grad_accum: 8`（若显存紧张可退回 `4`，若稳定性差优先尝试 `16`）
- `effective_batch_size >= 8` 作为 unified multilingual 默认建议
- `max_len: 192`
- `amp_dtype: bf16`

### 4.5 Stage2 监控指标

Stage2 的 checkpoint 选择指标也必须是：

> **macro-average dev RMSE over all 8 search-group dev sets**

并额外记录：
- `best_dev_rmse_search8`
- `best_dev_ccc_search8`
- `best_dev_pcc_search8`
- `best_dev_rmse_by_dataset`
- `worst_dev_rmse_by_dataset`
- `cross-dataset variance`
- `pred_mean/pred_std diagnostics`
- `effective_batch_size`（实验记录项）

### 4.6 Direct Stage2 baseline（必须纳入主实验）

为了证明两阶段设计不是拍脑袋决定，必须加入一个 **Direct Stage2 from scratch** 对照：

- backbone 与 Stage2 相同
- 直接从 base checkpoint 上 `gated_last_mean + dual_mlp + freeze24`，并保持与 staged 主线相同的固定 mixing 规则
- 不经过 Stage1 warmup

该实验专门回答：

> 为什么不能一开始就直接上 Stage2 recipe？

如果 Direct Stage2 更不稳、CCC 更差、预测方差更塌缩，那么 `Stage1 -> Stage2` 就是正文中应明确报告的 finding。

### 4.7 Effective batch size 风险与建议

在 unified multilingual 训练池中，`batch_size: 1, grad_accum: 4` 的 **effective batch size = 4** 往往偏小，原因是：

- 每个 optimization step 可能混入语言差异极大的样本
- VA 连续回归对 noisy gradients 较敏感
- Huber loss 在极小 EBS 下更容易出现跨语言来回震荡

因此，默认建议改为：

- **Stage1**：优先 `grad_accum = 8`
- **Stage2**：优先 `grad_accum = 8`，若仍不稳尝试 `16`
- 若必须退回 `4`，应在实验记录中明确说明这是资源受限配置，而不是最优训练口径

### 4.8 Stage2 YAML 形态（建议）

```yaml
task: small_llm_va
stage_name: unified_stage2
selection_metric: dev_macro_rmse_search8
run_test: false
pretrain_from: outputs/runs/<unified_stage1_ckpt>

train_pool:
  - jpn_hotel
  - eng_restaurant
  - deu_politics
  - eng_laptop
  - zho_laptop
  - ukr_restaurant
  - zho_restaurant
  - eng_environmental_protection

dev_pool:
  - jpn_hotel
  - eng_restaurant
  - deu_politics
  - eng_laptop
  - zho_laptop
  - ukr_restaurant
  - zho_restaurant
  - eng_environmental_protection

mixing:
  mode: uniform

small_llm:
  model_name: outputs/cache/hf_models/Qwen__Qwen3-8B-Base
  pooling: gated_last_mean

head_type: dual_mlp
dual_head_mlp:
  shared_hidden: 512
  branch_hidden: 256
  dropout: 0.1

freeze_until: 24
va_target_normalization: true
arousal_anti_collapse:
  enabled: false  # M2 baseline; if M3 is enabled under batch_size=1, use ordinal mode
teacher:
  enabled: false
va_calibration: false
```

---

## 5. 主线与支线的边界

### 5.1 主线（paper mainline）

只包含：
- unified multilingual Stage1
- unified multilingual Stage2
- unified checkpoint evaluation
- external generalization evaluation

### 5.2 支线（supporting analysis）

只在主线成立后再做：
- target-specific adaptation
- delayed teacher coupling
- va_region_reweight
- post-hoc calibration

如果一个实验会让结果重新变成“围绕单个 target dataset 做优化”，则默认归为 supporting analysis，而不是主线。

---

## 6. 项目出发点与目标

### 6.1 项目出发点

当前 small-LLM 项目的出发点不是把某个语言数据集单点做高，而是要回答一个更稳定、更可发表的核心问题：

> **能否找到一条对 small multilingual decoder LLM 普遍有效的连续 VA 回归训练 pipeline，使其在多语言、多领域上整体接近 official-best / SOTA，而不是依赖 dataset-specific tuning？**

因此，项目要解决的不是单一数据集优化，而是：
- 解释 small LLM 为什么在连续回归上容易失效；
- 找到可跨数据集成立的统一训练原则；
- 形成未来可迁移到其他 backbone 的稳定 recipe。

### 6.2 项目目标

- **研究目标**：把训练 recipe 明确绑定到 research gap 与 hypothesis。
- **方法目标**：训练一个统一 multilingual checkpoint，而不是一堆 target-specific 模型。
- **结果目标**：在代表数据集上稳定超过或接近 official best，并尽量逼近 D36。

### 6.3 主线约束

后续所有实验都必须遵守：
- 不为单一数据集单独发明 recipe；
- 不用 `test` 反向调参；
- 不做没有 hypothesis 的 trick 叠加；
- `teacher / calibration / target adaptation` 只能作为 supporting analysis。

---

## 7. Problem-driven 主线：3 个主实验 + 1 个附加实验

从现在开始，后续实验不再按“哪个 recipe 还没试”组织，而是只按下面 4 个问题组织。

| Type | Weakness | Mechanism | Module | Minimal validation | 当前状态 |
|---|---|---|---|---|---|
| **Main / M1** | W1: generation-to-regression mismatch | 连续数值不能靠 token generation 稳定表达 | `unified regression interface` | `prompt generation` vs `optimized regression` on `eng_restaurant`, `zho_laptop`, `jpn_hotel` | 已有 prompt 失败证据；不再扩更多 prompt 变体 |
| **Main / M2** | W2: optimization instability | 先形成 VA geometry 再 harden 才稳定 | `Stage1 -> Stage2` | `direct_stage2` vs `staged` on `eng_restaurant`, `deu_politics`, `eng_environmental_protection` | 正在补齐代表集对照 |
| **Main / M3** | W3: arousal collapse / underfitting | 对 A 维度加 anti-collapse 监督 | small-batch 主线默认 `ordinal anti-collapse on A`；`distribution matching on A` 只在 real `batch_size >= 4` 时有效 | `base` vs `base + anti-collapse(A)` on `jpn_hotel`, `deu_politics`, `eng_environmental_protection` | 当前已确认 `distribution + batch_size=1` 会退化为 no-op；后续主线统一转为 small-batch compatible W3 |
| **Appendix / A1** | W4: multilingual interference | 相似语言共同 warmup 可能减少跨语言梯度冲突 | `family-aware co-training`：首选 `family-grouped Stage1`，最小实现为 `family-aware sampling / weighting` | `uniform Stage1` vs `family-grouped Stage1` under fixed `Stage2` | 2026-03-19 起停止推进，转为 archive-only negative line |

### 7.1 明确停止的实验类型

以下方向在当前阶段不再作为主线继续扩跑：

- 不再把 `uniform / domain-aware / family-aware` 当成可无限扩展的 recipe 搜索轴；其中 `family-aware` 已在 2026-03-19 后停止推进，只保留历史结果归档
- `freeze12 / freeze24 / lr / EBS` 的多维网格搜索
- `teacher / calibration / auxiliary / va_region` 的主线扩展
- 面向单个语言/数据集的 recipe 特化

### 7.2 当前推荐执行顺序

1. **冻结 `M1`**：保留最小 prompt 失败证据，不再投新增预算。  
2. **冻结 `M2`**：以当前 `mixed but positive` 证据作为阶段性结论，不再扩更多 stage 变体。  
3. **集中推进 `M3-v2`**：所有新增实验预算都投入 `A-specific anti-collapse objective` 的目标函数修正与代表集验证。  
4. **不再推进 `A1`**：`family-aware` 已转为 archive-only negative line，不再安排新的 appendix 确认实验。  
5. **终局评估**：只在 `M1/M2/M3` 主线闭合后执行 strict test 与 external eval。  

### 7.3 当前默认主 pipeline 定义

当前活跃主线应理解为：

- `Unified regression interface`
- `Stage1 -> Stage2 staged optimization`
- `A-specific anti-collapse objective`（当前新增预算全部集中于 `M3-v2`）

其中：

- `M1` 已基本成立，不再继续扩 prompt / interface 变体；
- `M2` 已形成 `conditional stabilization mechanism` 结论，不再扩更多 stage 变体；
- `A1 / family-aware co-training` 已在 2026-03-19 后停线归档，不是当前默认主模块，也不是待确认分支。

如果 `M3` 被正向验证，最终主 pipeline 写成：

- `Unified regression interface`
- `Stage1 -> Stage2`
- `A-specific anti-collapse objective`

`family-aware co-training` 仅作为负结果归档单独报告，不再进入后续主方法叙事。

### 7.4 一句话执行约束

如果一个实验回答不了下面这句话，就不应该继续跑：

> 它在验证哪个明确存在的 weakness？它引入的 module 具体修复了什么？

**Archive policy**

- 历史结果表统一保留在 `project/docs/SMALL_LLM_RESEARCH_NARRATIVE_AND_MATRIX.md`。
- 所有带 `historical archive / not budget-driving` 标记的表格，只用于结果溯源与写作参考。
- 它们不参与当前主线定义，也不应用来分配新增实验预算。



### M2 / M3 阶段性结论表（2026-03-14）

| Track | Weakness | Minimal contrast | Datasets | Key result | Paper-style interim conclusion |
|---|---|---|---|---|---|
| **M2** | W2: optimization instability | `Direct Stage2` vs `Stage1 -> Stage2` | `eng_restaurant` | `direct=0.9707` vs `staged=0.8627` | staged 明显更优，支持“先学 VA geometry 再 hardening” |
| **M2** | W2: optimization instability | `Direct Stage2` vs `Stage1 -> Stage2` | `deu_politics` | `direct=1.4039` vs `staged=1.5231` | direct 更优，说明 staged 收益并非跨数据集恒成立 |
| **M2** | W2: optimization instability | `Direct Stage2` vs `Stage1 -> Stage2` | `eng_environmental_protection` | `direct=1.7405` vs `staged=1.6766` | staged 小幅更优，但优势弱于 `eng_restaurant` |
| **M2 总结** | W2 | 3-dataset representative comparison | `eng_restaurant`, `deu_politics`, `eng_environmental_protection` | staged 在 `2/3` 数据集上更优，macro dev RMSE 约优于 direct `1.3%` | **证据为 mixed but positive**：两阶段不是“恒优”，更像是对部分数据集有效的稳定化机制 |
| **M3** | W3: arousal underfitting | `base family_f24` vs `family_f24_aordinal` | `jpn_hotel` | `RMSE_VA: 0.8747 -> 0.8933`；`RMSE_A: 0.6450 -> 0.6358`；`PCC_A: 0.6381 -> 0.6442` | A 维度略有改善，但整体 RMSE 变差 |
| **M3** | W3: arousal underfitting | `base family_f24` vs `family_f24_aordinal` | `eng_environmental_protection` | `RMSE_VA: 1.6766 -> 1.7360`；`RMSE_A: 0.9937 -> 0.9823`；`PCC_A: 0.4149 -> 0.4228` | A 维度略有改善，但整体 RMSE 也变差 |
| **M3 总结** | W3 | 2-dataset pilot | `jpn_hotel`, `eng_environmental_protection` | `epoch_*_arousal_aux_loss` 持续下降，模块已成功接入并优化；但两条实验都没有赢整体 `RMSE_VA` | **证据为 mechanism works but objective not yet sufficient**：当前版本更像“修 A 的方向是对的”，但 loss 设计还不足以转化成整体收益 |

**阶段性论文口径结论**

- **M2**：当前不能写成 “Stage1 -> Stage2 universally outperforms direct training”。更稳妥的写法是：
  - staged optimization 在部分数据集上显著更好，整体上有轻微正收益；
  - 但其效果具有数据集依赖性，因此更适合被表述为 **conditional stabilization mechanism**，而不是无条件主结论。
- **M3**：当前不能写成 “A-specific anti-collapse objective improves the whole pipeline”。更稳妥的写法是：
  - anti-collapse module 已经成功接入并带来轻微的 A 维度改善；
  - 但首批结果显示其还没有把 A 的改善转化为更好的 overall VA RMSE，因此需要进一步改 loss formulation / weighting 才能升级为主模块。
