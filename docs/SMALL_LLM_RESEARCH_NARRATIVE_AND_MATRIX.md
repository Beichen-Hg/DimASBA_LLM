# Small-LLM Research Narrative + Method Diagram + Experiment Templates

**版本**: 2026-03-14  
**定位**: 顶会论文导向的 `M1/M2/M3` 主线叙事，`A1` 仅作为 appendix-level 确认

---

## 0. Official paper benchmark record

- 完整官方论文 benchmark 已整理到 `project/docs/OFFICIAL_PAPER_BENCHMARK_TABLES.md`。
- Track A 主比较口径：`Table 3 / DimASR / GPT-OSS 120B`。
- Track B 主比较口径：`Table 4 / LLM regressors / Llama-3.3 70B`。
- 后续若写 `official baseline`、`paper benchmark`、`vs GPT-OSS/Llama`，统一以该文档为准。

---

## 1. Project objective

本项目不再以“找一个最强配置”为目标，而是以一个更严格的论文问题为目标：

> 能否识别 small multilingual decoder LLM 在连续 VA 回归中的**系统弱点**，并围绕这些弱点构建一条**可复现、可解释、可迁移**的 unified training pipeline？

因此，后续所有实验都必须从 **弱点本身** 出发，而不是从配置名出发。

---

## 2. Weakness -> Mechanism -> Module -> Validation

### 2.1 主线只保留 3 个核心弱点

| Weakness | 现象 | Mechanism | Module | Validation |
|---|---|---|---|---|
| **W1. Generation-to-regression mismatch** | LLM 直接生成数值时，格式不稳定、连续距离感弱、`unparsable_rate` 高 | 把数值预测从 token generation 改成连续回归 | `unified regression interface`：decoder hidden states + regression head，不再直接生成数值 | `prompt generation` vs `unified regression` |
| **W2. Optimization instability before VA geometry forms** | small LLM 直接上强回归 recipe 时不稳，direct hardening 容易输给 staged | 先学基础 multilingual VA geometry，再引入更强 readout/hardening | `Stage1 -> Stage2` staged optimization | `Direct Stage2` vs `Stage1 -> Stage2` |
| **W3. Arousal underfitting / collapse tendency** | `pcc_a / ccc_a` 长期明显弱于 `pcc_v / ccc_v`，A 维度更容易被压扁 | 对 A 维度加结构化监督，避免只学到均值附近的平滑输出 | `A-specific anti-collapse objective`：先从 `distribution matching on A` 开始，必要时再扩到 `ordinal + ranking` | `base loss` vs `base + anti-collapse(A)` |

### 2.2 附加弱点：只作为 appendix，不进入主 claim

| Weakness | 当前状态 | Mechanism | Module | Validation |
|---|---|---|---|---|
| **W4. Multilingual interference / related-language transfer** | 目前只是合理怀疑，还不是已证实结论 | 如果语言亲缘性更近的样本共享更接近的 affect geometry 与 token statistics，则它们在统一训练中应更少相互干扰 | `family-aware co-training`：优先使用 `family-grouped Stage1`，最小实现为 `family-aware sampling / weighting` | `uniform Stage1` vs `family-grouped Stage1`，并固定相同 `Stage2` |

#### W4 子命题：相似语言一起训练

这条命题必须按 **Weakness -> Mechanism -> Module -> Validation** 写，而不能只写成一句经验口号：

- **Weakness**
  - multilingual mixed regression 可能存在跨语言梯度冲突；
  - 尤其当语言距离很远、脚本差异大、domain 又不一致时，small LLM 更容易学到彼此拉扯的更新方向。
- **Mechanism**
  - 相似语言在词形、脚本、语义表达和情感映射上可能共享更接近的局部 geometry；
  - 因此先让相似语言共同形成更稳定的局部 affect geometry，再做全局统一 hardening，可能比完全均匀混训更稳。
- **Module**
  - 论文口径上应定义为 `family-aware co-training`，而不是狭义的 `family-aware weighting`；
  - 首选模块是 `family-grouped Stage1`，即 Stage1 先按语言亲缘性组织 warmup；
  - 若工程上先做最小实现，则使用 `family-aware sampling / weighting` 作为它的可运行代理。
- **Validation**
  - 最小有效对照不是“不同 trick 互相比较”，而是：
    - `uniform Stage1 -> fixed Stage2`
    - `family-grouped Stage1 -> fixed Stage2`
  - 需要固定总训练 budget、Stage2 配方与评估集，只比较“相似语言共同 warmup”是否降低 `RMSE` 方差并提高 `CCC/PCC`。

这里的关键原则是：

- **W1 / W2 / W3** 是论文主线；
- **W4** 是一个正式的 appendix-level 子命题，不再只是“直觉上的 mixing trick”；
- **W4** 只有在 clean 对照稳定成立时，才允许升级为正文主结论；
- 如果某个模块没有对应的 weakness evidence，就不允许进入主 pipeline。

---

## 3. Method claim

### 3.1 一句话主张

> We do not present another recipe search result; we present a weakness-driven training pipeline that addresses three systematic failure modes of small multilingual decoder LLMs for continuous VA regression: interface mismatch, optimization instability, and arousal collapse.

### 3.2 Pipeline claim

新的方法主张只由 3 个主模块组成：

1. **Unified regression interface**
   - 对应 **W1**
   - 作用：把 small LLM 从“生成数字”切换到“预测连续 VA”

2. **Stage1 -> Stage2 staged optimization**
   - 对应 **W2**
   - 作用：先建立 multilingual VA geometry，再做更强 hardening

3. **A-specific anti-collapse objective**
   - 对应 **W3**
   - 作用：专门修复 A 维度学习弱、方差不足、相关性低的问题

`family-aware co-training` 不进入当前主方法定义；它目前只是：

- 一个针对 **W4** 的 appendix-level 子命题；
- 只有在 `M3` 主线闭合之后，才允许做一次干净的确认性对照；
- 只有在 clean 对照中稳定胜出，才升级为正文模块；
- 否则只保留在 appendix / discussion。

### 3.3 论文叙事约束

后续正文必须遵守以下约束：

- 不再以 `uniform / family / freeze24 / dual` 这类配置名作为论文结构中心；
- 只允许以 **weakness -> mechanism -> module -> validation** 组织方法与实验；
- 任何新增实验都必须先回答：

> 它在验证哪个明确存在的 weakness？它引入的模块具体修复了什么？

### 3.4 论文主线中的阶段定义

#### Stage1: Unified multilingual warmup
- 输入：全部 recipe-search 训练数据
- 目标：建立基础 multilingual VA 几何
- 特征：统一 checkpoint、统一配置、禁止 target-specific 偏置
- 默认 mixing：`uniform`
- `family-grouped Stage1` 只属于 `A1` appendix-level 对照，不属于当前主线默认流程

#### Stage2: Unified multilingual hardening
- 输入：仍然是全部 recipe-search 训练数据
- 目标：在统一多语言设定下进一步强化回归能力
- 当前主线固定 hardening 组件：
  - `fixed multilingual mixing (default: uniform)`
  - `gated_last_mean`
  - `dual_mlp`
  - `freeze24`
- 当 `M3` 激活时：
  - 在相同 staged backbone / head 之上加入 `A-specific anti-collapse objective`

#### Optional appendix branch: family-aware co-training
- 仅作为 `A1` 子命题：
  - 相似语言共同 warmup 是否能减少跨语言梯度冲突？
- 只允许在 `M3` 主线收口后做一次干净确认；
- 不作为论文主方法默认流程。

#### Optional analysis branch: target adaptation
- 仅作为附加分析问题：
  - 一个统一 checkpoint 之后，是否还需要 target-specific adaptation？
- 不作为论文主方法默认流程。

#### Direct Stage2 baseline（必须有）
- 训练设置：从随机初始化或 base checkpoint 直接上 `gated_last_mean + dual_mlp + freeze24`，并保持与 staged 主线相同的固定 mixing 规则
- 作用：回答“为什么不能一开始就用 Stage2 recipe？”
- 若该路径更不稳定，则支持两阶段设计的必要性

#### Stage1 -> Stage2 checkpoint 继承约束（必须写清）
- Stage1 的 `last_token + linear` 头部形状，与 Stage2 的 `gated_last_mean + dual_mlp` 不兼容
- 因此 Stage2 只能继承 backbone 与 LoRA 权重，不能直接整模型继承 Stage1 head
- Stage2 的 pooling/head 应从头随机初始化，并保留 warmup 用于让新 readout 追赶已学到基础 VA 几何的 backbone

---

## 4. 论文摘要式 narrative

### 4.1 摘要式 narrative（中文版）

现有 small multilingual LLM 在情感维度回归任务上，通常沿用生成式输出或单数据集微调范式，缺少一条能够在统一多语言设置下稳定增强连续回归能力的训练流程。本文针对这一缺口，提出一条面向 small decoder LLM 的 weakness-driven unified pipeline，将模型从文本生成器重塑为连续 VA regressor。该方法的主线不依赖针对单一数据集的特化配方，而是围绕三个系统弱点组织：用 `unified regression interface` 修复生成式接口与连续回归目标之间的 mismatch，用 `Stage1 -> Stage2` staged optimization 先形成 multilingual VA geometry 再进行 hardening，并用 `A-specific anti-collapse objective` 专门缓解 A 维度 underfitting / collapse。相似语言共同训练只被保留为 appendix-level 的 `family-aware co-training` 子命题，而不是当前主方法的默认组成部分。我们的目标不是堆叠更多 recipe，而是建立一条可复现、可解释、可迁移的 unified training pipeline，并用最小但完整的实验矩阵回答这三个 failure modes 是否真的被修复。

### 4.2 Abstract-style narrative（英文草稿）

Small multilingual decoder LLMs are often optimized for affective prediction either as text generators or via dataset-specific finetuning, leaving a more fundamental question unanswered: can they be trained as a unified multilingual model for continuous valence-arousal regression through a reproducible, weakness-driven pipeline? We address this gap by organizing the training process around three systematic failure modes rather than around recipe search. Our mainline combines a unified regression interface to replace token-level numeric generation, a staged optimization procedure that first forms multilingual VA geometry and then performs hardening, and an A-specific anti-collapse objective to target the persistent weakness on the arousal dimension. This design explicitly avoids treating family-aware training as a default core module; instead, similar-language co-training is kept as an appendix-level hypothesis to be validated only after the M1/M2/M3 mainline is closed. The goal is not to accumulate dataset-specific tricks, but to derive a unified training pipeline whose components are each tied to a concrete failure mode and validated by minimal but hypothesis-aligned experiments.

### 4.3 Recommended contribution statements

1. We identify a structural mismatch between generative multilingual LLMs and continuous VA regression.
2. We propose a weakness-driven unified pipeline that combines a regression interface with staged optimization.
3. We introduce arousal-specific anti-collapse supervision as the key missing module for closing the remaining gap on the A dimension.
4. We treat similar-language co-training as an appendix-level hypothesis rather than inflating it into an unsupported core claim.

---

## 5. 方法图结构说明

### 5.1 方法图主图（论文图 1）

```text
DimABSA multilingual training sets
        │
        ├─ sample-level loading
        └─ aspect-level expansion
                │
                ▼
Aspect-conditioned rendering
(text + aspect + optional metadata)
                │
                ▼
Tokenizer / truncation / batching
                │
                ▼
Small decoder LLM backbone
(Qwen3-8B-Base main backbone)
                │
                ├─ LoRA
                ├─ partial freeze
                └─ gradient checkpointing
                │
                ▼
Hidden states
                │
                ▼
Regression-friendly pooling
(last_token / gated_last_mean)
                │
                ▼
VA prediction head
(linear / dual-head MLP)
                │
                ▼
Continuous VA losses
(Huber/MSE + normalization-aware training)
                │
                ▼
Unified multilingual checkpoint
                │
                ▼
Per-dataset evaluation
(dev/test over multiple languages and domains)
```

### 5.2 两阶段训练图（论文图 2）

```text
Stage1: Unified multilingual warmup
  Input: all search-group datasets
  Goal: learn base multilingual VA geometry
  Default mixing: uniform
  Output: shared multilingual checkpoint

Stage2: Unified multilingual hardening
  Input: same multilingual training pool
  Optimization upgrades:
    - gated_last_mean pooling
    - dual-head regression head
    - freeze24
    - A-specific anti-collapse objective (M3 branch)
  Goal: strengthen continuous multilingual regression ability
  Output: final unified multilingual checkpoint

Appendix branch:
  family-grouped Stage1 / family-aware co-training
  (A1 only, after M3 closes)

Optional analysis branch:
  target-specific adaptation
  (analysis only, not the default mainline)
```

### 5.3 图中每个模块要表达的学术含义

| 模块 | 要表达的意思 | 对应主线 |
|---|---|---|
| Unified regression interface | LLM 必须从 token generation 切换到连续回归接口 | M1 |
| Unified multilingual warmup | 先形成基础 VA geometry，再进入 harder regression setup | M2 |
| Regression-friendly pooling/head | Stage2 的收益来自连续回归友好的 readout，而不是 dataset trick | M2 |
| A-specific anti-collapse objective | 专门处理 A 维度相关性低、方差不足、易塌缩的问题 | M3 |
| Family-aware co-training | 只作为 appendix-level 子命题，测试相似语言共同 warmup 是否减少冲突 | A1 |
| Unified checkpoint evaluation | 评价重点是整体 multilingual ability，而不是单数据集局部最优 | M1 / M2 / M3 |
| Optional target adaptation | 只作为补充分析，回答是否仍需 dataset-specific adaptation | supporting analysis |

### 5.4 推荐图注写法

> We optimize small multilingual decoder LLMs as continuous VA regressors through a weakness-driven unified pipeline. The mainline combines a regression interface, staged multilingual hardening, and arousal-specific supervision, while similar-language co-training is treated only as an appendix-level validation branch rather than as a default core module.

---

## 6. Paper-only 实验矩阵：3 个主实验 + 1 个附加实验

从这一版开始，主实验不再按 recipe family 展开，而只按 weakness 展开。

### 6.1 主实验 M1：W1 / Generation-to-regression mismatch

| Item | 内容 |
|---|---|
| Weakness | 生成式数值输出不适合连续 VA |
| Mechanism | 用统一回归接口替代 token generation |
| Module | `unified regression interface` |
| Minimal contrast | `prompt generation` vs `optimized regression pipeline` |
| Validation datasets | `eng_restaurant`, `zho_laptop`, `jpn_hotel` |
| Primary metrics | `RMSE_VA`, `PCC_macro`, `CCC_macro`, `unparsable_rate` |
| Stop rule | 一旦生成式出现高 `unparsable_rate` 或显著差于回归式，即停止扩 prompt 变体 |
| Current status | 已有 `zho_laptop`、`jpn_hotel` prompt baseline 结果；只补最少对照，不再扩展 |

### 6.2 主实验 M2：W2 / Optimization instability

| Item | 内容 |
|---|---|
| Weakness | direct hardening 前，VA geometry 尚未形成，训练不稳 |
| Mechanism | 先做 unified warmup，再做 stronger hardening |
| Module | `Stage1 -> Stage2` |
| Minimal contrast | `Direct Stage2` vs `Stage1 -> Stage2` |
| Validation datasets | `eng_restaurant`, `deu_politics`, `eng_environmental_protection` |
| Primary metrics | `RMSE_VA`, `PCC_macro`, `CCC_macro`, epoch-wise stability |
| Stop rule | 只要 staged 在多数代表集稳定优于 direct，即停止继续扩 stage 变体 |
| Current status | `eng_restaurant` 已支持 staged 优于 direct；其余代表集继续补最小对照 |

### 6.3 主实验 M3：W3 / Arousal underfitting

| Item | 内容 |
|---|---|
| Weakness | A 维度相关性长期弱于 V，存在 collapse / under-dispersion 风险 |
| Mechanism | 给 A 维度单独加 anti-collapse 约束 |
| Module | `distribution matching on A`（第一优先）；必要时再上 `ordinal + ranking` |
| Minimal contrast | `base staged pipeline` vs `base + anti-collapse(A)` |
| Validation datasets | `jpn_hotel`, `eng_environmental_protection`, `deu_politics` |
| Primary metrics | `rmse_a`, `pcc_a`, `ccc_a`, `pred_std_a`, `target-pred std gap` |
| Stop rule | 若 `pcc_a / ccc_a` 无稳定提升，则不再把 A-specific module 写成主方法 |
| Current status | 已完成最小接入与 pilot；当前证据为 `mechanism works but objective not yet sufficient`，因此所有新增实验预算都集中到 `M3-v2` |

### 6.4 附加实验 A1：W4 / Multilingual interference appendix

| Item | 内容 |
|---|---|
| Weakness | multilingual mixed regression 可能存在跨语言梯度冲突 |
| Mechanism | 相似语言共同 warmup 可能减少冲突并形成更稳定的局部 affect geometry |
| Module | `family-aware co-training`（首选 `family-grouped Stage1`，代理实现为 `family-aware sampling / weighting`） |
| Minimal contrast | `uniform Stage1 -> fixed Stage2` vs `family-grouped Stage1 -> fixed Stage2` |
| Validation datasets | `zho_laptop`, `jpn_hotel`, `deu_politics`, `eng_environmental_protection` |
| Primary metrics | `RMSE_VA`, `CCC_macro`, across-dataset variance |
| Stop rule | 若 clean 同底座下不稳定胜出，则降级为 appendix 里的 negative / mixed evidence |
| Current status | 后置为 appendix 级确认；只有在 `M3` 主线收口后才启动 |

### 6.5 主实验执行优先级

1. **冻结 M1**：保留最小 prompt 失败证据，不再投新增预算。
2. **冻结 M2**：以当前 `mixed but positive` 证据作为阶段性结论，不再扩更多 stage 变体。
3. **集中推进 M3**：把所有新增实验预算都投入 `M3-v2`，只回答一个问题：为什么 A 维度改善尚未转化成更好的整体 `RMSE_VA`？
4. **最后确认 A1**：只有在 `M3` 闭合后，才做一次 `uniform Stage1` vs `family-grouped Stage1` 的 appendix-level 确认对照。
5. **最终评估**：只在 `M1/M2/M3` 主线闭合后执行 strict test 与 external eval。

### 6.6 论文可接受的主 claim 边界

- 若只完成 **M1 + M2**，可以主张：
  - small LLM 在 VA 上的主要问题不是参数量，而是接口错配与优化不稳。
- 若 **M3** 也成立，才可以主张：
  - 我们提出了一条完整修复 small LLM 三类系统弱点的 unified pipeline。
- 若 **M3** 最终只得到 negative / mixed evidence，则正文应明确写出：
  - A 维度仍是 unified small-LLM VA regression 的未闭合缺口。
- **A1** 无论结果如何，都只作为 appendix-level claim；在 `M3` 闭合前不应继续消耗新增主线预算。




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


## 7. 实验表格模板

### 7.1 主实验总表模板

| Track | Weakness | Module | Minimal contrast | Datasets | Primary metrics | Claim supported | Result summary |
|---|---|---|---|---|---|---|---|
| M1 | W1: generation-to-regression mismatch | unified regression interface | prompt generation vs optimized regression | representative 3 datasets | `RMSE_VA`, `PCC_macro`, `CCC_macro`, `unparsable_rate` | interface mismatch is real | TBD |
| M2 | W2: optimization instability | Stage1 -> Stage2 | direct vs staged | representative 3 datasets | `RMSE_VA`, `PCC_macro`, `CCC_macro`, stability diagnostics | staged optimization is necessary | TBD |
| M3 | W3: arousal underfitting | anti-collapse(A) | base vs base + anti-collapse(A) | representative 3 datasets | `rmse_a`, `pcc_a`, `ccc_a`, `pred_std_a` | A-specific module is necessary | TBD |
| A1 | W4: multilingual interference | family-aware co-training | `uniform Stage1 -> fixed Stage2` vs `family-grouped Stage1 -> fixed Stage2` | clean same-Stage1 datasets | `RMSE_VA`, `CCC_macro`, variance | appendix-only evidence | TBD |

### 7.2 模块验证模板

| Weakness | Observation | Mechanism | Module | Before | After | Primary signal | Decision |
|---|---|---|---|---|---|---|---|
| W1 | `unparsable_rate` / poor numeric fidelity | regression instead of generation | unified regression interface | prompt baseline | optimized regression | `RMSE_VA` + `unparsable_rate` | keep / drop |
| W2 | direct hardening unstable | staged geometry formation | Stage1 -> Stage2 | direct_stage2 | staged | dev RMSE + epoch stability | keep / drop |
| W3 | `pcc_a << pcc_v` / low `pred_std_a` | A-specific anti-collapse supervision | dist-match / ordinal-rank | base pipeline | base + A module | `pcc_a`, `ccc_a`, `pred_std_a` | keep / drop |
| W4 | cross-language interference suspected | similar-language co-training during warmup | family-aware co-training | `uniform Stage1 -> fixed Stage2` | `family-grouped Stage1 -> fixed Stage2` | macro RMSE + variance | appendix only / promote |

### 7.3 当前主线判定模板

| Module | Enters main pipeline? | Required evidence | Current status |
|---|---|---|---|
| unified regression interface | yes | M1 成立 | established |
| Stage1 -> Stage2 | yes | M2 成立 | partially established |
| A-specific anti-collapse objective | pending | M3 成立 | pilot implemented; needs `M3-v2` confirmation |
| family-aware co-training | appendix by default | A1 clean evidence must be stable after M3 closes | postponed |


### 7.2A 历史归档：M2 / A1 收敛前对照（2026-03-11）

> **Archive label**: `historical archive / not budget-driving`  
> **Use rule**: retained only for provenance and result traceability; do not use these tables to define the current mainline or allocate new experiment budget.

> 说明：以下表格保留为收敛前的历史 run 记录，不再定义当前主线，也不再决定新增实验预算；当前新增预算只服务 `M3-v2`，`A1` 将在 `M3` 闭合后再做 appendix 级确认。

| Group | Setting | Run Dir | Best Dev RMSE_VA | Final RMSE_VA | PCC_V | PCC_A | Interpretation | Archive status |
|---|---|---|---:|---:|---:|---:|---|---|
| H2-A | Direct Stage2 + `family_gated_dual_f24` | `outputs/runs/20260310_112820_direct_stage2_20260310_112801_eng_restaurant_family_gated_dual_f24_seed42` | 0.970657 | 0.965901 | 0.913406 | 0.719646 | 直接进入 Stage2 明显更弱 | `historical archive / not budget-driving` |
| H2-B / H4-C | Stage1 -> Stage2 + `family_gated_dual_f24` | `outputs/runs/20260310_143132_smallllm2_20260310_112801_eng_restaurant_family_gated_dual_f24_s2_seed42` | 0.862667 | 0.895850 | 0.916309 | 0.731847 | 当前最佳主配方 | `historical archive / not budget-driving` |
| H4-A | Stage1 -> Stage2 + `uniform_gated_dual_f24` | `outputs/runs/20260310_141936_smallllm2_20260310_112801_eng_restaurant_uniform_gated_dual_f24_s2_seed42` | 0.865012 | 0.900976 | 0.915918 | 0.728802 | 略弱于 family | `historical archive / not budget-driving` |
| H4-B | Stage1 -> Stage2 + `domain_aware_gated_dual_f24` | `outputs/runs/20260310_141953_smallllm2_20260310_112801_eng_restaurant_domain_aware_gated_dual_f24_s2_seed42` | 0.865012 | 0.900976 | 0.915918 | 0.728802 | 与 uniform 持平 | `historical archive / not budget-driving` |

> **Archive note**: retained only as a pre-convergence reference for M2/A1; do not use this table to drive any new experiment budget.

### 7.2A-Strict 历史归档：两阶段 vs official best 严格 test（2026-03-12）

> **Archive label**: `historical archive / not budget-driving`  
> **Use rule**: retained only for provenance and result traceability; do not use these tables to define the current mainline or allocate new experiment budget.

> 口径说明：
> - 本表只使用已经冻结的两阶段 checkpoint，并在不改超参的前提下执行一次 `test` 评估。
> - Track A 的 `official best` 取 `GPT-OSS 120B`；Track B 的 `official best` 取 `Llama-3.3 70B`，统一来源于 `project/docs/OFFICIAL_PAPER_BENCHMARK_TABLES.md`。
> - 本轮 strict test 评估前已修复 PEFT/LoRA checkpoint 加载问题，避免出现“head 已加载但 backbone adapter 未恢复”的失真评估。

| Dataset | Two-stage checkpoint | Strict Test RMSE_VA | Official best | Δ vs official | Test PCC_macro | Test CCC_macro | Archive status |
|---|---|---:|---:|---:|---:|---:|---|
| `eng_restaurant` | `outputs/runs/20260311_193055_smallllm2_20260311_181658_eng_restaurant_family_gated_dual_f12_s2_seed42` | 1.439643 | 1.4605 | **-1.4%** | 0.752663 | 0.626845 | `historical archive / not budget-driving` |
| `zho_laptop` | `outputs/runs/20260309_051212_smallllm2_wave_m1b_zho_zho_laptop_family_gated_dual_s2_seed42` | 0.655912 | 0.8032 | **-18.3%** | 0.837657 | 0.789031 | `historical archive / not budget-driving` |
| `jpn_hotel` | `outputs/runs/20260308_042418_smallllm3_clean_20260308_034229_e1_jpn_hotel_e1_jpn_hotel_s2_seed42` | 0.651478 | 0.7188 | **-9.4%** | 0.849210 | 0.844495 | `historical archive / not budget-driving` |
| `deu_politics` | `outputs/runs/20260308_044814_smallllm3_clean_20260308_034230_e3_deu_politics_e3_deu_politics_s2_seed42` | 1.428777 | 1.4150 | +1.0% | 0.729015 | 0.688468 | `historical archive / not budget-driving` |
| `eng_environmental_protection` | `outputs/runs/20260309_162937_smallllm2_wave_m1c_env_eng_environmental_protection_family_gated_dual_f24_s2_seed42` | 1.743178 | 1.4680 | +18.7% | 0.578487 | 0.527067 | `historical archive / not budget-driving` |
| **Mean (5 datasets)** | - | **1.1838** | **1.1731** | +0.9% | - | - | `historical archive / not budget-driving` |

> **Archive note**: retained only as a historical strict-test snapshot; current budget decisions must follow the active M1/M2/M3 mainline instead.

### 7.2A-Strict-3Way 历史归档：两阶段 / D36 / official best 三方对比（2026-03-12）

> **Archive label**: `historical archive / not budget-driving`  
> **Use rule**: retained only for provenance and result traceability; do not use these tables to define the current mainline or allocate new experiment budget.

| Dataset | 两阶段 strict test | D36 | Official best | 三方结果 | Archive status |
|---|---:|---:|---:|---|---|
| `eng_restaurant` | `1.4396` | `1.3442` | `1.4605` | `D36` 最好；两阶段 **优于 official 1.4%**，但 **落后 D36 7.1%** | `historical archive / not budget-driving` |
| `zho_laptop` | `0.6559` | `0.6441` | `0.8032` | `D36` 最好；两阶段 **优于 official 18.3%**，且 **仅落后 D36 1.8%** | `historical archive / not budget-driving` |
| `jpn_hotel` | `0.6515` | `0.6427` | `0.7188` | `D36` 最好；两阶段 **优于 official 9.4%**，且 **仅落后 D36 1.4%** | `historical archive / not budget-driving` |
| `deu_politics` | `1.4288` | `1.3315` | `1.4150` | `D36` 最好；两阶段 **落后 official 1.0%**，也 **落后 D36 7.3%** | `historical archive / not budget-driving` |
| `eng_environmental_protection` | `1.7432` | `1.6120` | `1.4680` | `Official best` 最好；`D36` 与两阶段都落后，其中两阶段 **落后 official 18.7%**、**落后 D36 8.1%** | `historical archive / not budget-driving` |

> **Archive note**: retained only as a historical comparison snapshot against `D36` and `official best`; it is not a budget-driving section.

### 7.2B 历史归档：M1 / readout 收敛前对照（2026-03-12）

> **Archive label**: `historical archive / not budget-driving`  
> **Use rule**: retained only for provenance and result traceability; do not use these tables to define the current mainline or allocate new experiment budget.

| Group | Setting | Run Dir / Output | Best Dev RMSE_VA | Final RMSE_VA | PCC_V | PCC_A | CCC_V | CCC_A | Unparsable Rate | Interpretation | Archive status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| H1-A | Prompt generation | `outputs/prompt_baselines/eng_restaurant/prompt_baseline_dev_qwen3_5-plus_metrics.json` | - | 0.929244 | 0.947764 | 0.749456 | 0.932285 | 0.675071 | 0.044118 | 生成式可用，但有解析失败风险 | `historical archive / not budget-driving` |
| H1-B | `family_linear` | `outputs/runs/20260311_193527_smallllm2_20260311_181658_eng_restaurant_family_linear_s2_seed42` | 1.113545 | 1.113545 | 0.854736 | 0.611197 | - | - | - | 最弱回归式 baseline | `historical archive / not budget-driving` |
| C1 | `family_gated_dual` | `outputs/runs/20260311_194554_smallllm2_20260311_181658_eng_restaurant_family_gated_dual_s2_seed42` | 0.904765 | 0.902002 | 0.929663 | 0.720489 | - | - | - | gated + dual 相比 linear 大幅改善 | `historical archive / not budget-driving` |
| C2 | `family_gated_dual_f12` | `outputs/runs/20260311_193055_smallllm2_20260311_181658_eng_restaurant_family_gated_dual_f12_s2_seed42` | 0.894011 | 0.891396 | 0.920293 | 0.744673 | - | - | - | `freeze12` 继续提升 | `historical archive / not budget-driving` |
| C2 | `family_gated_dual_f24` | `outputs/runs/20260311_193154_smallllm2_20260311_181658_eng_restaurant_family_gated_dual_f24_s2_seed42` | 0.862667 | 0.895850 | 0.916309 | 0.731847 | - | - | - | 当前最佳结构配置 | `historical archive / not budget-driving` |

> **Archive note**: retained only as an early M1/readout snapshot; keep for provenance, but do not treat it as current mainline evidence or budget guidance.

### 7.3 Unified checkpoint 多数据集评估模板

| Dataset | Language | Domain | Dev RMSE | Dev CCC | Test RMSE | Test CCC | In training recipe search? | In final training? | Notes |
|---|---|---|---:|---:|---:|---:|---|---|---|
| jpn_hotel | jpn | hotel | TBD | TBD | TBD | TBD | yes | yes | |
| eng_restaurant | eng | restaurant | TBD | TBD | TBD | TBD | yes | yes | |
| deu_politics | deu | politics | TBD | TBD | TBD | TBD | yes | yes | |
| eng_laptop | eng | laptop | TBD | TBD | TBD | TBD | yes | yes | |
| zho_laptop | zho | laptop | TBD | TBD | TBD | TBD | yes | yes | |
| ukr_restaurant | ukr | restaurant | TBD | TBD | TBD | TBD | yes | yes | |
| zho_restaurant | zho | restaurant | TBD | TBD | TBD | TBD | yes | yes | |
| eng_environmental_protection | eng | environmental_protection | TBD | TBD | TBD | TBD | yes | yes | |

### 7.4 External generalization 模板

| Dataset | Language | Domain | Included in training? | Dev RMSE | Dev CCC | Test RMSE | Test CCC | Generalization conclusion |
|---|---|---|---|---:|---:|---:|---:|---|
| rus_restaurant | rus | restaurant | no | TBD | TBD | TBD | TBD | TBD |
| tat_restaurant | tat | restaurant | no | TBD | TBD | TBD | TBD | TBD |
| pcm_politics | pcm | politics | no | TBD | TBD | TBD | TBD | TBD |
| swa_politics | swa | politics | no | TBD | TBD | TBD | TBD | TBD |
| zho_environmental_protection | zho | environmental_protection | no | TBD | TBD | TBD | TBD | TBD |

### 7.5 Supporting analysis 模板

| Analysis | Base checkpoint | Extra component | Datasets | Metric change | Interpretation |
|---|---|---|---|---:|---|
| Target adaptation | unified final checkpoint | target-specific Stage3 | selected datasets | ΔRMSE / ΔCCC | optional or necessary? |
| Teacher enhancement | unified final checkpoint | delayed teacher | selected datasets | ΔRMSE / ΔCCC | extra gain or not? |
| Calibration | unified final checkpoint | post-hoc calibration | selected datasets | ΔRMSE / ΔCCC | stable post-processing or not? |

### 7.6 Collapse / mean-regression 诊断模板

| Setting | Pred mean(V) | Pred std(V) | Pred mean(A) | Pred std(A) | CCC(V) | CCC(A) | Diagnosis |
|---|---:|---:|---:|---:|---:|---:|---|
| Prompt baseline | TBD | TBD | TBD | TBD | TBD | TBD | with unparsable-rate report |
| Linear baseline | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Unified final | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

---

## 8. 项目出发点与目标

### 8.1 项目出发点

本项目的出发点不是“把某个数据集做到最好”，而是解决一个更稳定、可迁移、可复现的研究问题：

> **能否提出一条面向 small multilingual decoder LLM 的统一训练 pipeline，使其在连续 VA 回归任务上稳定逼近甚至接近 SOTA / official-best 水平，并且在未来更换 backbone 后仍然可复用？**

这意味着项目的主目标从一开始就不是 dataset-specific tuning，而是：
- 找到 small LLM 在连续回归上失效的根本原因；
- 找到能跨语言、跨领域成立的统一训练原则；
- 把这些原则固化为一条可复用的训练 recipe，而不是一组零散技巧。

### 8.2 项目目标

当前阶段的目标必须写清为三层：

1. **方法目标**
   - 把 small multilingual LLM 从 token-based generator 变成 regression-friendly VA predictor。
2. **系统目标**
   - 训练一个统一 multilingual checkpoint，而不是每个数据集各训一套方法。
3. **结果目标**
   - 在多个代表数据集上稳定达到或接近 official-best，并尽量逼近 D36。

### 8.3 不允许偏离主线的做法

下面这些做法会让论文主线讲不通，因此默认不进入主线：
- 为单一语言 / 单一数据集单独设计 recipe；
- 根据 `test` 结果反向调参；
- 在没有明确 hypothesis 的前提下叠加经验性 trick；
- 不再把 `uniform / domain-aware / family-aware` 当成多配方搜索轴；若研究 W4，只允许做 `uniform Stage1 -> fixed Stage2` vs `family-grouped Stage1 -> fixed Stage2` 的单一机制对照；
- 把 target adaptation / teacher / calibration 直接写成主方法主体。

---


## 9. 一句话总结

这篇论文和后续实验都必须围绕同一个核心目标组织：

> 我们不是在为不同数据集分别找最优技巧，而是在寻找一条由 research gap 推导出来、能够整体增强 small multilingual LLM 连续 VA 回归能力的统一训练 pipeline。


