# Translation-Pivot VA Alignment: Training Diagram + Loss Diagram

**版本**: 2026-03-21  
**用途**: 把“用翻译辅助 small multilingual LLM 对齐 VA 几何”的想法落成一个可执行的训练设计。  
**定位**: 这是一个新的跨语言对齐模块草案，不替代当前 `W1/W2/W3` 主线；更适合先作为 `W4` 风格的 appendix / side-branch 机制验证。

---

## 0. 一句话定义

> 对每条非英语样本，额外构造一个冻结翻译器生成的英文 pivot 视角；训练时让**原文视角**与**翻译视角**共享同一个 VA regressor，并通过监督损失 + 一致性损失，把它们拉到同一套 affect geometry。

关键边界：

- **不训练翻译模型本身**
- **不让翻译文本替代原文**
- **测试时默认仍只用原文视角**
- 翻译分支首先是**训练时对齐正则项**，不是推理时强制输入

### 0.1 2026-03-21 当前代码实现状态

这份文档现在已经和当前 repo 实现对齐，不再只是概念草图。

当前已落地的模块包括：

- `src/data/translation_sidecar.py`
  - 加载 translation-pivot sidecar
  - 按 sample key / legacy key 查找
  - 输出 coverage audit
- `src/data/datamodule.py`
  - 保留原有 source 分支
  - 为 pivot 分支新增：
    - `pivot_input_ids`
    - `pivot_attention_mask`
    - `pivot_mask`
    - `pivot_weight`
- `src/train/train_small_llm_va.py`
  - 已接入：
    - pivot supervised loss
    - prediction consistency loss
    - feature consistency loss
    - step 级 eval/save
    - 旧 step checkpoint 自动淘汰
- `scripts/select_macro_dev_checkpoint.py`
  - 已支持 `checkpoint_stepXXXXXX.pt`
  - 也仍兼容 `checkpoint_epochX.pt`
- `scripts/translation_pivot/audit_sidecar.py`
  - 可直接对 YAML + sidecar 跑命中率检查
- `scripts/experiments/qwen3_w123_main_table/translation_pivot/`
  - 已提供可直接跑的 Stage1 / Stage2 pilot YAML

当前实现有两个刻意保守的工程约束：

1. **pivot 分支默认只对非英语且 sidecar 命中的样本激活**
2. **现阶段 `W3` 的 A-specific loss 仍只加在 source 分支**
   - 先验证 translation-pivot 本身是否有正信号
   - 避免 pivot 分支过度抹平 A 的强度结构

---

## 1. Weakness -> Mechanism -> Module -> Validation

| Item | 内容 |
|---|---|
| **Weakness** | 小样本、多语言、不同脚本下，模型难以把不同语言中的 aspect-level affect 表达对齐到同一套连续 VA 几何 |
| **Mechanism** | 冻结翻译器把不同语言映射到统一的英文 pivot 语义空间；原文保留细粒度情绪线索，翻译视角提供跨语言共享锚点 |
| **Module** | `translation-pivot dual-view alignment`：原文分支 + 翻译分支 + 预测/特征一致性约束 |
| **Validation** | `base W2/W3` vs `+translation-pivot alignment`，重点看非英语集 `RMSE_VA / PCC_A / std_gap_a` 是否改善，且英语集不明显退化 |

---

## 2. 符号定义

对一个 aspect-level 样本 `i`：

- 原始样本：`(text_i, aspect_i, lang_i, domain_i, y_i)`
- 标签：`y_i = [v_i, a_i]`
- 翻译 sidecar：
  - `text_i^en`: 原文翻译成英语后的句子
  - `aspect_i^en`: aspect 翻译成英语后的短语
  - `c_i^mt`: 翻译置信度，范围在 `[0, 1]`

构造两个输入视角：

- 原文视角输入：`x_i^src`
- 英文 pivot 视角输入：`x_i^piv`

共享模型：

- 编码器 / backbone：`f_theta(.)`
- pooling：`pool(.)`
- 回归头：`g_phi(.)`

得到：

- `z_i^src = pool(f_theta(x_i^src))`
- `z_i^piv = pool(f_theta(x_i^piv))`
- `p_i^src = g_phi(z_i^src) = [vhat_i^src, ahat_i^src]`
- `p_i^piv = g_phi(z_i^piv) = [vhat_i^piv, ahat_i^piv]`

翻译激活掩码：

- `m_i = 1(lang_i != eng) * 1(sidecar exists)`

实际翻译权重：

- `w_i^mt = m_i * clip(c_i^mt, c_min, 1.0)`

其中 `c_min` 推荐先设为 `0.3`，避免低置信度翻译完全失效或过强干扰。

---

## 3. 训练图

### 3.1 主训练流程图

```mermaid
flowchart TD
    A[Aspect-level sample\ntext, aspect, lang, domain, gold VA] --> B[Source-view renderer]
    A --> C[Frozen translation sidecar\ntext_en, aspect_en, mt_conf]

    B --> D[x_src:\nLanguage + Domain + Aspect + Original Text]
    C --> E[Pivot-view renderer]
    E --> F[x_piv:\nSource-Language + Pivot-Language=English\nAspect_en + Text_en]

    D --> G[Shared tokenizer]
    F --> G

    G --> H1[Shared backbone f_theta]
    G --> H2[Shared backbone f_theta]

    H1 --> I1[Shared pooling]
    H2 --> I2[Shared pooling]

    I1 --> J1[z_src]
    I2 --> J2[z_piv]

    J1 --> K1[Shared VA head g_phi]
    J2 --> K2[Shared VA head g_phi]

    K1 --> L1[p_src = vhat_src, ahat_src]
    K2 --> L2[p_piv = vhat_piv, ahat_piv]

    L1 --> M[Supervised loss on source]
    L2 --> N[Supervised loss on pivot]
    L1 --> O[Prediction consistency]
    L2 --> O
    J1 --> P[Feature consistency]
    J2 --> P
    L1 --> Q[Optional W3 A-loss]
    L2 --> Q

    M --> R[Total loss]
    N --> R
    O --> R
    P --> R
    Q --> R
```

### 3.2 文字版训练图

```text
raw sample
  -> original view render
  -> frozen translator / cached sidecar
      -> english pivot view render

original view --------------------\
                                   -> shared tokenizer -> shared backbone -> shared pooling -> shared VA head -> p_src
pivot translation view -----------/

use p_src with gold label
use p_piv with same gold label
force p_src and p_piv to be close
force z_src and z_piv to be close
optionally keep W3 arousal loss on one or both branches
sum all losses -> backprop once
```

---

## 4. 输入构造图

### 4.1 原文视角

推荐 prompt 形态：

```text
You are a multilingual valence-arousal regression backbone.
Language: {lang}
Domain: {domain}
Aspect: {aspect}
Text: {text}
Predict a hidden representation for continuous affect regression.
```

### 4.2 Pivot 视角

推荐 prompt 形态：

```text
You are a multilingual valence-arousal regression backbone.
Source-Language: {lang}
Pivot-Language: English
Domain: {domain}
Aspect-English: {aspect_en}
Text-English: {text_en}
Predict a hidden representation for continuous affect regression.
```

### 4.3 为什么 aspect 也要翻译

如果只翻译 `text` 而不翻译 `aspect`，会出现：

- 英文文本 + 原语言 aspect 的语言不匹配
- 模型难以把 pivot 视角当成真正统一的英文语义空间
- aspect-conditioned VA 回归会被额外噪声污染

所以推荐 sidecar 至少缓存：

```json
{
  "id": "...",
  "aspect_index": 0,
  "lang": "jpn",
  "text_en": "...",
  "aspect_en": "...",
  "mt_conf": 0.86
}
```

### 4.4 当前实现接受的 sidecar 键

当前 loader 优先接受下面这组字段：

```json
{
  "sample_key": "jpn::hotel26_aspect_va_train_1::0",
  "text_en": "...",
  "aspect_en": "...",
  "mt_conf": 0.92
}
```

如果没有 `sample_key`，也支持 fallback 形式：

```json
{
  "id": "...",
  "aspect_index": 0,
  "lang": "jpn",
  "text_en": "...",
  "aspect_en": "...",
  "mt_conf": 0.92
}
```

兼容别名：

- `pivot_text` / `text_pivot`
- `pivot_aspect` / `aspect_pivot`
- `confidence` / `score`

---

## 5. 损失函数图

### 5.1 损失函数总图

```mermaid
flowchart TD
    A1[p_src, gold y] --> B1[L_src]
    A2[p_piv, gold y, w_mt] --> B2[L_piv]
    A3[p_src, p_piv, w_mt] --> B3[L_cons_pred]
    A4[z_src, z_piv, w_mt] --> B4[L_cons_feat]
    A5[a-branch outputs, gold a] --> B5[Optional L_A]

    B1 --> C[L_total]
    B2 --> C
    B3 --> C
    B4 --> C
    B5 --> C
```

### 5.2 具体公式

#### 1. 原文监督损失

```text
L_src = Huber(p_i^src, y_i)
```

这是主损失，始终存在。

#### 2. Pivot 监督损失

```text
L_piv = w_i^mt * Huber(p_i^piv, y_i)
```

含义：

- 翻译视角也必须预测相同的 `VA`
- 但只对非英语且有 sidecar 的样本生效
- 权重由翻译置信度控制

#### 3. 预测一致性损失

```text
L_cons_pred = w_i^mt * SmoothL1(p_i^src, p_i^piv)
```

含义：

- 约束两个视角最终输出的 VA 靠近
- 这是最直接的“跨语言输出对齐”约束

#### 4. 表示一致性损失

```text
L_cons_feat = w_i^mt * (1 - cosine(z_i^src, z_i^piv))
```

含义：

- 约束 backbone / pooling 提取到的情绪表示对齐
- 这是更靠近 representation 层的约束

#### 5. 可选的 W3 arousal loss

如果当前 run 同时启用 `W3`，则可以叠加：

```text
L_A = L_A(src branch) + w_i^mt * L_A(pivot branch)
```

其中 `L_A(.)` 可以是你们已有的：

- `arousal_anti_collapse`
- `arousal_quantile`
- 或两者组合

**当前实现口径**

当前 repo 里的实际代码更保守：

```text
L_A(current implementation) = L_A(src branch)
```

也就是说：

- `W3` 的 A-loss 目前只保留在 source 分支
- pivot 分支当前只承担：
  - supervised alignment
  - prediction consistency
  - feature consistency

#### 6. 总损失

```text
L_total
= L_src
+ λ_piv * L_piv
+ λ_pred * L_cons_pred
+ λ_feat * L_cons_feat
+ λ_A * L_A
```

推荐的 pilot 初值：

```text
λ_piv  = 0.5
λ_pred = 0.1
λ_feat = 0.05
λ_A    = follow current W3 setting
```

---

## 6. 损失函数结构图

```text
                              +-------------------+
                              |   gold y = [v,a]  |
                              +---------+---------+
                                        |
                    +-------------------+-------------------+
                    |                                       |
          +---------v---------+                   +---------v---------+
          |   source branch   |                   |   pivot branch    |
          | x_src -> z_src    |                   | x_piv -> z_piv    |
          | z_src -> p_src    |                   | z_piv -> p_piv    |
          +---------+---------+                   +---------+---------+
                    |                                       |
                    |                                       |
               Huber(p_src, y)                    w_mt * Huber(p_piv, y)
                    |                                       |
                    +-------------------+-------------------+
                                        |
                               supervised block
                                        |
                    +-------------------+-------------------+
                    |                                       |
      w_mt * SmoothL1(p_src, p_piv)          w_mt * (1 - cosine(z_src, z_piv))
                    |                                       |
             prediction alignment                    feature alignment
                    |                                       |
                    +-------------------+-------------------+
                                        |
                              optional W3 arousal block
                                        |
                                        v
                                   L_total
```

---

## 7. 推荐训练日程

### 7.1 Stage1 中的推荐用法

Stage1 的目标是建立基础 multilingual VA geometry，因此 translation-pivot 更适合在这里发力。

推荐：

1. `warmup` 前 `10%` steps 只开 `L_src`
2. warmup 结束后再逐步打开 `L_piv / L_cons_pred / L_cons_feat`
3. 先把 `λ_feat` 设小，避免过早把不同语言强行压得太近

建议的分段日程：

```text
phase 1: source-only warmup
  L = L_src

phase 2: source + pivot supervision
  L = L_src + λ_piv * L_piv

phase 3: full alignment
  L = L_src + λ_piv * L_piv + λ_pred * L_cons_pred + λ_feat * L_cons_feat
```

### 7.2 当前实现里的日程开关

当前代码不是按 epoch phase 手写切换，而是按 **optimizer update** 控制：

- `warmup_updates`
  - 在这之前不跑 pivot 分支
- `consistency_start_update`
  - 在这之前只开 source / pivot supervised
  - 到这个步数后再开 `L_cons_pred / L_cons_feat`

因此，当前真实训练日程是：

```text
if global_update < warmup_updates:
  L = L_src

if warmup_updates <= global_update < consistency_start_update:
  L = L_src + λ_piv * L_piv

if global_update >= consistency_start_update:
  L = L_src + λ_piv * L_piv + λ_pred * L_cons_pred + λ_feat * L_cons_feat
```

### 7.3 当前 pilot 默认日程

当前 YAML 模板里：

- Stage1:
  - `warmup_updates: 500`
  - `consistency_start_update: 1000`
- Stage2:
  - `warmup_updates: 300`
  - `consistency_start_update: 1000`

### 7.4 Stage2 中的推荐用法

Stage2 里如果已经有较强的 `W3` A-specific hardening，translation-pivot 不宜过重。

推荐：

- 保留 `L_src` 为主
- `L_piv` 可保留
- `L_cons_feat` 再减小一档
- 优先让 `W3` 修复 A collapse，不要让 pivot alignment 把情绪强度抹平

---

## 8. 训练 / 推理边界图

```mermaid
flowchart LR
    A[Training] --> B[Use source branch]
    A --> C[Use pivot branch]
    A --> D[Use consistency losses]
    E[Inference / test] --> F[Use source branch only]
    E --> G[Optional analysis: source+pivot ensemble]
```

默认评估规则：

- **主表 / test**: 只用原文视角
- **分析实验**: 可额外报告 `source-only` vs `source+pivot ensemble`

这样做的原因是：

- 主方法不依赖测试时翻译器
- 训练时用翻译帮助对齐，推理时保持简单干净
- 更容易证明翻译模块是在改善表示，而不是在推理阶段堆额外工具

---

## 9. 当前实现映射到现有代码

### 9.1 数据层

当前实现的 sidecar 缓存字段：

- `text_en`
- `aspect_en`
- `mt_conf`

当前 dataloader 里 source 分支保留原始字段：

- `input_ids`
- `attention_mask`

当前 dataloader 里 pivot 分支新增字段：

- `pivot_input_ids`
- `pivot_attention_mask`
- `pivot_mask`
- `pivot_weight`

其中：

- `pivot_mask=1`
  - 表示该样本真的命中了 sidecar，并且允许激活 pivot 分支
- `pivot_weight`
  - 是 `mt_conf` 下限裁剪后的结果
  - 训练时还会再和原有 `sample_weight` 相乘

### 9.2 模型层

当前 `SmallLLMRegressor` 已经有：

- `encode(...)`
- `head(...)`

因此 translation-pivot 不需要改 backbone 结构，只需要在 train loop 中做两次前向：

```text
z_src = model.encode(input_ids, attention_mask)
p_src = model.head(z_src)

z_piv = model.encode(pivot_input_ids, pivot_attention_mask)
p_piv = model.head(z_piv)
```

### 9.3 训练层

当前 `train_small_llm_va.py` 已新增：

- dual-view batch unpack
- `L_piv`
- `L_cons_pred`
- `L_cons_feat`
- translation pivot coverage audit 输出到：
  - `translation_pivot_audit.json`
- step checkpoint / eval：
  - `eval_every_updates`
  - `save_every_updates`
  - `max_step_checkpoints_to_keep`
- 当前日志 / metrics：
  - `epoch_X_translation_pivot_loss`
  - `epoch_X_translation_pred_consistency_loss`
  - `epoch_X_translation_feat_consistency_loss`
  - `best_update`
  - `num_optimizer_updates`

### 9.4 选点脚本

当前 `scripts/select_macro_dev_checkpoint.py` 已支持三种模式：

- `--kind epoch`
- `--kind step`
- `--kind auto`

其中 `auto` 会优先扫描：

- `checkpoint_stepXXXXXX.pt`

如果没有，再退回：

- `checkpoint_epochX.pt`

---

## 10. 当前已落地的 Pilot 配置

### 10.1 Stage1 pilot YAML

配置文件：

- `scripts/experiments/qwen3_w123_main_table/translation_pivot/search8_qwen3_translation_pivot_stage1.yaml`

当前默认超参：

```text
batch_size = 1
grad_accum = 8
lr = 8e-5
n_epochs = 4
warmup_ratio = 0.05
eval_every_updates = 1000
save_every_updates = 1000
max_step_checkpoints_to_keep = 6
```

translation-pivot 默认：

```text
λ_piv  = 0.5
λ_pred = 0.1
λ_feat = 0.05
warmup_updates = 500
consistency_start_update = 1000
```

### 10.2 Stage2 pilot YAML

配置文件：

- `scripts/experiments/qwen3_w123_main_table/translation_pivot/search8_qwen3_translation_pivot_stage2_ordinal.yaml`

当前默认超参：

```text
batch_size = 1
grad_accum = 8
lr = 1e-4
n_epochs = 3
warmup_ratio = 0.05
eval_every_updates = 1000
save_every_updates = 1000
max_step_checkpoints_to_keep = 6
```

translation-pivot 默认：

```text
λ_piv  = 0.3
λ_pred = 0.05
λ_feat = 0.02
warmup_updates = 300
consistency_start_update = 1000
```

同时保留：

- `W3 ordinal` source-branch hardening
- `freeze_until = 24`
- `gated_last_mean + dual_mlp`

### 10.3 Stage1 -> Stage2 衔接

Stage2 模板里：

- `pretrain_from: __STAGE1_RUN__`

正式开跑前，需要把它替换成真实的 Stage1 run 目录。

### 10.4 推荐 pilot target

- `ukr_restaurant`
- `deu_politics`
- `jpn_hotel`
- `zho_restaurant`

原因：

- 都是非英语集
- 都比英语集更能体现跨语言对齐是否有效
- 同时包含不同脚本与 domain

### 10.5 当前推荐的第一步：单数据集最小 pilot

在真正投入 `search8` unified 训练之前，当前更推荐先做一个**单数据集最小 pilot**：

- target: `jpn_hotel`
- 目标：只回答一个问题
  - **`pivot supervised` 本身有没有正信号？**

对应 4 组最小对照：

1. `W2 base`
   - `jpn_hotel_w2_base_minipilot.yaml`
2. `W2 + piv-only`
   - `jpn_hotel_w2_piv_sup_only_minipilot.yaml`
3. `W3 base`
   - `jpn_hotel_w3_base_minipilot.yaml`
4. `W3 + piv-only`
   - `jpn_hotel_w3_piv_sup_only_minipilot.yaml`

这里的 `piv-only` 指：

```text
λ_piv  > 0
λ_pred = 0
λ_feat = 0
```

也就是：

- 只开 `L_piv`
- 不开任何 consistency

这样做的原因是：

- 如果 `pivot supervised` 自身就没有正信号，
- 那么后续再往上叠 `L_cons_pred / L_cons_feat` 的价值很低，
- 还会额外引入更多调参空间和算力成本。

### 10.6 第一轮 `jpn_hotel` pilot 结果

已完成的 4 组结果如下：

| Setting | Run | best_dev_rmse_va | test_rmse_va | test_rmse_a | test_pcc_a | test_std_gap_a | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `W2 base` | `20260323_022733_jpn_hotel_w2_base_minipilot_seed42` | `1.036374` | `0.741602` | `0.396953` | `0.717403` | `0.158800` | weakest among the four |
| `W2 + piv-only` | `20260323_023855_jpn_hotel_w2_piv_sup_only_minipilot_seed42` | `0.906700` | `0.631739` | `0.371845` | `0.760655` | `0.086483` | clear positive signal |
| `W3 base` | `20260322_115740_jpn_hotel_w3_base_minipilot_seed42` | `0.911585` | `0.646034` | `0.374468` | `0.753222` | `0.103558` | strong baseline |
| `W3 + piv-only` | `20260323_022418_jpn_hotel_w3_piv_sup_only_minipilot_seed42` | `0.910417` | `0.661404` | `0.381353` | `0.743359` | `0.189278` | not promoted |

当前结论：

- `W2 + piv-only` 有明确正信号
  - 相比 `W2 base`，`test_rmse_va` 从 `0.7416` 降到 `0.6317`
  - `test_pcc_a` 从 `0.7174` 升到 `0.7607`
  - `test_std_gap_a` 从 `0.1588` 降到 `0.0865`
- `W3 + piv-only` 不成立
  - dev 略好，但 test 明显更差
  - `std_gap_a` 恶化明显
- 因此下一步不应该继续往 `W3` 叠 consistency
- 更合理的是先沿 `W2 + piv-only` 往下做一个小的 consistency 对照

### 10.7 当前推荐的第二步：`W2 + piv-only + consistency`

下一步最小对照定义为：

- target: `jpn_hotel`
- 基线：`W2 + piv-only`
- 新对照：`W2 + piv-only + consistency`

最小实现口径：

```text
λ_piv  = 0.5
λ_pred = small positive
λ_feat = smaller positive
```

也就是：

- 保留当前已经验证有效的 `L_piv`
- 只小幅加入 consistency
- 不把 consistency 权重一下加得太重

当前推荐的 conservative 初值：

```text
λ_pred = 0.05
λ_feat = 0.02
warmup_updates = 100
consistency_start_update = 250
```

promotion rule:

- 若 `W2 + piv-only + consistency` 在 `jpn_hotel` 上仍优于 `W2 + piv-only`
  - 尤其是 `test_rmse_va` 不变差
  - 且 `test_pcc_a` 不下降
  - 且 `test_std_gap_a` 不恶化
- 再扩到第二个非英语集

当前推荐的第二个非英语集优先级：

1. `deu_politics`
2. `ukr_restaurant`
3. `zho_restaurant`

---

## 11. Step 级 checkpoint 与选择策略

当前实现已经不再只依赖 epoch 末 checkpoint。

新增配置：

```yaml
eval_every_updates: 1000
save_every_updates: 1000
max_step_checkpoints_to_keep: 6
```

行为：

- 每 `1000` 个 optimizer updates 跑一次 dev eval
- 每 `1000` 个 optimizer updates 保存一次 `checkpoint_stepXXXXXX.pt`
- 只保留最近 `6` 个 step checkpoint
- `checkpoint.pt` 始终保持为当前 best

这套设计的目的不是堆更多 checkpoint，而是：

- 让 `3-4` 个 epoch 的 run 拥有足够细的 candidate cp
- 避免为了“找 best cp”被迫把 epoch 硬堆到很大
- 把存储压力控制在滚动窗口内，而不是无限增长

---

## 12. 测试运行口径

### 12.1 sidecar 命中率检查

```bash
python scripts/translation_pivot/audit_sidecar.py \
  --config scripts/experiments/qwen3_w123_main_table/translation_pivot/search8_qwen3_translation_pivot_stage1.yaml \
  --sidecar outputs/translation_pivot/search8_train_sidecar.jsonl
```

### 12.2 训练 Stage1

```bash
bash scripts/run_one.sh 42 \
  scripts/experiments/qwen3_w123_main_table/translation_pivot/search8_qwen3_translation_pivot_stage1.yaml
```

### 12.3 选择最优 checkpoint

```bash
python scripts/select_macro_dev_checkpoint.py \
  --run_dir outputs/runs/<stage1_run_dir> \
  --kind auto \
  --copy_best
```

### 12.4 训练 Stage2

先把 Stage2 YAML 里的：

```yaml
pretrain_from: __STAGE1_RUN__
```

替换成真实 Stage1 run 目录，再执行：

```bash
bash scripts/run_one.sh 42 \
  scripts/experiments/qwen3_w123_main_table/translation_pivot/search8_qwen3_translation_pivot_stage2_ordinal.yaml
```

### 12.5 当前尚未实现的部分

当前 repo 里**没有**内置 translation sidecar 生成脚本，也没有本地缓存的翻译模型。

这意味着当前测试链路的边界是：

- repo 已支持 **消费 sidecar**
- repo 已支持 **训练 / 评估 / 选点**
- 但 `search8_train_sidecar.jsonl` 需要外部先准备好

---

## 13. 需要重点监控的风险

### 13.1 Arousal 被翻译“洗平”

表现：

- `PCC_A` 不涨甚至下降
- `std_gap_a` 变大
- `pred_std_a` 下降

原因：

- 翻译把夸张、语气词、口语强度、讽刺削弱成更规范的英文表述

### 13.2 一致性损失过强导致过平滑

表现：

- `RMSE_VA` 变差
- `pred_std_v/a` 双双下降
- 各语言样本被压向均值附近

### 13.3 翻译噪声污染 aspect 对齐

表现：

- 某些 domain 的 `aspect_en` 不稳定
- `p_piv` 比 `p_src` 明显更差

对应措施：

- 加 `mt_conf`
- `aspect_en` 质量低时只翻译 `text`
- 或降 `λ_piv / λ_pred / λ_feat`

---

## 14. 一句话总结图意

```text
原文分支负责保留真实语言里的细粒度情绪线索；
翻译分支负责提供统一英文语义锚点；
共享回归头 + 一致性损失负责把两条视角拉到同一套连续 VA 几何。
```
