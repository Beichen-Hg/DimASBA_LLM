# Official Paper Benchmark Tables

**版本**: 2026-03-22  
**来源**: 用户提供的两张论文表格截图（Track A Table 3, Track B Table 4）  
**用途**: 作为本项目统一引用的官方论文 benchmark 记录，避免后续在 `D36 report`、small-LLM 主线文档与实验表中重复手工转录。

---

## 1. 说明

- 本文档只记录论文表格中的官方结果，不加入项目侧解释。
- Track A 对应 `DimABSA` 论文的 `Table 3`。
- Track B 对应 `DimStance` 论文的 `Table 4`。
- `DimASR` / Track B 使用 `RMSE`；`DimASTE` 与 `DimASQP` 使用 `cF1`。
- 本文档中的 `eng-rest / zho-fin / zho-lap` 等缩写，保持与论文表格一致；项目内部常用别名分别为 `eng_restaurant / zho_finance / zho_laptop`。

---

## 2. Track A official paper results (Table 3)

### 2.1 DimASR

| Dataset | GPT-5 mini (Zero-shot) | Kimi K2 Thinking (Zero-shot) | GPT-5 mini (One-shot) | Kimi K2 Thinking (One-shot) | Qwen-3 14B | Mistral-3 14B | Llama-3.3 70B | GPT-OSS 120B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| eng-rest | 2.9490 | 2.3432 | 2.3926 | 2.1461 | 2.6427 | 2.6316 | 2.5244 | 1.4605 |
| eng-lap | 3.2115 | 2.6546 | 2.5637 | 2.1893 | 2.8089 | 2.6258 | 2.7354 | 1.5269 |
| jpn-hot | 3.1406 | 2.3294 | 2.1607 | 1.7553 | 2.2906 | 2.2999 | 2.6255 | 0.7188 |
| jpn-fin | 2.6760 | 2.3379 | 1.9243 | 1.6396 | 1.8964 | 2.0700 | 2.4191 | 1.0188 |
| rus-rest | 2.5447 | 2.0630 | 2.0390 | 1.7768 | 2.1528 | 2.3617 | 2.5089 | 1.4775 |
| tat-rest | 2.6645 | 2.3636 | 2.2308 | 1.9380 | 2.6367 | 3.0463 | 2.9165 | 1.7153 |
| ukr-rest | 2.5628 | 2.0782 | 2.0438 | 1.7805 | 2.2121 | 2.4592 | 2.5709 | 1.5166 |
| zho-rest | 2.7125 | 2.2623 | 2.2467 | 1.8959 | 2.0073 | 1.9373 | 2.4463 | 1.0349 |
| zho-lap | 2.4790 | 2.0426 | 1.9380 | 1.6440 | 1.7706 | 1.8267 | 2.3633 | 0.8032 |
| zho-fin | 2.6547 | 2.9662 | 2.0094 | 1.9652 | 1.4707 | 1.8900 | 2.5632 | 0.6511 |
| AVG | 2.7595 | 2.3441 | 2.1549 | 1.8731 | 2.1889 | 2.3149 | 2.5674 | 1.1924 |

### 2.2 DimASTE

| Dataset | GPT-5 mini (Zero-shot) | Kimi K2 Thinking (Zero-shot) | GPT-5 mini (One-shot) | Kimi K2 Thinking (One-shot) | Qwen-3 14B | Mistral-3 14B | Llama-3.3 70B | GPT-OSS 120B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| eng-rest | 0.4993 | 0.5101 | 0.5034 | 0.4920 | 0.4483 | 0.2930 | 0.5418 | 0.5442 |
| eng-lap | 0.4491 | 0.4519 | 0.4874 | 0.4424 | 0.3827 | 0.2736 | 0.4664 | 0.4515 |
| jpn-hot | 0.1727 | 0.3148 | 0.2487 | 0.3464 | 0.1622 | 0.1458 | 0.4694 | 0.5397 |
| rus-rest | 0.4016 | 0.4031 | 0.3730 | 0.4242 | 0.3341 | 0.1774 | 0.4590 | 0.4262 |
| tat-rest | 0.3419 | 0.3503 | 0.3159 | 0.3577 | 0.2020 | 0.1154 | 0.4101 | 0.3578 |
| ukr-rest | 0.4014 | 0.4082 | 0.3326 | 0.4220 | 0.3099 | 0.1595 | 0.4517 | 0.4250 |
| zho-rest | 0.3190 | 0.3728 | 0.2425 | 0.3529 | 0.2509 | 0.1446 | 0.4789 | 0.4759 |
| zho-lap | 0.2372 | 0.2227 | 0.2815 | 0.2494 | 0.2099 | 0.1182 | 0.4344 | 0.4366 |
| AVG | 0.3528 | 0.3792 | 0.3481 | 0.3859 | 0.2875 | 0.1784 | 0.4640 | 0.4571 |

### 2.3 DimASQP

| Dataset | GPT-5 mini (Zero-shot) | Kimi K2 Thinking (Zero-shot) | GPT-5 mini (One-shot) | Kimi K2 Thinking (One-shot) | Qwen-3 14B | Mistral-3 14B | Llama-3.3 70B | GPT-OSS 120B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| eng-rest | 0.4036 | 0.3740 | 0.3816 | 0.3746 | 0.2673 | 0.2058 | 0.5048 | 0.5013 |
| eng-lap | 0.2304 | 0.2805 | 0.2842 | 0.2795 | 0.1529 | 0.1293 | 0.2483 | 0.2411 |
| jpn-hot | 0.0907 | 0.1309 | 0.1542 | 0.1943 | 0.0400 | 0.0311 | 0.3577 | 0.4151 |
| rus-rest | 0.2508 | 0.2656 | 0.2505 | 0.2963 | 0.1682 | 0.1000 | 0.4118 | 0.3683 |
| tat-rest | 0.1974 | 0.2310 | 0.2025 | 0.2380 | 0.0954 | 0.0611 | 0.3702 | 0.3094 |
| ukr-rest | 0.2465 | 0.2974 | 0.2180 | 0.2971 | 0.1641 | 0.0975 | 0.4070 | 0.3663 |
| zho-rest | 0.2481 | 0.2975 | 0.1891 | 0.2859 | 0.1605 | 0.0934 | 0.4391 | 0.4249 |
| zho-lap | 0.1356 | 0.1569 | 0.1921 | 0.1900 | 0.1124 | 0.0728 | 0.3506 | 0.3551 |
| AVG | 0.2254 | 0.2542 | 0.2340 | 0.2695 | 0.1451 | 0.0989 | 0.3862 | 0.3727 |

---

## 3. Track B official paper results (Table 4)

| Language | RemBERT | LaBSE | XLM-R | GPT-5 mini | Gemini-2.5 Flash | Kimi K2 | Mistral-3 14B | Phi-4 14B | Qwen-2.5 72B | Llama-3.3 70B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| English | 1.993 | 2.288 | 2.005 | 1.819 | 1.771 | 1.643 | 1.643 | 1.575 | 1.520 | 1.468 |
| Chinese | 0.795 | 0.715 | 0.747 | 1.492 | 1.284 | 1.044 | 0.740 | 0.691 | 0.681 | 0.679 |
| German | 2.262 | 1.918 | 1.667 | 1.754 | 1.701 | 1.671 | 1.591 | 1.535 | 1.493 | 1.415 |
| Nigerian Pidgin | 2.149 | 1.720 | 1.732 | 1.389 | 1.353 | 1.284 | 1.739 | 1.409 | 1.228 | 1.157 |
| Swahili | 2.322 | 2.103 | 2.054 | 2.321 | 2.259 | 2.242 | 2.299 | 2.055 | 2.012 | 1.859 |
| AVG | 1.904 | 1.749 | 1.641 | 1.755 | 1.674 | 1.577 | 1.602 | 1.453 | 1.387 | 1.316 |

---

## 4. 与项目常用别名的映射

| 论文缩写 | 项目内部别名 |
|---|---|
| eng-rest | `eng_restaurant` |
| eng-lap | `eng_laptop` |
| jpn-hot | `jpn_hotel` |
| jpn-fin | `jpn_finance` |
| rus-rest | `rus_restaurant` |
| tat-rest | `tat_restaurant` |
| ukr-rest | `ukr_restaurant` |
| zho-rest | `zho_restaurant` |
| zho-lap | `zho_laptop` |
| zho-fin | `zho_finance` |
| eng-env / English | `eng_environmental_protection` |
| zho-env / Chinese | `zho_environmental_protection` |
| deu-politics / German | `deu_politics` |
| pcm-politics / Nigerian Pidgin | `pcm_politics` |
| swa-politics / Swahili | `swa_politics` |

---

## 5. 当前项目使用规则

- Track A Subtask 1 的官方最强 supervised baseline，当前统一按 `GPT-OSS 120B` 列引用。
- Track B 的官方最强 supervised baseline，当前统一按 `Llama-3.3 70B` 列引用。
- 当前项目的 **ours-backbone baseline** 口径单独固定为：
  - Track A: `Qwen3-8B + aspect : text` 的 `official-mimic` 生成式 `4-bit QLoRA` 流程，结果统一报告 `checkpoint_last.pt`。
  - Track B: `official_mimic_qwen3_8b` 的原始 rerun-flow（chat / aspect-conditioned generative `4-bit QLoRA`），结果统一报告 `checkpoint_last.pt`。
- 若后续论文正文需要引用完整模型对照，而不仅是最优一列，应直接引用本文档中的完整表格，而不是二次手抄简表。

---

## 6. 当前项目 15 数据集 baseline 汇总

### 6.1 统计口径

- 本节汇总的是当前项目已经跑完的 `15` 个 baseline 数据集。
- Track A 统一使用 `Qwen3-8B + aspect : text` 的 `official-mimic` 生成式 `4-bit QLoRA` 流程。
- Track B 统一使用 `official_mimic_qwen3_8b` 原始 rerun-flow。
- 所有结果统一读取各 run 目录下 `metrics.json` 的 `checkpoint_last.pt` 测试指标。

### 6.2 Track-level 平均结果

| Split | #Datasets | Baseline | AVG RMSE_VA | AVG RMSE_A | AVG PCC_A | AVG std_gap_a | Total parse_fail |
|---|---:|---|---:|---:|---:|---:|---:|
| Track A | 10 | `Qwen3-8B + aspect : text` | 1.305797 | 0.842093 | 0.458838 | 0.273131 | 30 |
| Track B | 5 | `official_mimic_qwen3_8b rerun-flow` | 1.644529 | 0.880309 | 0.383937 | 0.293631 | 34 |
| All 15 | 15 | mixed by track | 1.418708 | 0.854832 | 0.433871 | 0.279964 | 64 |

### 6.3 Dataset-level 总表

| Dataset | Track | Baseline | RMSE_VA | RMSE_A | PCC_A | std_gap_a | parse_fail |
|---|---|---|---:|---:|---:|---:|---:|
| `eng_laptop` | A | `Qwen3-8B + aspect : text` | 1.679441 | 1.070943 | 0.463808 | 0.297798 | 2 |
| `eng_restaurant` | A | `Qwen3-8B + aspect : text` | 1.527388 | 1.005818 | 0.488495 | 0.213730 | 0 |
| `jpn_hotel` | A | `Qwen3-8B + aspect : text` | 0.771277 | 0.462766 | 0.651180 | 0.080288 | 1 |
| `jpn_finance` | A | `Qwen3-8B + aspect : text` | 1.403010 | 0.576026 | 0.054908 | 0.376862 | 0 |
| `rus_restaurant` | A | `Qwen3-8B + aspect : text` | 1.458801 | 1.108548 | 0.595936 | 0.233089 | 0 |
| `tat_restaurant` | A | `Qwen3-8B + aspect : text` | 2.144742 | 1.267026 | 0.267108 | 0.545233 | 26 |
| `ukr_restaurant` | A | `Qwen3-8B + aspect : text` | 1.534281 | 1.125399 | 0.563487 | 0.263571 | 0 |
| `zho_restaurant` | A | `Qwen3-8B + aspect : text` | 1.031014 | 0.812350 | 0.556248 | 0.472869 | 0 |
| `zho_laptop` | A | `Qwen3-8B + aspect : text` | 0.761145 | 0.543392 | 0.663172 | 0.053578 | 1 |
| `zho_finance` | A | `Qwen3-8B + aspect : text` | 0.746865 | 0.448662 | 0.284034 | 0.194291 | 0 |
| `eng_environmental_protection` | B | `official_mimic_qwen3_8b rerun-flow` | 1.925230 | 1.223528 | 0.337502 | 0.104054 | 17 |
| `deu_politics` | B | `official_mimic_qwen3_8b rerun-flow` | 1.552204 | 1.130418 | 0.496347 | 0.490843 | 15 |
| `zho_environmental_protection` | B | `official_mimic_qwen3_8b rerun-flow` | 0.651702 | 0.448428 | 0.467872 | 0.148530 | 0 |
| `pcm_politics` | B | `official_mimic_qwen3_8b rerun-flow` | 1.549974 | 0.836434 | 0.594921 | 0.359977 | 2 |
| `swa_politics` | B | `official_mimic_qwen3_8b rerun-flow` | 2.543537 | 0.762738 | 0.023043 | 0.364749 | 0 |
