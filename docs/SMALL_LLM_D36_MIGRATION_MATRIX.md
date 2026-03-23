# D36 -> Small-LLM 方法迁移清单与实验矩阵

> 2026-03-19 状态更新：本文档中的 `family-aware / family-domain-aware mix` 相关项已过时。基于 `search8_qwen3_family_split_stage2_cjk_resume_seed42` 的结果，这条线路已停止推进，以下内容仅作历史迁移记录，不再代表当前主线。

## 1. 迁移分层

### 必须移植
- **语言/领域感知的 Stage2 数据组织**
  - 主线不再默认 `Stage3`，而是 `Stage1 warmup -> Stage2 multilingual consolidation`。
  - 当前有效主线只保留 `uniform multilingual mix`；`family/domain-aware mix` 已转为停线归档。
- **回归友好的 small-LLM 主干优化**
  - 主线搜索变量：`pooling`、`head_type`、`freeze_until`、`va_target_normalization`。
  - 当前默认主线候选：`gated_last_mean + dual_mlp`。
- **Delayed teacher coupling**
  - 仅允许 `warmup_epochs >= 1`。
  - 只作为 `Stage2-only` 增强项，不与 `Stage3` 绑定。
- **Clean protocol**
  - recipe search 全部 `run_test=false`。
  - 锁定主配方后才做 final test / external generalization。

### 可选移植
- **`auxiliary_data` source-level weighting**
  - 已接入 small-LLM 训练链路，支持 per-source `weight`。
- **`va_region_reweight`**
  - 已接入 small-LLM loss，可做困难 VA 区域增强。
- **teacher distillation**
  - 已支持 delayed teacher，前提是 artifact 完整。
- **partial freeze / LLRD**
  - `freeze_until` 已纳入 recipe 搜索；LLRD 保留后续增强。

### 不建议移植
- **把 `Stage3` 当默认主线**
  - 当前结果显示只在少数数据集有收益。
- **teacher epoch-0 强耦合**
  - small-LLM 主线中禁用。
- **把 encoder + sidecar fusion 当论文主线**
  - 保留为 supporting baseline，不再是主方法。
- **D36 的对比学习/分布匹配整包迁移**
  - 作为第三批高级增强项，不进入第一批主线搜索。

## 2. 当前已实现到代码的迁移项
- `project/src/train/train_small_llm_va.py`
  - `auxiliary_data.sources[].weight` 进入训练 loss。
  - `va_region_reweight` 进入训练 loss。
  - 记录 primary / auxiliary sample 计数。
- `project/src/data/datamodule.py`
  - dataloader 输出 `sample_weight`。
- `project/scripts/run_small_llm_stage2_matrix.sh`
  - 统一生成 `Stage1 -> Stage2` 配置。
  - 支持 `dry_run` 与 `run`。
  - 历史上内置 `uniform` / `family-aware` / `gated` / `dual_mlp` / `freeze` / `aux` / `teacher` / `va-region` recipes，其中 `family-aware` 现已停线。

## 3. 可直接开跑的实验矩阵

### Wave M1：Stage2-only 主线结构搜索
- `uniform_linear`
- `family_*` 系列已停线，不再属于当前推荐矩阵

### Wave M2：D36 核心增强项迁移
- `family_*` 系列已停线，不再属于当前推荐矩阵

### Search group targets
- `jpn_hotel`
- `eng_restaurant`
- `deu_politics`
- `eng_laptop`
- `zho_laptop`
- `ukr_restaurant`
- `zho_restaurant`
- `eng_environmental_protection`

### External generalization targets
- `rus_restaurant`
- `tat_restaurant`
- `pcm_politics`
- `swa_politics`
- `zho_environmental_protection`
