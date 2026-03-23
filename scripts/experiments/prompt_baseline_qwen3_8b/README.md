# Qwen3-8B Prompt Baseline 实验

## 目的

为了公平对比 W1 修复（Unified Regression Interface）的效果，我们需要使用**相同的模型**（Qwen3-8B-Base）运行两种方法：

1. **Prompt Baseline**: Zero-shot prompt generation → JSON 解析
2. **Unified Regression**: Fine-tuned regression head（baseline_pure）

之前的对比使用了不同的模型（Qwen3.5-plus vs Qwen3-8B），无法证明方法的真实贡献。

## 实验设置

### 模型
- **Qwen3-8B-Base** (本地模型)
- 路径: `outputs/cache/hf_models/Qwen__Qwen3-8B-Base`

### Prompt 配置
- **Prompt version**: v2 (improved, with few-shot for Chinese)
- **Temperature**: 0.3
- **Max new tokens**: 512
- **Failure policy**: neutral (解析失败时使用中性分数 5.0)

### 数据集
关键数据集（与 Qwen3.5-plus prompt baseline 对应）：
1. jpn_hotel (284 samples)
2. zho_laptop (284 samples)
3. eng_restaurant (284 samples)

## 运行实验

### 方法 1: 运行关键数据集（推荐）

```bash
cd /home/zolihkmu/proposal/project
bash scripts/experiments/prompt_baseline_qwen3_8b/run_key_datasets.sh
```

预计时间：约 1.5 小时（3 个数据集 × 284 样本 × 5 秒/样本）

### 方法 2: 运行所有数据集

```bash
cd /home/zolihkmu/proposal/project
bash scripts/experiments/prompt_baseline_qwen3_8b/run_all.sh
```

预计时间：约 4 小时（8 个数据集）

### 方法 3: 单独运行某个数据集

```bash
python3 scripts/run_local_llm_prompt_baseline.py \
    --config scripts/experiments/baseline_pure/jpn_hotel_baseline_pure.yaml \
    --split dev \
    --output outputs/prompt_baselines_qwen3_8b/jpn_hotel/qwen3_8b_base_dev.jsonl \
    --model_name outputs/cache/hf_models/Qwen__Qwen3-8B-Base \
    --prompt_version v2 \
    --temperature 0.3 \
    --max_new_tokens 512 \
    --failure_policy neutral \
    --torch_dtype bfloat16
```

## 评估结果

### 自动评估

运行脚本会自动评估结果并生成：
- `qwen3_8b_base_dev.jsonl` - 预测结果
- `qwen3_8b_base_dev_metrics.json` - 评估指标
- `qwen3_8b_base_dev_report.md` - 评估报告
- `qwen3_8b_base_dev_raw.jsonl` - 原始响应
- `qwen3_8b_base_dev_summary.json` - 生成统计

### 对比分析

运行对比脚本：

```bash
python3 compare_w1_qwen3_8b.py
```

输出示例：

```
| Dataset         | Prompt RMSE_VA | Unified RMSE_VA | Improvement | Prompt PCC_A | Unified PCC_A | Δ PCC_A | Unparsable |
|-----------------|----------------|-----------------|-------------|--------------|---------------|---------|------------|
| jpn_hotel       |         1.2345 |          0.9096 |      +26.3% |       0.5123 |        0.6287 |  +0.1164|     15.5% |
| zho_laptop      |         1.5678 |          0.7253 |      +53.7% |       0.6234 |        0.7232 |  +0.0998|     45.2% |
| eng_restaurant  |         0.9876 |          0.9677 |       +2.0% |       0.6012 |        0.6356 |  +0.0344|      0.0% |
```

## 输出目录结构

```
outputs/prompt_baselines_qwen3_8b/
├── jpn_hotel/
│   ├── qwen3_8b_base_dev.jsonl
│   ├── qwen3_8b_base_dev_metrics.json
│   ├── qwen3_8b_base_dev_report.md
│   ├── qwen3_8b_base_dev_raw.jsonl
│   └── qwen3_8b_base_dev_summary.json
├── zho_laptop/
│   └── ...
└── eng_restaurant/
    └── ...
```

## 预期结果

### W1 修复的效果

**Prompt Baseline 的问题**：
- 高解析失败率（特别是日语和中文）
- JSON 格式不稳定
- 性能受限于 zero-shot 能力

**Unified Regression 的优势**：
- 0% 解析失败（直接回归，无需解析）
- 更好的 RMSE_VA 和 PCC_A
- Fine-tuned 模型更适应任务

### 对比 Qwen3.5-plus

| 方法 | 模型 | RMSE_VA (jpn_hotel) | 解析失败率 |
|------|------|---------------------|------------|
| Prompt (Qwen3.5-plus) | 商业 API | 2.5569 | 100% |
| Prompt (Qwen3-8B) | 本地开源 | ~1.2 (预期) | ~15% (预期) |
| Unified (Qwen3-8B) | 本地开源 | 0.9096 | 0% |

**关键发现**：
- Qwen3-8B prompt baseline 比 Qwen3.5-plus 好得多（模型更新）
- 但 Unified Regression 仍然显著优于 Qwen3-8B prompt
- 证明了 W1 修复的有效性（在相同模型下）

## 故障排除

### 内存不足

如果遇到 CUDA OOM，可以：
1. 减少 `max_new_tokens`（例如 256）
2. 使用 `--torch_dtype float16`（更省内存）

### 速度太慢

每个样本约 5 秒，主要是生成时间。可以：
1. 只运行关键数据集（3 个）
2. 减少 `max_new_tokens`
3. 使用更快的 GPU

### 解析失败率高

如果解析失败率 > 50%，检查：
1. Prompt version 是否正确（应该是 v2）
2. 模型是否正确加载
3. 查看 `_raw.jsonl` 文件中的原始响应

## 下一步

完成 Qwen3-8B prompt baseline 后：

1. **运行对比分析**：`python3 compare_w1_qwen3_8b.py`
2. **决定 W3 实验**：是否继续改进 arousal collapse
3. **撰写论文**：使用公平对比的结果

## 相关文件

- 生成脚本：`scripts/run_local_llm_prompt_baseline.py`
- 批处理脚本：`scripts/experiments/prompt_baseline_qwen3_8b/run_key_datasets.sh`
- 评估脚本：`scripts/eval_prompt_baseline_va.py`
- 对比脚本：`compare_w1_qwen3_8b.py`
- Prompt 模板：`src/methods/D7_expl_teacher/prompts.py`
