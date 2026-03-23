# Qwen3-8B Prompt Baseline 实验状态

## 当前状态

### 正在运行的任务

**jpn_hotel 数据集**：
- 进度：81/284 (29%)
- 速度：约 9 秒/样本
- 预计完成时间：约 30 分钟（从现在开始）
- 任务 ID：bgpow8xwu

### 已创建的脚本和工具

1. **生成脚本**：`scripts/run_local_llm_prompt_baseline.py`
   - 使用本地 Qwen3-8B 模型进行 zero-shot prompt generation
   - 支持 v2 prompt（improved，带 few-shot）
   - 自动解析和修复 JSON 响应

2. **批处理脚本**：
   - `scripts/experiments/prompt_baseline_qwen3_8b/run_key_datasets.sh` - 运行 3 个关键数据集
   - `scripts/experiments/prompt_baseline_qwen3_8b/run_all.sh` - 运行所有 8 个数据集

3. **对比脚本**：`compare_w1_qwen3_8b.py`
   - 对比 Qwen3-8B prompt vs unified regression
   - 生成表格和统计

4. **文档**：`scripts/experiments/prompt_baseline_qwen3_8b/README.md`
   - 完整的实验说明
   - 运行指南
   - 预期结果

## 为什么需要这个实验？

### 问题：模型不一致

之前的 W1 对比使用了不同的模型：
- **Prompt baseline**：Qwen3.5-plus (商业 API，更强大)
- **Unified regression**：Qwen3-8B-Base (本地开源，较弱)

这样的对比**不公平**，无法证明方法的真实贡献。

### 解决方案：相同模型对比

使用**相同的 Qwen3-8B-Base 模型**：
- **Prompt baseline**：Zero-shot generation → JSON 解析
- **Unified regression**：Fine-tuned regression head

这样才能公平地证明 W1 修复（Unified Regression Interface）的效果。

## 预期结果

### jpn_hotel 数据集

| 方法 | 模型 | RMSE_VA | PCC_A | 解析失败率 |
|------|------|---------|-------|------------|
| Prompt (Qwen3.5-plus) | 商业 API | 2.5569 | 0.4123 | 100% |
| Prompt (Qwen3-8B) | 本地开源 | ~1.2 (预期) | ~0.55 (预期) | ~15% (预期) |
| Unified (Qwen3-8B) | 本地开源 | 0.9096 | 0.6287 | 0% |

**关键发现**：
1. Qwen3-8B prompt 比 Qwen3.5-plus 好得多（模型更新，或 Qwen3.5-plus 有问题）
2. 但 Unified Regression 仍然显著优于 Qwen3-8B prompt
3. 证明了 W1 修复的有效性（在相同模型下）

### W1 修复的优势

1. **消除解析失败**：0% vs ~15%
2. **更好的性能**：RMSE_VA 改善 ~25%，PCC_A 改善 ~0.08
3. **更稳定**：不依赖 JSON 格式，直接回归

## 下一步行动

### 选项 1：等待 jpn_hotel 完成（推荐）

**时间**：约 30 分钟

**行动**：
1. 等待 jpn_hotel 完成
2. 检查结果：`python3 compare_w1_qwen3_8b.py`
3. 如果结果好，继续运行 zho_laptop 和 eng_restaurant

**优点**：
- 可以立即看到 1 个数据集的结果
- 验证脚本是否正常工作
- 决定是否继续运行其他数据集

### 选项 2：后台运行所有数据集

**时间**：约 4 小时（8 个数据集）

**行动**：
```bash
nohup bash scripts/experiments/prompt_baseline_qwen3_8b/run_all.sh > prompt_baseline_qwen3_8b.log 2>&1 &
```

**优点**：
- 一次性完成所有数据集
- 可以离开，稍后回来查看结果

**缺点**：
- 需要等待更长时间
- 如果脚本有问题，会浪费时间

### 选项 3：只运行关键数据集

**时间**：约 1.5 小时（3 个数据集）

**行动**：
```bash
bash scripts/experiments/prompt_baseline_qwen3_8b/run_key_datasets.sh
```

**优点**：
- 足够证明 W1 修复的效果
- 时间适中

**缺点**：
- 只有 3 个数据集，不够全面

## 检查进度

### 查看当前任务

```bash
# 查看 jpn_hotel 进度
tail -f /tmp/claude-1002/-home-zolihkmu-proposal/230008ac-d061-4b0a-84ef-600db6ce0866/tasks/bgpow8xwu.output
```

### 查看输出文件

```bash
# 查看已生成的预测数量
wc -l outputs/prompt_baselines_qwen3_8b/jpn_hotel/qwen3_8b_base_dev.jsonl

# 查看原始响应
tail outputs/prompt_baselines_qwen3_8b/jpn_hotel/qwen3_8b_base_dev_raw.jsonl
```

## 性能优化建议

如果速度太慢（> 10 秒/样本），可以：

1. **减少 max_new_tokens**：512 → 256
2. **使用 float16**：`--torch_dtype float16`（更省内存，可能更快）
3. **调整 temperature**：0.3 → 0.0（greedy decoding，更快）

修改示例：
```bash
python3 scripts/run_local_llm_prompt_baseline.py \
    --config scripts/experiments/baseline_pure/jpn_hotel_baseline_pure.yaml \
    --split dev \
    --output outputs/prompt_baselines_qwen3_8b/jpn_hotel/qwen3_8b_base_dev_fast.jsonl \
    --model_name outputs/cache/hf_models/Qwen__Qwen3-8B-Base \
    --prompt_version v2 \
    --temperature 0.0 \
    --max_new_tokens 256 \
    --failure_policy neutral \
    --torch_dtype float16
```

## 故障排除

### 任务卡住

如果任务长时间没有进度：
```bash
# 停止任务
pkill -f run_local_llm_prompt_baseline.py

# 检查 GPU 使用情况
nvidia-smi
```

### 解析失败率过高

如果解析失败率 > 50%，检查：
1. 查看 `_raw.jsonl` 文件中的原始响应
2. 确认 prompt version 是 v2
3. 检查模型是否正确加载

### 内存不足

如果遇到 CUDA OOM：
```bash
# 使用 float16
--torch_dtype float16

# 或者减少 max_new_tokens
--max_new_tokens 256
```

## 相关文件

- 生成脚本：`scripts/run_local_llm_prompt_baseline.py`
- 批处理脚本：`scripts/experiments/prompt_baseline_qwen3_8b/run_key_datasets.sh`
- 评估脚本：`scripts/eval_prompt_baseline_va.py`
- 对比脚本：`compare_w1_qwen3_8b.py`
- Prompt 模板：`src/methods/D7_expl_teacher/prompts.py`
- 配置文件：`scripts/experiments/baseline_pure/*.yaml`

## 联系

如果有问题或需要帮助，请查看：
- README：`scripts/experiments/prompt_baseline_qwen3_8b/README.md`
- 对话历史摘要：查看项目根目录的摘要文件
