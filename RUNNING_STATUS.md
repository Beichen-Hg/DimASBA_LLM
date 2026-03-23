# Qwen3-8B Prompt Baseline 实验运行中

## 当前状态

### Dev Set（前台任务）
- **任务 ID**: bomfu19e1
- **进度**: 2/284 (jpn_hotel)
- **速度**: ~12 秒/样本
- **预计完成**: 约 1.5-2 小时
- **目的**: 快速验证方法有效性

### Test Set（后台任务）
- **PID**: 523886
- **进度**: 2/1092 (jpn_hotel)
- **速度**: ~13 秒/样本
- **预计完成**: 约 12-15 小时
- **目的**: 论文最终结果

### 数据集列表
1. jpn_hotel (dev: 284, test: 1092)
2. zho_laptop (dev: 558, test: 1673)
3. eng_restaurant (dev: 340, test: 1504)

**Total**: dev=852, test=4269

## 监控进度

### 实时监控 dev set
```bash
# 方法 1: 使用监控脚本
watch -n 10 python3 monitor_prompt_baseline_progress.py

# 方法 2: 查看任务输出
# (任务完成后会自动显示)
```

### 实时监控 test set
```bash
# 查看日志
tail -f outputs/prompt_test.log

# 查看生成的文件数量
watch -n 10 'wc -l outputs/prompt_baselines_qwen3_8b/*/qwen3_8b_base_test.jsonl'
```

### 检查进度
```bash
python3 monitor_prompt_baseline_progress.py
```

## 预期时间线

| 时间 | 事件 |
|------|------|
| 现在 | Dev set 和 test set 同时运行 |
| +1.5-2 小时 | Dev set 完成 → 可以查看初步结果 |
| +12-15 小时 | Test set 完成 → 最终论文结果 |

## 完成后的操作

### Dev Set 完成后

1. **查看结果**：
```bash
python3 compare_w1_qwen3_8b.py --split dev
```

2. **验证方法有效性**：
   - 如果 RMSE_VA 改善 > 20%，方法有效
   - 如果 Unparsable rate < 20%，脚本正常
   - 如果结果不好，停止 test set

3. **决定下一步**：
   - 结果好 → 等待 test set 完成
   - 结果不好 → 停止 test set，重新考虑方法

### Test Set 完成后

1. **查看最终结果**：
```bash
python3 compare_w1_qwen3_8b.py --split test
```

2. **生成论文表格**：
   - 复制输出的表格到论文
   - 强调：相同模型（Qwen3-8B）的公平对比
   - 证明 W1 修复的有效性

3. **对比 baseline_pure test set**：
   - 需要先运行 baseline_pure 的 test evaluation
   - 见下方说明

## 运行 Baseline_pure Test Evaluation

Baseline_pure 模型已经训练好，但没有运行 test set evaluation。需要：

```bash
# 对于每个数据集
for dataset in jpn_hotel zho_laptop eng_restaurant; do
    run_dir=$(ls -d outputs/runs/*${dataset}_baseline_pure_seed42 | head -1)

    # 运行 test evaluation
    python3 src/train/train_small_llm_va.py \
        --config scripts/experiments/baseline_pure/${dataset}_baseline_pure.yaml \
        --resume ${run_dir}/checkpoints/best.pt \
        --eval_only \
        --eval_split test
done
```

或者修改配置文件：
```bash
# 修改 run_test: false → true
for dataset in jpn_hotel zho_laptop eng_restaurant; do
    sed -i 's/run_test: false/run_test: true/' \
        scripts/experiments/baseline_pure/${dataset}_baseline_pure.yaml
done

# 重新运行（只会 evaluate test，不会重新训练）
for dataset in jpn_hotel zho_laptop eng_restaurant; do
    python3 src/train/train_small_llm_va.py \
        --config scripts/experiments/baseline_pure/${dataset}_baseline_pure.yaml
done
```

## 停止任务

如果需要停止任务：

### 停止 dev set
```bash
# 任务会自动停止（前台任务）
# 或者手动停止
pkill -f "run_key_datasets.sh"
```

### 停止 test set
```bash
# 使用 PID
kill 523886

# 或者使用进程名
pkill -f "run_test_key_datasets.sh"
```

## 故障排除

### 速度太慢

当前速度：12-13 秒/样本（因为两个任务同时运行）

**解决方案**：
1. 等待 dev set 完成，test set 会自动加速
2. 或者停止 test set，等 dev set 完成后再运行

### 内存不足

如果遇到 CUDA OOM：
```bash
# 停止所有任务
pkill -f "run_local_llm_prompt_baseline.py"

# 使用更省内存的配置
# 修改脚本：--torch_dtype float16, --max_new_tokens 256
```

### 解析失败率过高

查看原始响应：
```bash
tail outputs/prompt_baselines_qwen3_8b/jpn_hotel/qwen3_8b_base_dev_raw.jsonl
```

## 预期结果

### Dev Set（快速验证）

| Dataset | Prompt RMSE_VA | Unified RMSE_VA | Improvement |
|---------|----------------|-----------------|-------------|
| jpn_hotel | ~1.2 (预期) | 0.9096 | ~25% |
| zho_laptop | ~1.0 (预期) | 0.7253 | ~27% |
| eng_restaurant | ~1.0 (预期) | 0.9677 | ~3% |

### Test Set（最终结果）

类似 dev set，但更可靠（真正的盲测）。

## 相关文件

- 监控脚本：`monitor_prompt_baseline_progress.py`
- 对比脚本：`compare_w1_qwen3_8b.py`
- Dev set 脚本：`scripts/experiments/prompt_baseline_qwen3_8b/run_key_datasets.sh`
- Test set 脚本：`scripts/experiments/prompt_baseline_qwen3_8b/run_test_key_datasets.sh`
- Test set 日志：`outputs/prompt_test.log`

## 下一步

1. **等待 dev set 完成**（1.5-2 小时）
2. **查看 dev set 结果**：`python3 compare_w1_qwen3_8b.py --split dev`
3. **验证方法有效性**
4. **等待 test set 完成**（12-15 小时）
5. **查看 test set 结果**：`python3 compare_w1_qwen3_8b.py --split test`
6. **撰写论文**

## 联系

如果有问题，查看：
- 状态文档：`QWEN3_8B_PROMPT_BASELINE_STATUS.md`
- 策略文档：`TEST_VS_DEV_STRATEGY.md`
- README：`scripts/experiments/prompt_baseline_qwen3_8b/README.md`
