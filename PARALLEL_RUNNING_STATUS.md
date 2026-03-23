# 并行 Prompt Baseline 实验运行中

## ✅ 任务已启动（GPU 0 和 GPU 3）

### GPU 分配

**GPU 0 Pipeline** (PID: 526864)
```
jpn_hotel dev (284 samples) → jpn_hotel test (1092 samples)
```
- 当前速度：~3 秒/样本
- 预计完成：约 1.5 小时

**GPU 3 Pipeline** (PID: 526865)
```
zho_laptop dev (558 samples) → zho_laptop test (1673 samples)
→ eng_restaurant dev (340 samples) → eng_restaurant test (1504 samples)
```
- 当前速度：~4 秒/样本
- 预计完成：约 4-5 小时

### 性能提升

相比之前的单 GPU 顺序执行：
- **之前**：12-13 秒/样本（两个任务竞争同一 GPU）
- **现在**：3-4 秒/样本（每个 GPU 独立运行）
- **提速**：3-4 倍！

### 总预计时间

- **最快完成**（GPU 0）：约 1.5 小时
- **全部完成**（GPU 3）：约 4-5 小时

## 监控命令

### 查看实时进度

```bash
# GPU 0 (jpn_hotel)
tail -f outputs/prompt_baseline_logs/jpn_hotel_dev_gpu0.log

# GPU 3 (zho_laptop)
tail -f outputs/prompt_baseline_logs/zho_laptop_dev_gpu3.log

# 所有日志
tail -f outputs/prompt_baseline_logs/*.log
```

### 查看 GPU 使用情况

```bash
watch -n 5 nvidia-smi
```

### 查看进度统计

```bash
python3 monitor_prompt_baseline_progress.py
```

### 查看当前正在处理的数据集

```bash
# 检查哪些文件正在写入
ls -lht outputs/prompt_baselines_qwen3_8b/*/qwen3_8b_base_*.jsonl | head -10
```

## 日志文件位置

```
outputs/prompt_baseline_logs/
├── jpn_hotel_dev_gpu0.log
├── jpn_hotel_test_gpu0.log
├── zho_laptop_dev_gpu3.log
├── zho_laptop_test_gpu3.log
├── eng_restaurant_dev_gpu3.log
├── eng_restaurant_test_gpu3.log
└── pids.txt
```

## 完成后的操作

### 1. Dev Set 完成后（约 1.5 小时）

```bash
# 查看 dev set 结果
python3 compare_w1_qwen3_8b.py --split dev
```

预期输出：
```
| Dataset         | Prompt RMSE_VA | Unified RMSE_VA | Improvement |
|-----------------|----------------|-----------------|-------------|
| jpn_hotel       |         ~1.2   |          0.9096 |      ~25%   |
| zho_laptop      |         ~1.0   |          0.7253 |      ~27%   |
| eng_restaurant  |         ~1.0   |          0.9677 |       ~3%   |
```

### 2. Test Set 完成后（约 4-5 小时）

```bash
# 查看 test set 结果（最终论文结果）
python3 compare_w1_qwen3_8b.py --split test
```

### 3. 生成完整对比报告

```bash
# 同时查看 dev 和 test
python3 compare_w1_qwen3_8b.py --split dev
python3 compare_w1_qwen3_8b.py --split test
```

## 停止任务

如果需要停止：

```bash
# 停止 GPU 0 pipeline
kill 526864

# 停止 GPU 3 pipeline
kill 526865

# 或者停止所有
pkill -f "run_single_dataset.sh"
```

## 检查点

### 30 分钟后
- jpn_hotel dev 应该完成（284 samples × 3s = 14 分钟）
- zho_laptop dev 应该完成一半

### 1.5 小时后
- jpn_hotel dev + test 完成
- zho_laptop dev + test 完成
- eng_restaurant dev 开始

### 4-5 小时后
- 所有任务完成

## 预期结果

### W1 修复效果（相同模型对比）

**Prompt Baseline** (Qwen3-8B, zero-shot)
- 解析失败率：10-20%
- RMSE_VA：较高
- PCC_A：较低

**Unified Regression** (Qwen3-8B, fine-tuned)
- 解析失败率：0%
- RMSE_VA：改善 20-30%
- PCC_A：改善 0.05-0.10

### 关键发现

1. **公平对比**：相同模型（Qwen3-8B-Base）
2. **W1 修复有效**：Unified regression 显著优于 prompt
3. **消除解析失败**：0% vs 10-20%
4. **性能提升**：RMSE_VA 改善 20-30%

## 下一步

1. **等待 dev set 完成**（1.5 小时）
2. **验证方法有效性**
3. **等待 test set 完成**（4-5 小时）
4. **撰写论文**

## 相关文件

- 并行脚本：`scripts/experiments/prompt_baseline_qwen3_8b/run_parallel.sh`
- 单数据集脚本：`scripts/experiments/prompt_baseline_qwen3_8b/run_single_dataset.sh`
- 监控脚本：`monitor_prompt_baseline_progress.py`
- 对比脚本：`compare_w1_qwen3_8b.py`
- 日志目录：`outputs/prompt_baseline_logs/`
- PID 文件：`outputs/prompt_baseline_logs/pids.txt`

## 故障排除

### GPU 内存不足

如果遇到 OOM：
```bash
# 停止任务
kill 526864 526865

# 使用更省内存的配置
# 编辑 run_single_dataset.sh，修改：
# --torch_dtype float16
# --max_new_tokens 256
```

### 速度突然变慢

检查是否有其他进程占用 GPU：
```bash
nvidia-smi
```

### 任务卡住

检查日志最后几行：
```bash
tail -20 outputs/prompt_baseline_logs/*.log
```

## 时间估算更新

基于当前速度（3-4 秒/样本）：

| 任务 | 样本数 | 时间 |
|------|--------|------|
| jpn_hotel dev | 284 | 14 分钟 |
| jpn_hotel test | 1092 | 55 分钟 |
| zho_laptop dev | 558 | 37 分钟 |
| zho_laptop test | 1673 | 112 分钟 |
| eng_restaurant dev | 340 | 23 分钟 |
| eng_restaurant test | 1504 | 100 分钟 |

**GPU 0 总计**：约 1.2 小时
**GPU 3 总计**：约 4.5 小时

比之前的 10+ 小时快了一倍以上！
