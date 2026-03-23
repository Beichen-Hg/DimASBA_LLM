# Test Set vs Dev Set 对比方案

## 问题

Test set 样本数量太大：
- jpn_hotel: 1092 samples
- zho_laptop: 1673 samples
- eng_restaurant: 1504 samples
- **Total: 4269 samples**
- **预计时间: 10.7 小时**

## 方案对比

### 方案 A: 使用 Dev Set（快速，但不够严谨）

**优点**：
- 快速（约 1.5 小时，852 samples）
- 立即可用
- 足够证明方法的有效性

**缺点**：
- Dev set 可能被过度优化
- 论文中通常使用 test set

**适用场景**：
- 快速验证方法
- 内部实验和调试

### 方案 B: 使用 Test Set（严谨，但耗时）

**优点**：
- 真正的盲测
- 论文中的标准做法
- 更有说服力

**缺点**：
- 需要 10+ 小时
- 需要先运行 baseline_pure 的 test set（也需要几小时）

**适用场景**：
- 最终论文结果
- 正式对比

### 方案 C: 混合方案（推荐）

**Dev set 用于快速验证**：
1. 运行 prompt baseline (dev) - 1.5 小时
2. 对比 baseline_pure (dev) - 立即可用
3. 验证方法有效性

**Test set 用于最终论文**：
1. 后台运行 baseline_pure (test) - 几小时
2. 后台运行 prompt baseline (test) - 10 小时
3. 用于论文的最终结果

## 推荐行动

### 立即行动：Dev Set 验证

```bash
# 运行 dev set（快速验证）
bash scripts/experiments/prompt_baseline_qwen3_8b/run_key_datasets.sh
```

预计时间：1.5 小时

### 后台运行：Test Set 准备

```bash
# 1. 先运行 baseline_pure 的 test set
for dataset in jpn_hotel zho_laptop eng_restaurant; do
    # 修改配置：run_test: true
    sed -i 's/run_test: false/run_test: true/' scripts/experiments/baseline_pure/${dataset}_baseline_pure.yaml

    # 重新运行（只会运行 test，不会重新训练）
    python3 src/train/train_small_llm_va.py \
        --config scripts/experiments/baseline_pure/${dataset}_baseline_pure.yaml \
        --resume outputs/runs/*${dataset}_baseline_pure_seed42/checkpoints/best.pt
done

# 2. 运行 prompt baseline 的 test set
nohup bash scripts/experiments/prompt_baseline_qwen3_8b/run_test_key_datasets.sh > prompt_test.log 2>&1 &
```

## 当前建议

**先用 Dev Set 验证**：
1. 证明方法有效
2. 快速得到结果
3. 决定是否值得运行 test set

**如果 Dev Set 结果好**：
1. 后台运行 test set
2. 用于最终论文

**如果 Dev Set 结果不好**：
1. 不需要运行 test set
2. 重新考虑方法

## 时间估算

| 任务 | 样本数 | 时间 |
|------|--------|------|
| Prompt baseline (dev) | 852 | 1.5 小时 |
| Prompt baseline (test) | 4269 | 10.7 小时 |
| Baseline_pure test eval | 4269 | 0.5 小时 |

## 下一步

你想：
1. **先运行 dev set**（1.5 小时，快速验证）
2. **直接运行 test set**（10+ 小时，最终结果）
3. **两者都运行**（dev 先，test 后台）
