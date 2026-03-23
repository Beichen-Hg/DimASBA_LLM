# Small-LLM Stage2 Backbone-Only Loading Checklist

**目的**: 确保 `Stage1 -> Stage2` 时，只继承 backbone / LoRA 权重，而不错误继承 Stage1 的 `last_token + linear` head。

## 1. 结构前提检查

- `Stage1` 使用 `last_token + linear`
- `Stage2` 使用 `gated_last_mean + dual_mlp`
- 因此两阶段 **head 结构不兼容**，不能整模型无差别加载

## 2. 配置检查

建议在 Stage2 配置中显式写：

```yaml
pretrain_from: outputs/runs/<stage1_run_dir>
pretrain_load:
  load_backbone: true
  load_head: never
```

说明：
- `load_backbone: true`：继承底座参数 / LoRA
- `load_head: never`：强制跳过旧 head

如果不显式写，当前代码默认使用 `load_head: if_compatible`，遇到 head/pooling 不兼容时会自动跳过并记录日志。

## 3. 代码路径检查

训练入口：
- `project/src/train/train_small_llm_va.py`

需要确认：
- `_load_checkpoint(...)` 支持 `load_backbone` / `load_head`
- `pretrain_from` 加载时传入了 `cfg=cfg`
- 最终 best checkpoint 回载时使用 `load_head="always"`，避免本 run 的 head 被跳过

## 4. 日志检查

启动 Stage2 后，应在日志里看到类似信息：

- 成功加载 `backbone` 或 `backbone_peft`
- `head.skip_reason = head_type_mismatch` 或 `pooling_mismatch` 或 `disabled_by_policy`

这表示：
- backbone 继承生效
- Stage1 head 没有被错误载入 Stage2

## 5. 新模块初始化检查

Stage2 下列模块应为**随机初始化**：

- `gated_last_mean` 的 `pool_gate`
- `dual_mlp` head 全部参数

不要从 Stage1 checkpoint 中继承这些参数。

## 6. 优化器与 warmup 检查

必须保证：
- checkpoint 加载发生在 optimizer 构建之前
- `warmup_ratio` 在 Stage2 保持非零（建议 `0.1`）

原因：
- 新 head / pooling 是随机初始化
- family-aware sampling 也会改变梯度分布
- warmup 用于让新 readout 平滑追赶已经学到基础 VA 几何的 backbone

## 7. 训练稳定性检查

建议记录：
- `dev_macro_rmse_search8`
- `dev_macro_ccc_search8`
- `dev_macro_pcc_search8`
- `pred_std_v`, `pred_std_a`
- `effective_batch_size`

若出现：
- CCC 持续偏低
- 预测标准差明显塌缩
- loss 在多语言混合中大幅震荡

优先排查：
1. 是否错误加载了 Stage1 head
2. `grad_accum` 是否过小（建议 `EBS >= 8`）
3. warmup 是否被关闭或过短

## 8. 推荐验收结论

只有当下面三条同时满足时，才认为 Stage2 继承链路正确：

- backbone/LoRA 已加载
- Stage1 head 被明确跳过
- Stage2 新 head/pooling 正常收敛且 CCC 不塌缩
