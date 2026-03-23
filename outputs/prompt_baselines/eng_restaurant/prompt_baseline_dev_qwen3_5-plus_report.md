# Prompt Baseline Evaluation

- `config`: `configs/methods/small_llm_qwen3_8b_base_eng_restaurant.yaml`
- `predictions`: `outputs/prompt_baselines/eng_restaurant/prompt_baseline_dev_qwen3_5-plus.jsonl`
- `split`: `dev`

## Metrics

| Metric | Value |
|---|---:|
| num_gold | 340 |
| num_joined | 340 |
| num_missing_predictions | 0 |
| coverage | 1.0 |
| rmse_v | 0.654342 |
| rmse_a | 0.659797 |
| rmse_va | 0.929244 |
| pcc_v | 0.947764 |
| pcc_a | 0.749456 |
| pcc_macro | 0.84861 |
| ccc_v | 0.932285 |
| ccc_a | 0.675071 |
| ccc_macro | 0.803678 |
| pred_mean_v | 6.729412 |
| pred_std_v | 1.911825 |
| pred_mean_a | 6.581176 |
| pred_std_a | 0.727485 |
| true_mean_v | 6.581294 |
| true_std_v | 1.626639 |
| true_mean_a | 6.931294 |
| true_std_a | 0.829433 |
| num_parse_failed_rows | 15 |
| unparsable_rate | 0.044118 |