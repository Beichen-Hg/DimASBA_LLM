# Qwen3 W1+W2+W3 Main Table Runlist

## Scope

This runlist fixes a single, executable protocol for the clean Qwen3-8B main table:

1. `Prompt baseline`
2. `Baseline pure`
3. `+W1`
4. `+W1+W2`
5. `+W1+W2+W3`

The backbone is fixed to `Qwen3-8B-Base`.

The evaluation targets are fixed to:

- `jpn_hotel`
- `eng_restaurant`
- `zho_laptop`

The training pool for rows 2-5 is fixed to `search8`, implemented with:

- primary dataset: `jpn_hotel`
- auxiliary sources: the other 7 search-group datasets, each with `weight=1.0`

This is the most executable approximation of unified search8 training under the current codebase.

## Important constraint

Current training code does not natively support macro-dev checkpoint selection over all search8 datasets.

So this protocol standardizes the following behavior:

- train a single unified checkpoint with the fixed config below
- keep the emitted checkpoint from the run directory
- evaluate that checkpoint post hoc on the fixed key3 target list
- use the post hoc key3 test results as the main table source

## Config registry

### Prompt / target dataset configs

- `configs/methods/small_llm_qwen3_8b_base_jpn_hotel.yaml`
- `configs/methods/small_llm_qwen3_8b_base_eng_restaurant.yaml`
- `configs/methods/small_llm_qwen3_8b_base_zho_laptop.yaml`

### Unified training configs

- `scripts/experiments/qwen3_w123_main_table/search8_qwen3_baseline_pure.yaml`
- `scripts/experiments/qwen3_w123_main_table/search8_qwen3_w1_direct.yaml`
- `scripts/experiments/qwen3_w123_main_table/search8_qwen3_w2_stage1.yaml`
- `scripts/experiments/qwen3_w123_main_table/search8_qwen3_w2_stage2.yaml`
- `scripts/experiments/qwen3_w123_main_table/search8_qwen3_w3_stage2.yaml`
- `scripts/experiments/qwen3_w123_main_table/search8_qwen3_w3_stage2_ordinal.yaml`
- `scripts/experiments/qwen3_w123_main_table/search8_qwen3_family_split_stage1_alpha.yaml`
- `scripts/experiments/qwen3_w123_main_table/search8_qwen3_family_split_stage2_cjk.yaml`

## Row definition

| Main-table row | Training config | Meaning |
|---|---|---|
| `Prompt baseline` | per-target prompt config | zero-shot generation with Qwen3-8B |
| `Baseline pure` | `search8_qwen3_baseline_pure.yaml` | `last_token + linear + freeze0` |
| `+W1` | `search8_qwen3_w1_direct.yaml` | direct hardening: `gated_last_mean + dual_mlp + freeze24` |
| `+W1+W2` | `search8_qwen3_w2_stage1.yaml` then `search8_qwen3_w2_stage2.yaml` | staged optimization |
| `+W1+W2+W3` | `search8_qwen3_w2_stage1.yaml` then `search8_qwen3_w3_stage2_ordinal.yaml` | staged + anti-collapse on A, compatible with `batch_size=1` |

## Appendix: Family-Split Two-Stage Trial

This appendix trial operationalizes a stricter two-class family-aware schedule:

- `Stage1 / alpha`: `eng_restaurant`, `eng_laptop`, `eng_environmental_protection`, `deu_politics`, `ukr_restaurant`
- `Stage2 / cjk`: `jpn_hotel`, `zho_laptop`, `zho_restaurant`

The intended interpretation is:

- use the larger alphabetic group to form a broader initial geometry
- then harden on the tighter CJK / nearby-script group

Task entrypoint:

```bash
bash scripts/experiments/qwen3_w123_main_table/run_task.sh \
  family_split_alpha_to_cjk \
  0 \
  /tmp/qwen3_family_split_alpha_to_cjk
```

Main source file after eval:

- `outputs/evals/qwen3_w123_main_table/family_split_alpha_to_cjk/summary.json`

## Working directory

All commands below assume:

```bash
cd /home/zolihkmu/proposal/project
```

## Step 1: Prompt baseline

Run the three test-set prompt baselines if you need to regenerate them.

### `jpn_hotel`

```bash
python scripts/run_local_llm_prompt_baseline.py \
  --config configs/methods/small_llm_qwen3_8b_base_jpn_hotel.yaml \
  --split test \
  --output outputs/prompt_baselines_qwen3_8b/jpn_hotel/qwen3_8b_base_test.jsonl \
  --model_name outputs/cache/hf_models/Qwen__Qwen3-8B-Base \
  --prompt_version v2 \
  --temperature 0.3 \
  --max_new_tokens 512 \
  --failure_policy neutral

python scripts/eval_prompt_baseline_va.py \
  --config configs/methods/small_llm_qwen3_8b_base_jpn_hotel.yaml \
  --predictions outputs/prompt_baselines_qwen3_8b/jpn_hotel/qwen3_8b_base_test.jsonl \
  --split test
```

### `eng_restaurant`

```bash
python scripts/run_local_llm_prompt_baseline.py \
  --config configs/methods/small_llm_qwen3_8b_base_eng_restaurant.yaml \
  --split test \
  --output outputs/prompt_baselines_qwen3_8b/eng_restaurant/qwen3_8b_base_test.jsonl \
  --model_name outputs/cache/hf_models/Qwen__Qwen3-8B-Base \
  --prompt_version v2 \
  --temperature 0.3 \
  --max_new_tokens 512 \
  --failure_policy neutral

python scripts/eval_prompt_baseline_va.py \
  --config configs/methods/small_llm_qwen3_8b_base_eng_restaurant.yaml \
  --predictions outputs/prompt_baselines_qwen3_8b/eng_restaurant/qwen3_8b_base_test.jsonl \
  --split test
```

### `zho_laptop`

```bash
python scripts/run_local_llm_prompt_baseline.py \
  --config configs/methods/small_llm_qwen3_8b_base_zho_laptop.yaml \
  --split test \
  --output outputs/prompt_baselines_qwen3_8b/zho_laptop/qwen3_8b_base_test.jsonl \
  --model_name outputs/cache/hf_models/Qwen__Qwen3-8B-Base \
  --prompt_version v2 \
  --temperature 0.3 \
  --max_new_tokens 512 \
  --failure_policy neutral

python scripts/eval_prompt_baseline_va.py \
  --config configs/methods/small_llm_qwen3_8b_base_zho_laptop.yaml \
  --predictions outputs/prompt_baselines_qwen3_8b/zho_laptop/qwen3_8b_base_test.jsonl \
  --split test
```

Prompt row source files:

- `outputs/prompt_baselines_qwen3_8b/jpn_hotel/qwen3_8b_base_test_metrics.json`
- `outputs/prompt_baselines_qwen3_8b/eng_restaurant/qwen3_8b_base_test_metrics.json`
- `outputs/prompt_baselines_qwen3_8b/zho_laptop/qwen3_8b_base_test_metrics.json`

## Step 2: Baseline pure

### Train

```bash
bash scripts/run_one.sh 42 scripts/experiments/qwen3_w123_main_table/search8_qwen3_baseline_pure.yaml
```

### Resolve latest run dir

```bash
BASELINE_PURE_RUN=$(ls -td outputs/runs/*search8_qwen3_baseline_pure_seed42 | head -1)
echo "$BASELINE_PURE_RUN"
```

### Evaluate on key3

```bash
python scripts/eval_small_llm_unified_checkpoint.py \
  --checkpoint_run "$BASELINE_PURE_RUN" \
  --targets jpn_hotel,eng_restaurant,zho_laptop \
  --run_test \
  --output_dir outputs/evals/qwen3_w123_main_table/baseline_pure
```

Main source file:

- `outputs/evals/qwen3_w123_main_table/baseline_pure/summary.json`

## Step 3: `+W1`

### Train

```bash
bash scripts/run_one.sh 42 scripts/experiments/qwen3_w123_main_table/search8_qwen3_w1_direct.yaml
```

### Resolve latest run dir

```bash
W1_RUN=$(ls -td outputs/runs/*search8_qwen3_w1_direct_seed42 | head -1)
echo "$W1_RUN"
```

### Evaluate on key3

```bash
python scripts/eval_small_llm_unified_checkpoint.py \
  --checkpoint_run "$W1_RUN" \
  --targets jpn_hotel,eng_restaurant,zho_laptop \
  --run_test \
  --output_dir outputs/evals/qwen3_w123_main_table/w1_direct
```

Main source file:

- `outputs/evals/qwen3_w123_main_table/w1_direct/summary.json`

## Step 4: `+W1+W2`

### Train shared Stage1

```bash
bash scripts/run_one.sh 42 scripts/experiments/qwen3_w123_main_table/search8_qwen3_w2_stage1.yaml
```

### Resolve latest Stage1 run dir

```bash
W2_STAGE1_RUN=$(ls -td outputs/runs/*search8_qwen3_w2_stage1_seed42 | head -1)
echo "$W2_STAGE1_RUN"
```

### Materialize Stage2 config with real `pretrain_from`

```bash
cp scripts/experiments/qwen3_w123_main_table/search8_qwen3_w2_stage2.yaml /tmp/search8_qwen3_w2_stage2.run.yaml
sed -i "s|__STAGE1_RUN__|$W2_STAGE1_RUN|g" /tmp/search8_qwen3_w2_stage2.run.yaml
```

### Train Stage2

```bash
bash scripts/run_one.sh 42 /tmp/search8_qwen3_w2_stage2.run.yaml
```

### Resolve latest Stage2 run dir

```bash
W2_RUN=$(ls -td outputs/runs/*search8_qwen3_w2_stage2_seed42 | head -1)
echo "$W2_RUN"
```

### Evaluate on key3

```bash
python scripts/eval_small_llm_unified_checkpoint.py \
  --checkpoint_run "$W2_RUN" \
  --targets jpn_hotel,eng_restaurant,zho_laptop \
  --run_test \
  --output_dir outputs/evals/qwen3_w123_main_table/w1_w2
```

Main source file:

- `outputs/evals/qwen3_w123_main_table/w1_w2/summary.json`

## Step 5: `+W1+W2+W3` ordinal rerun

The legacy `search8_qwen3_w3_stage2.yaml` uses `arousal_anti_collapse.mode=distribution`.
That objective is a no-op under `batch_size=1`, so the executable W3 row should use the
batch-size-compatible ordinal variant below.

Reuse the same Stage1 checkpoint from Step 4.

### Materialize W3 Stage2 config with real `pretrain_from`

```bash
cp scripts/experiments/qwen3_w123_main_table/search8_qwen3_w3_stage2_ordinal.yaml /tmp/search8_qwen3_w3_stage2_ordinal.run.yaml
sed -i "s|__STAGE1_RUN__|$W2_STAGE1_RUN|g" /tmp/search8_qwen3_w3_stage2_ordinal.run.yaml
```

### Train W3 Stage2

```bash
bash scripts/run_one.sh 42 /tmp/search8_qwen3_w3_stage2_ordinal.run.yaml
```

### Resolve latest W3 run dir

```bash
W3_RUN=$(ls -td outputs/runs/*search8_qwen3_w3_stage2_ordinal_seed42 | head -1)
echo "$W3_RUN"
```

### Evaluate on key3

```bash
python scripts/eval_small_llm_unified_checkpoint.py \
  --checkpoint_run "$W3_RUN" \
  --targets jpn_hotel,eng_restaurant,zho_laptop \
  --run_test \
  --output_dir outputs/evals/qwen3_w123_main_table/w1_w2_w3_ordinal
```

Main source file:

- `outputs/evals/qwen3_w123_main_table/w1_w2_w3_ordinal/summary.json`

## Training order

Run in this fixed order:

1. Prompt baseline
2. Baseline pure
3. `+W1`
4. `W2 Stage1`
5. `+W1+W2`
6. `+W1+W2+W3`

This keeps one shared Stage1 checkpoint for both staged rows.

## Final table fields

### Main test table

Use these fields for the clean 5-row Qwen3 table:

- `Method`
- `Backbone`
- `Train pool`
- `Training mode`
- `jpn_hotel test RMSE_VA`
- `eng_restaurant test RMSE_VA`
- `zho_laptop test RMSE_VA`
- `key3 macro test RMSE_VA`
- `key3 macro test CCC_macro`
- `key3 macro test PCC_macro`

Recommended row values:

- `Prompt baseline`
- `Baseline pure`
- `+W1`
- `+W1+W2`
- `+W1+W2+W3`

### Prompt reliability appendix fields

Add these prompt-only fields in a side table or appendix:

- `coverage`
- `unparsable_rate`
- `ccc_macro`
- `pcc_macro`

### W3 diagnostic table

Use these per-dataset fields for the W3 diagnostic table:

- `test_rmse_a`
- `test_pcc_a`
- `test_ccc_a`
- `test_pred_std_a`
- `test_true_std_a`
- `test_std_gap_a`

### File-to-field mapping

For prompt baseline rows, read per-dataset fields from:

- `outputs/prompt_baselines_qwen3_8b/<dataset>/qwen3_8b_base_test_metrics.json`

For rows 2-5, read macro and per-target fields from:

- `outputs/evals/qwen3_w123_main_table/<method>/summary.json`

Per-target metrics live under:

- `targets[*].test_rmse_va`
- `targets[*].test_rmse_a`
- `targets[*].test_pcc_a`
- `targets[*].test_ccc_a`
- `targets[*].test_pred_std_a`
- `targets[*].test_true_std_a`
- `targets[*].test_std_gap_a`

Macro metrics live at top level:

- `test_macro_rmse_va`
- `test_macro_ccc_macro`
- `test_macro_pcc_macro`

## Non-goals for this runlist

This protocol intentionally does not include:

- backbone switching
- family-aware co-training
- teacher coupling
- auxiliary-data weighting search
- calibration
- recipe explosion beyond `W1/W2/W3`
