# Official-Aligned Baseline Runlist

## Scope

This runlist defines a clean baseline control that is as close as possible to the official `DimABSA` supervised setting while staying executable in the current codebase.

It is intended for one purpose only:

1. run a paper-facing `official-aligned baseline`
2. compare it against our current main-table `Regressor baseline (ours)`

This runlist does **not** include `+W1+W2+W3`.

## Important honesty note

This is a `closest executable official-aligned control`, not a strict reproduction of the official paper baseline.

Current gaps vs the official `DimABSA` supervised baseline:

- the official paper uses generative supervised fine-tuning that outputs `[valence#arousal]`
- the official paper fine-tunes larger backbones such as `Qwen-3 14B` and `GPT-OSS 120B`
- the official paper explicitly uses `4-bit QLoRA`

Current codebase behavior for this runlist:

- `Qwen3-8B-Base`
- `LoRA + last_token + linear head`
- direct numerical regression with `MSE`

So the right paper wording is:

- `official-aligned baseline`: closest executable control
- `Regressor baseline (ours)`: our current main-table baseline

Do not call them the same thing.

## Config registry

- `scripts/experiments/qwen3_w123_main_table/official_aligned/official_aligned_qwen3_jpn_hotel_baseline.yaml`
- `scripts/experiments/qwen3_w123_main_table/official_aligned/official_aligned_qwen3_eng_restaurant_baseline.yaml`
- `scripts/experiments/qwen3_w123_main_table/official_aligned/official_aligned_qwen3_zho_laptop_baseline.yaml`

## What changed vs `Regressor baseline (ours)`

| Item | `Regressor baseline (ours)` | `official-aligned baseline` |
|---|---|---|
| Train pool | `search8` unified training | single target dataset only |
| Auxiliary data | enabled | disabled |
| Loss | `huber` | `mse` |
| Learning rate | `2e-4` | `2e-5` |
| Scheduler | `cosine` | `linear` |
| Epochs | `4` | `5` |
| Effective batch | `8` | `4` |
| Pooling | `last_token` | `last_token` |
| Head | `linear` | `linear` |
| Freeze | `0` | `0` |
| VA target normalization | enabled | disabled |
| Prompt wording | project-specific regressor prompt | official-style aspect/text wording |

## Minimum experiment matrix

The minimum clean matrix is exactly three runs:

| Priority | Dataset | Config | Purpose |
|---|---|---|---|
| 1 | `jpn_hotel` | `official_aligned_qwen3_jpn_hotel_baseline.yaml` | hardest key dataset and strongest protocol sanity check |
| 2 | `eng_restaurant` | `official_aligned_qwen3_eng_restaurant_baseline.yaml` | English restaurant comparison against official Table 3 |
| 3 | `zho_laptop` | `official_aligned_qwen3_zho_laptop_baseline.yaml` | Chinese laptop comparison against official Table 3 |

If budget is extremely tight, run `jpn_hotel` first.

If the goal is a clean paper-facing comparison table, run all three.

## Working directory

All commands below assume:

```bash
cd /home/zolihkmu/proposal/project
```

## Run commands

### `jpn_hotel`

```bash
bash scripts/run_one.sh 42 scripts/experiments/qwen3_w123_main_table/official_aligned/official_aligned_qwen3_jpn_hotel_baseline.yaml

OA_JPN_RUN=$(ls -td outputs/runs/*official_aligned_qwen3_jpn_hotel_baseline_seed42 | head -1)
echo "$OA_JPN_RUN"

python scripts/eval_small_llm_unified_checkpoint.py \
  --checkpoint_run "$OA_JPN_RUN" \
  --targets jpn_hotel \
  --run_test \
  --output_dir outputs/evals/official_aligned_baseline/jpn_hotel
```

### `eng_restaurant`

```bash
bash scripts/run_one.sh 42 scripts/experiments/qwen3_w123_main_table/official_aligned/official_aligned_qwen3_eng_restaurant_baseline.yaml

OA_ENG_REST_RUN=$(ls -td outputs/runs/*official_aligned_qwen3_eng_restaurant_baseline_seed42 | head -1)
echo "$OA_ENG_REST_RUN"

python scripts/eval_small_llm_unified_checkpoint.py \
  --checkpoint_run "$OA_ENG_REST_RUN" \
  --targets eng_restaurant \
  --run_test \
  --output_dir outputs/evals/official_aligned_baseline/eng_restaurant
```

### `zho_laptop`

```bash
bash scripts/run_one.sh 42 scripts/experiments/qwen3_w123_main_table/official_aligned/official_aligned_qwen3_zho_laptop_baseline.yaml

OA_ZHO_LAP_RUN=$(ls -td outputs/runs/*official_aligned_qwen3_zho_laptop_baseline_seed42 | head -1)
echo "$OA_ZHO_LAP_RUN"

python scripts/eval_small_llm_unified_checkpoint.py \
  --checkpoint_run "$OA_ZHO_LAP_RUN" \
  --targets zho_laptop \
  --run_test \
  --output_dir outputs/evals/official_aligned_baseline/zho_laptop
```

## Source of truth

Use only these files when filling the paper-facing comparison table:

- `outputs/evals/official_aligned_baseline/jpn_hotel/summary.json`
- `outputs/evals/official_aligned_baseline/eng_restaurant/summary.json`
- `outputs/evals/official_aligned_baseline/zho_laptop/summary.json`

## Recommended comparison table

Use this exact schema when comparing official-aligned control against our current result:

| Method | Protocol | Test set | n | RMSE_VA | RMSE_V | RMSE_A | PCC_V | PCC_A |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Prompt baseline | prompt-only | `jpn_hotel` |  |  |  |  |  |  |
| Official-aligned baseline | single-dataset control | `jpn_hotel` |  |  |  |  |  |  |
| Regressor baseline (ours) | search8 unified | `jpn_hotel` |  |  |  |  |  |  |

Repeat the same three-row block for:

- `eng_restaurant`
- `zho_laptop`

## Paper wording suggestion

Recommended wording:

> We compare our main-table regressor baseline against a closest executable official-aligned control that matches the official single-dataset supervised protocol as closely as the current codebase allows, while keeping our main-table pipeline unchanged.
