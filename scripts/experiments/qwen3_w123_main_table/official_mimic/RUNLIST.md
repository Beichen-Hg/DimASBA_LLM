# Official-Mimic Workflow Runlist

## Scope

This directory is for runs that keep **our own local backbone** but switch the
**training/testing workflow** to the official-paper style as closely as the
current codebase supports.

Use this directory when the goal is:

1. keep the backbone fixed to our local `Qwen3-8B-Base`
2. mimic the official Track A supervised workflow shape
3. keep this protocol clearly separate from `official_aligned`

## What this workflow matches

These configs intentionally follow the official-paper workflow constraints that
are already recorded in the repo:

- generative supervised fine-tuning
- target output is exactly `[valence#arousal]`
- explicit `4-bit QLoRA`
- single-target dataset training
- official JSONL prediction export

In current code terms that means:

- `task: small_llm_va_generative`
- `small_llm.quantization.load_in_4bit: true`
- `run_test: true`
- one target dataset per run

For the current strict-repro line, prefer:

- `generative.loss_scope: full_sequence`

This makes the entire supervised text participate in causal LM loss, instead of
masking prompt tokens and training only on the answer span.

## Checkpoint policy

For baseline reproduction, the default policy is:

- train for the full fixed budget of `5` epochs
- report results from `checkpoint_last.pt`

`checkpoint.pt` may still be saved internally as the best-dev checkpoint for diagnostics,
but it is not the default reported baseline checkpoint.

## Current Baseline Split

Current project decision:

- Track A main baseline:
  - use `Qwen3-8B + aspect : text`
  - keep the official-mimic training budget (`4-bit QLoRA`, `AdamW`, `linear`, `2e-5`, `bs=4`, `5 epochs`)
  - always report `checkpoint_last.pt`

- Track B main baseline:
  - use the original `official_mimic_qwen3_8b` rerun-flow
  - keep chat / aspect-conditioned generative input
  - keep the same training budget (`4-bit QLoRA`, `AdamW`, `linear`, `2e-5`, `bs=4`, `5 epochs`)
  - always report `checkpoint_last.pt`

Track A canonical config:

- `scripts/experiments/qwen3_w123_main_table/official_mimic/official_mimic_qwen3_8b_eng_restaurant_generative_4bit_bs4_aspect_colon_rerun.yaml`

Track A reference run:

- `outputs/runs/20260321_050912_official_mimic_qwen3_8b_eng_restaurant_generative_4bit_bs4_aspect_colon_rerun_seed42`

Track A reference test result:

- `eng_restaurant`: `RMSE_VA = 1.5887` (`checkpoint_last.pt`)

Track B config family:

- `scripts/experiments/qwen3_w123_main_table/official_mimic/official_mimic_qwen3_8b_eng_environmental_protection_generative_4bit_bs4_rerun.yaml`
- `scripts/experiments/qwen3_w123_main_table/official_mimic/official_mimic_qwen3_8b_deu_politics_generative_4bit_bs4_rerun.yaml`
- `scripts/experiments/qwen3_w123_main_table/official_mimic/official_mimic_qwen3_8b_zho_environmental_protection_generative_4bit_bs4_rerun.yaml`
- `scripts/experiments/qwen3_w123_main_table/official_mimic/official_mimic_qwen3_8b_pcm_politics_generative_4bit_bs4_rerun.yaml`
- `scripts/experiments/qwen3_w123_main_table/official_mimic/official_mimic_qwen3_8b_swa_politics_generative_4bit_bs4_rerun.yaml`

## What this workflow does not claim

These runs are **not**:

- the older `official_aligned baseline`
- the current `regressor baseline (ours)`
- a strict model-level reproduction of the paper's larger backbones

The backbone remains:

- `outputs/cache/hf_models/Qwen__Qwen3-8B-Base`

So the right wording is:

- `official-mimic workflow (ours backbone)`

## Config registry

- `scripts/experiments/qwen3_w123_main_table/official_mimic/official_mimic_qwen3_8b_eng_restaurant_generative_4bit.yaml`
- `scripts/experiments/qwen3_w123_main_table/official_mimic/official_mimic_qwen3_8b_eng_restaurant_generative_4bit_bs4_aspect_colon_rerun.yaml`
- `scripts/experiments/qwen3_w123_main_table/official_mimic/official_mimic_qwen3_8b_eng_environmental_protection_generative_4bit_bs4_rerun.yaml`
- `scripts/experiments/qwen3_w123_main_table/official_mimic/official_mimic_qwen3_8b_deu_politics_generative_4bit_bs4_rerun.yaml`
- `scripts/experiments/qwen3_w123_main_table/official_mimic/official_mimic_qwen3_8b_zho_environmental_protection_generative_4bit_bs4_rerun.yaml`
- `scripts/experiments/qwen3_w123_main_table/official_mimic/official_mimic_qwen3_8b_pcm_politics_generative_4bit_bs4_rerun.yaml`
- `scripts/experiments/qwen3_w123_main_table/official_mimic/official_mimic_qwen3_8b_swa_politics_generative_4bit_bs4_rerun.yaml`
- `scripts/experiments/qwen3_w123_main_table/official_mimic/official_mimic_qwen3_8b_jpn_hotel_generative_4bit.yaml`
- `scripts/experiments/qwen3_w123_main_table/official_mimic/official_mimic_qwen3_8b_zho_laptop_generative_4bit.yaml`

## Working directory

All commands below assume:

```bash
cd /home/zolihkmu/proposal/project
```

## Run commands

### `eng_restaurant`

```bash
bash scripts/run_one.sh 42 \
  scripts/experiments/qwen3_w123_main_table/official_mimic/official_mimic_qwen3_8b_eng_restaurant_generative_4bit_bs4_aspect_colon_rerun.yaml
```

### `jpn_hotel`

```bash
bash scripts/run_one.sh 42 \
  scripts/experiments/qwen3_w123_main_table/official_mimic/official_mimic_qwen3_8b_jpn_hotel_generative_4bit.yaml
```

### `zho_laptop`

```bash
bash scripts/run_one.sh 42 \
  scripts/experiments/qwen3_w123_main_table/official_mimic/official_mimic_qwen3_8b_zho_laptop_generative_4bit.yaml
```

## Expected outputs

Each run directory under `outputs/runs/` should contain:

- `stdout.log`
- `checkpoint.pt`
- `checkpoint_last.pt`
- `metrics.json`
- `predictions_dev.jsonl`
- `predictions_test.jsonl`
- `predictions.jsonl`
- `generations_dev.jsonl`
- `generations_test.jsonl`

`predictions_test.jsonl` is written in the official DimABSA JSONL format.

When re-evaluating a finished run, default to:

```bash
python scripts/eval_small_llm_generative_checkpoint.py \
  --checkpoint_run <run_dir> \
  --checkpoint_name checkpoint_last.pt \
  --split test
```

## Naming rule

In proposal/paper text, prefer:

- `official-mimic workflow with Qwen3-8B`
- `official-paper-style generative 4-bit QLoRA workflow`

Avoid:

- `official baseline reproduction`
- `official aligned baseline`

because the workflow is official-mimic, but the backbone is still ours.
