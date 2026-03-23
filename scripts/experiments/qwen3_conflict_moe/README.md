# Qwen3 Conflict + MoE Sandbox

This directory isolates multilingual conflict-analysis experiments from the main `qwen3_w123_main_table` line.

## What is here

- `generate_stage2_conflict_configs.py`
  - materializes a small Stage1/Stage2 conflict-analysis suite under `generated/`
- `run_task.sh`
  - runs the isolated Stage1 or any generated Stage2 task
- `generated/`
  - written by the generator; safe to regenerate

## Generated configs

The generator writes these tags as standalone YAML files:

- `qwen3_conflict_stage1_12ds`
- `qwen3_conflict_stage2_12ds_ref`
- `qwen3_conflict_stage2_12ds_loso_jpn_hotel`
- `qwen3_conflict_stage2_12ds_loso_jpn_finance`
- `qwen3_conflict_stage2_12ds_loso_rus_restaurant`
- `qwen3_conflict_stage2_12ds_loso_zho_finance`
- `qwen3_conflict_stage2_12ds_loso_zho_environmental_protection`
- `qwen3_conflict_stage2_12ds_loso_pcm_politics`
- `qwen3_conflict_stage2_12ds_restore_eng_environmental_protection`
- `qwen3_conflict_stage2_12ds_weight_added_half`
- `qwen3_conflict_stage2_12ds_weight_added_quarter`
- `qwen3_conflict_stage2_12ds_weight_cjk_soft`
- `qwen3_conflict_stage2_12ds_moe_ref`
- `qwen3_conflict_stage2_12ds_moe_added_half`

## Typical flow

Generate configs:

```bash
python scripts/experiments/qwen3_conflict_moe/generate_stage2_conflict_configs.py
```

Run isolated Stage1:

```bash
bash scripts/experiments/qwen3_conflict_moe/run_task.sh \
  qwen3_conflict_stage1_12ds \
  0 \
  /tmp/qwen3_conflict_moe
```

Run a leave-one-source-out Stage2:

```bash
bash scripts/experiments/qwen3_conflict_moe/run_task.sh \
  qwen3_conflict_stage2_12ds_loso_jpn_finance \
  0 \
  /tmp/qwen3_conflict_moe
```

Run the minimal MoE Stage2:

```bash
bash scripts/experiments/qwen3_conflict_moe/run_task.sh \
  qwen3_conflict_stage2_12ds_moe_ref \
  0 \
  /tmp/qwen3_conflict_moe
```
