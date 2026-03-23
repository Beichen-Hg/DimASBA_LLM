# W3 Paper-Aligned Pilot Configs

These configs are direct pilot runs for the paper-inspired `P0` and `P2` ideas,
starting from the existing `W2` stage-2 checkpoint:

- `outputs/runs/20260318_034311_search8_qwen3_w2_stage2_seed42`

They are designed to run via:

```bash
cd /home/zolihkmu/proposal/project
bash scripts/run_one.sh 42 <config-path-or-tag>
```

## P0: Quantile + Calibration

### JPN Hotel

```bash
bash scripts/run_one.sh 42 configs/methods/w3_paper_aligned/w3_p0_quantile_calib_jpn_hotel_pilot.yaml
```

### ENG Environmental Protection

```bash
bash scripts/run_one.sh 42 configs/methods/w3_paper_aligned/w3_p0_quantile_calib_eng_environmental_protection_pilot.yaml
```

## P2: LDS on A

### JPN Hotel

```bash
bash scripts/run_one.sh 42 configs/methods/w3_paper_aligned/w3_p2_lds_a_jpn_hotel_pilot.yaml
```

### ENG Environmental Protection

```bash
bash scripts/run_one.sh 42 configs/methods/w3_paper_aligned/w3_p2_lds_a_eng_environmental_protection_pilot.yaml
```

## Notes

- These are `pilot` configs:
  - target-only adaptation from the `W2` checkpoint
  - `n_epochs=1`
  - `run_test=true`
- `P0` currently uses the existing calibration implementation, which calibrates both `V` and `A`.
- `P2` isolates `LDS` and keeps `va_calibration=false`.
