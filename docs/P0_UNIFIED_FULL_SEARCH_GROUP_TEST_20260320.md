# P0-unified Full Search-Group Test Results

Source summaries:
- `outputs/evals/qwen3_w123_main_table/w3_p0_quantile_unified_jpn_hotel/summary.json`
- `outputs/evals/qwen3_w123_main_table/w3_p0_quantile_unified_eng_restaurant/summary.json`
- `outputs/evals/qwen3_w123_main_table/w3_p0_quantile_unified_zho_laptop/summary.json`
- `outputs/evals/qwen3_w123_main_table/w3_p0_quantile_unified_remaining_part1/summary.json`
- `outputs/evals/qwen3_w123_main_table/w3_p0_quantile_unified_remaining_part2/summary.json`

## Test results by dataset

| Dataset | Track | Domain | RMSE_VA | RMSE_V | RMSE_A | PCC_V | PCC_A | std_gap_a |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `deu_politics` | B | politics | 1.362365 | 0.878868 | 1.040975 | 0.881968 | 0.611930 | 0.574666 |
| `eng_environmental_protection` | B | environmental_protection | 1.549691 | 1.270458 | 0.887398 | 0.811360 | 0.515357 | 0.299136 |
| `eng_laptop` | A | laptop | 1.239671 | 0.988030 | 0.748719 | 0.884117 | 0.568175 | 0.016258 |
| `eng_restaurant` | A | restaurant | 1.195282 | 0.944397 | 0.732676 | 0.896333 | 0.638234 | 0.083813 |
| `jpn_hotel` | A | hotel | 0.595710 | 0.478087 | 0.355391 | 0.950448 | 0.790314 | 0.045469 |
| `ukr_restaurant` | A | restaurant | 1.414705 | 0.873976 | 1.112455 | 0.905527 | 0.584233 | 0.352251 |
| `zho_laptop` | A | laptop | 0.662218 | 0.470598 | 0.465907 | 0.912736 | 0.726558 | 0.103893 |
| `zho_restaurant` | A | restaurant | 0.978863 | 0.576622 | 0.790999 | 0.868121 | 0.554780 | 0.411998 |

## Macro summary across 8 search-group datasets

| Metric | Value |
|---|---:|
| `macro_rmse_va` | 1.124813 |
| `macro_rmse_a` | 0.766815 |
| `macro_pcc_a` | 0.623698 |
| `macro_std_gap_a` | 0.235935 |

## Quick takeaways

- The strongest P0 test sets are `jpn_hotel` and `zho_laptop`.
- `eng_restaurant` remains competitive and is one of the best `A`-side results among the English datasets.
- `deu_politics`, `ukr_restaurant`, and `zho_restaurant` still show substantial `A` dispersion mismatch.
- `eng_environmental_protection` remains a hard case under the unified P0 setting.
