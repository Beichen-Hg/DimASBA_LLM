# W2 / W3-ordinal / P0-unified Full 8-Dataset Test Comparison

Source summaries:
- `outputs/evals/qwen3_w123_main_table/w1_w2/summary.json`
- `outputs/evals/qwen3_w123_main_table/w1_w2_remaining_search_group/summary.json`
- `outputs/evals/qwen3_w123_main_table/w1_w2_w3_ordinal/summary.json`
- `outputs/evals/qwen3_w123_main_table/w1_w2_w3_ordinal_remaining_search_group/summary.json`
- `outputs/evals/qwen3_w123_main_table/w3_p0_quantile_unified_jpn_hotel/summary.json`
- `outputs/evals/qwen3_w123_main_table/w3_p0_quantile_unified_eng_restaurant/summary.json`
- `outputs/evals/qwen3_w123_main_table/w3_p0_quantile_unified_zho_laptop/summary.json`
- `outputs/evals/qwen3_w123_main_table/w3_p0_quantile_unified_remaining_part1/summary.json`
- `outputs/evals/qwen3_w123_main_table/w3_p0_quantile_unified_remaining_part2/summary.json`

## Per-dataset test comparison

| Dataset | Track | Domain | W2 RMSE_VA | W3-ordinal RMSE_VA | P0-unified RMSE_VA | W2 RMSE_A | W3-ordinal RMSE_A | P0-unified RMSE_A | W2 PCC_A | W3-ordinal PCC_A | P0-unified PCC_A | W2 std_gap_a | W3-ordinal std_gap_a | P0-unified std_gap_a |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `deu_politics` | B | politics | 1.342054 | 1.362711 | 1.362365 | 1.034477 | 1.047303 | 1.040975 | 0.607608 | 0.607651 | 0.611930 | 0.333695 | 0.267780 | 0.574666 |
| `eng_environmental_protection` | B | environmental_protection | 1.522451 | 1.529764 | 1.549691 | 0.974866 | 0.983175 | 0.887398 | 0.490488 | 0.497241 | 0.515357 | 0.091927 | 0.059293 | 0.299136 |
| `eng_laptop` | A | laptop | 1.260672 | 1.263600 | 1.239671 | 0.812513 | 0.819721 | 0.748719 | 0.549548 | 0.550507 | 0.568175 | 0.036630 | 0.050815 | 0.016258 |
| `eng_restaurant` | A | restaurant | 1.259980 | 1.265937 | 1.195282 | 0.839749 | 0.844906 | 0.732676 | 0.615457 | 0.615767 | 0.638234 | 0.185397 | 0.198415 | 0.083813 |
| `jpn_hotel` | A | hotel | 0.568877 | 0.567327 | 0.595710 | 0.359004 | 0.358364 | 0.355391 | 0.780705 | 0.785888 | 0.790314 | 0.064056 | 0.051023 | 0.045469 |
| `ukr_restaurant` | A | restaurant | 1.377891 | 1.410487 | 1.414705 | 1.103334 | 1.136235 | 1.112455 | 0.610246 | 0.612007 | 0.584233 | 0.318087 | 0.324537 | 0.352251 |
| `zho_laptop` | A | laptop | 0.639364 | 0.644600 | 0.662218 | 0.452101 | 0.459221 | 0.465907 | 0.739735 | 0.738444 | 0.726558 | 0.126096 | 0.086604 | 0.103893 |
| `zho_restaurant` | A | restaurant | 0.941114 | 0.934400 | 0.978863 | 0.750738 | 0.742513 | 0.790999 | 0.611294 | 0.616879 | 0.554780 | 0.439488 | 0.407148 | 0.411998 |

## Macro averages over 8 datasets

| Method | Macro RMSE_VA | Macro RMSE_A | Macro PCC_A | Macro std_gap_a |
|---|---:|---:|---:|---:|
| `W2` | 1.114050 | 0.790848 | 0.625635 | 0.199422 |
| `W3-ordinal` | 1.122353 | 0.798930 | 0.628048 | 0.180702 |
| `P0-unified` | 1.124813 | 0.766815 | 0.623698 | 0.235935 |

## Quick takeaways

- `W2` has the best macro `RMSE_VA` across the full 8-dataset search group.
- `W3-ordinal` has slightly worse macro `RMSE_VA` than `W2`, but the best macro `PCC_A` and the best macro `std_gap_a`.
- `P0-unified` has the best macro `RMSE_A`, but not the best macro `RMSE_VA`.
- `P0-unified` is strongest on `eng_restaurant` and `eng_laptop`.
- `W3-ordinal` is strongest on `jpn_hotel` and `zho_restaurant`.
- `W2` remains the strongest overall default if the primary selection metric is full-search-group macro `RMSE_VA`.
