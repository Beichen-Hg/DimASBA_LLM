# W2 / W3-ordinal / P0-unified / P2-unified Key3 Test Comparison

Source files:
- `outputs/evals/qwen3_w123_main_table/w1_w2/summary.json`
- `outputs/evals/qwen3_w123_main_table/w1_w2_w3_ordinal/summary.json`
- `outputs/evals/qwen3_w123_main_table/w3_p0_quantile_unified_jpn_hotel/summary.json`
- `outputs/evals/qwen3_w123_main_table/w3_p0_quantile_unified_eng_restaurant/summary.json`
- `outputs/evals/qwen3_w123_main_table/w3_p0_quantile_unified_zho_laptop/summary.json`
- `outputs/evals/qwen3_w123_main_table/w3_p2_lds_unified_jpn_hotel/summary.json`
- `outputs/evals/qwen3_w123_main_table/w3_p2_lds_unified_eng_restaurant/summary.json`
- `outputs/evals/qwen3_w123_main_table/w3_p2_lds_unified_zho_laptop/summary.json`

## Test RMSE_VA

| Method | jpn_hotel | eng_restaurant | zho_laptop | Macro |
|---|---:|---:|---:|---:|
| `+W1+W2` | 0.568877 | 1.259980 | 0.639364 | 0.822740 |
| `+W1+W2+W3-ordinal` | 0.567327 | 1.265937 | 0.644600 | 0.825955 |
| `P0-unified (quantile)` | 0.595710 | 1.195282 | 0.662218 | 0.817737 |
| `P2-unified (LDS-A)` | 0.568877 | 1.259980 | 0.639364 | 0.822740 |

## Test RMSE_A

| Method | jpn_hotel | eng_restaurant | zho_laptop | Macro |
|---|---:|---:|---:|---:|
| `+W1+W2` | 0.359004 | 0.839749 | 0.452101 | 0.550285 |
| `+W1+W2+W3-ordinal` | 0.358364 | 0.844906 | 0.459221 | 0.554164 |
| `P0-unified (quantile)` | 0.355391 | 0.732676 | 0.465907 | 0.517991 |
| `P2-unified (LDS-A)` | 0.359004 | 0.839749 | 0.452101 | 0.550285 |

## Test PCC_A

| Method | jpn_hotel | eng_restaurant | zho_laptop | Macro |
|---|---:|---:|---:|---:|
| `+W1+W2` | 0.780705 | 0.615457 | 0.739735 | 0.711966 |
| `+W1+W2+W3-ordinal` | 0.785888 | 0.615767 | 0.738444 | 0.713366 |
| `P0-unified (quantile)` | 0.790314 | 0.638234 | 0.726558 | 0.718369 |
| `P2-unified (LDS-A)` | 0.780705 | 0.615457 | 0.739735 | 0.711966 |

## Test std_gap_a

| Method | jpn_hotel | eng_restaurant | zho_laptop | Macro |
|---|---:|---:|---:|---:|
| `+W1+W2` | 0.064056 | 0.185397 | 0.126096 | 0.125183 |
| `+W1+W2+W3-ordinal` | 0.051023 | 0.198415 | 0.086604 | 0.112014 |
| `P0-unified (quantile)` | 0.045469 | 0.083813 | 0.103893 | 0.077725 |
| `P2-unified (LDS-A)` | 0.064056 | 0.185397 | 0.126096 | 0.125183 |

## Quick takeaways

- `P0-unified (quantile)` gives the best macro `RMSE_VA` across the three key3 test sets.
- `P0-unified (quantile)` is especially strong on `eng_restaurant`, clearly beating both `W2` and `W3-ordinal`.
- `P0-unified (quantile)` also gives the best macro `RMSE_A`, macro `PCC_A`, and macro `std_gap_a`.
- `W3-ordinal` remains best on `jpn_hotel` test `RMSE_VA`, but `P0-unified` wins on `PCC_A` and `std_gap_a`.
- `P2-unified (LDS-A)` matches `W2` exactly on these three key3 test evaluations, so it currently does not add value as a promoted mainline replacement.
