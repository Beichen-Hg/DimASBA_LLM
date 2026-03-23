# W3 Paper Idea -> Experiment Map (2026-03-19)

This document turns the reviewed papers into concrete `W3` experiment candidates for the
current small-LLM multilingual VA regression pipeline.

Context:
- Current strongest main-table row is `+W1+W2`.
- Current `+W1+W2+W3` improves some `A` metrics but does not yet beat `+W1+W2` on macro
  `RMSE_VA`.
- Therefore every new `W3` idea must be judged not only by `A`-side gains, but also by whether
  it avoids hurting `V` or overall `RMSE_VA`.

Primary development targets:
- `jpn_hotel`: strongest `A` collapse signal
- `eng_environmental_protection`: hard domain / weak `A`
- `zho_laptop`: control dataset to detect over-correction

Promotion rule:
- A candidate should not be promoted from pilot to key3 unless it achieves:
  - `ΔPCC_A >= +0.02` or `Δstd_gap_a <= -0.02`
  - and `ΔRMSE_VA <= 0` on the pilot target

## Readiness legend

- `Config-only`: can be run now with existing train/eval code.
- `Small patch`: existing module exists, but a train/eval hook is missing.
- `Medium patch`: existing building blocks exist, but integration logic is missing.
- `Research patch`: conceptually clear, but requires a new module or queue/memory design.

## Master table

| ID | Paper idea | Repo readiness | Paper -> config change | Expected metrics | Minimal ablation |
|---|---|---|---|---|---|
| `P0` | `CQR`: quantile + post-hoc calibration | `Config-only` | `arousal_quantile.enabled=true` + `va_calibration=true` with `adaptive`/`tri_anchor` | `PCC_A` up a bit, `std_gap_a` down a bit, `RMSE_VA` flat to slightly better | `W2` vs `W2+quantile` vs `W2+calib` vs `W2+quantile+calib` |
| `P1` | `ICQR`: grouped calibration | `Small patch` | grouped `A` calibrator by `target` or `lang_domain` instead of one global calibrator | better tail-bin bias, better `std_ratio_a`, less under/over-correction across languages | `none` vs `global adaptive` vs `global tri_anchor` vs `grouped adaptive` |
| `P2` | `DIR-LDS`: label distribution smoothing | `Config-only` | enable `lds` with `focus_dim: a` | better extreme-bin weighting, modest `PCC_A` gain, moderate `std_gap_a` gain | `lds_off` vs `lds_a_sqrt_s2` vs `lds_a_inv_s2` vs `lds_va_sqrt_s2` |
| `P3` | `DIR-FDS`: feature distribution smoothing | `Medium patch` | add `fds` feature calibration before head / A-head | stronger `std_gap_a` and tail-bias gains than `LDS`, maybe better `RMSE_A` | `W2` vs `W2+LDS` vs `W2+FDS` vs `W2+LDS+FDS` |
| `P4` | `TractoSCR`: threshold-based contrastive regression | `Medium patch` | add `A`-only contrastive loss with pair rule `|ΔA| < theta` | better feature separation on `A`, likely `PCC_A` up, tail bias down | `W2` vs `W2+soft_contrastive(a)` vs `W2+threshold_contrastive(a)` |
| `P5` | `SupReMix`: hard positive / hard negative mixup for regression | `Research patch` | add `A`-only latent mixup contrastive hardening with distance-weighted negatives | stronger tail recovery than plain contrastive, but higher risk to hurt `V` | `P4` best vs `SupReMix-a` |
| `P6` | `CLSS`: queue-backed ordinal structure recovery | `Research patch` | replace global distribution matching with queue-backed `A` ranking / contrastive | biggest upside for `A` order recovery, but also highest implementation risk | `P4/P5` best vs `queue-ranking-a` |

## Detailed rows

### `P0` Quantile + calibration

Paper source:
- `CQR`
- `Improved CQR`

Closest repo support:
- `arousal_quantile` in [train_small_llm_va.py](/home/zolihkmu/proposal/project/src/train/train_small_llm_va.py)
- `make_calibrator` in [calibration.py](/home/zolihkmu/proposal/project/src/train/calibration.py)

Recommended first config:

```yaml
arousal_anti_collapse:
  enabled: true
  mode: ordinal
  loss_weight: 0.3
  boundaries: [4.8, 5.2, 5.8, 6.2]
  ordinal_temperature: 0.5

arousal_quantile:
  enabled: true
  weight: 0.3
  quantiles: [0.1, 0.25, 0.5, 0.75, 0.9]
  dropout: 0.1
  use_median_inference: false

va_calibration: true
va_calibration_method:
  method: adaptive
```

Why `use_median_inference: false` first:
- existing runs suggest the auxiliary quantile loss is promising,
- but replacing the point estimate with quantile median too early can hurt.

Expected metric pattern:
- `ΔPCC_A`: `+0.01 ~ +0.03`
- `Δstd_gap_a`: `-0.01 ~ -0.05`
- `ΔRMSE_VA`: `0.000 ~ -0.010` on `jpn_hotel`, possibly flat elsewhere

Minimal ablation:
1. `W2`
2. `W2 + quantile`
3. `W2 + adaptive calibration`
4. `W2 + quantile + adaptive calibration`

Pilot target:
- `jpn_hotel`

Promotion target:
- if it wins on `jpn_hotel`, rerun on `eng_environmental_protection` and `zho_laptop`

### `P1` Grouped calibration

Paper source:
- `ICQR`

Closest repo support:
- calibration factory already exists
- current pipeline calibrates globally, not by cluster / group

Minimal change:
- new post-hoc eval script or calibration wrapper that:
  - fits one calibrator per `target`
  - then per `lang_domain`
  - and applies it only to `A` first

Suggested eval-time config concept:

```yaml
grouped_calibration:
  enabled: true
  focus_dim: a
  group_key: target
  base_method: adaptive
```

Expected metric pattern:
- strongest gains in:
  - `bias@[4,5)`
  - `bias@[7,8)` / `bias@[8,9]`
  - `std_ratio_pred/test`
- likely modest change in raw `PCC_A`, but better per-target stability

Minimal ablation:
1. no calibration
2. global adaptive
3. global tri_anchor
4. grouped adaptive by `target`
5. grouped adaptive by `lang_domain`

Pilot targets:
- key3 all three targets using current `W2` checkpoint

### `P2` Label distribution smoothing (LDS)

Paper source:
- `DIR`

Closest repo support:
- `lds` is already wired into [train_small_llm_va.py](/home/zolihkmu/proposal/project/src/train/train_small_llm_va.py)
- helper code exists in [lds_fds.py](/home/zolihkmu/proposal/project/src/models/lds_fds.py)
- quick-sweep config templates already exist under `w3_quick_sweep/lds_configs`

Recommended first config:

```yaml
lds:
  enabled: true
  focus_dim: a
  num_bins: 50
  kernel_sigma: 2.0
  reweight: sqrt_inv
  clip_max: 5.0
```

Expected metric pattern:
- `ΔPCC_A`: `+0.01 ~ +0.02`
- `Δstd_gap_a`: `-0.01 ~ -0.04`
- best chance is reducing low-/high-`A` bin bias rather than dramatic global RMSE drop

Minimal ablation:
1. `lds_off`
2. `lds_a_sqrt_s2`
3. `lds_a_inv_s2`
4. `lds_va_sqrt_s2`

Pilot targets:
- `jpn_hotel`
- `eng_environmental_protection`

Note:
- this is not net-new code; it is the cheapest paper-aligned idea to re-evaluate carefully.

### `P3` Feature distribution smoothing (FDS)

Paper source:
- `DIR`

Closest repo support:
- `FDS` class exists in [lds_fds.py](/home/zolihkmu/proposal/project/src/models/lds_fds.py)
- but `train_small_llm_va.py` does not currently instantiate or apply it

Required patch:
- instantiate `FDS`
- update running stats during training
- smooth stats per epoch
- apply calibrated features before the regression head, or at least before the `A` path

Proposed config block:

```yaml
fds:
  enabled: true
  focus_dim: a
  num_bins: 50
  kernel_sigma: 2.0
  start_update: 0
  start_smooth: 1
  target_range: [1.0, 9.0]
```

Expected metric pattern:
- `ΔPCC_A`: `+0.02 ~ +0.04`
- `Δstd_gap_a`: `-0.03 ~ -0.08`
- `ΔRMSE_A`: mild improvement
- more promising than `LDS` if collapse is truly feature-space driven

Minimal ablation:
1. `W2`
2. `W2 + LDS`
3. `W2 + FDS`
4. `W2 + LDS + FDS`

Pilot targets:
- `jpn_hotel`
- `eng_environmental_protection`

### `P4` Threshold-based A-only contrastive hardening

Paper source:
- `TractoSCR`

Closest repo support:
- reusable losses already exist in [contrastive_losses.py](/home/zolihkmu/proposal/project/src/models/contrastive_losses.py)
- but `train_small_llm_va.py` does not currently consume a `contrastive_loss` block

Two implementation paths:

Path A, smallest patch:
- wire in existing `soft_contrastive_loss_arousal`
- use current features from `model.encode`
- restrict supervision to `A`

Path B, more paper-faithful:
- add a threshold-based pair assignment:
  - positive if `|ΔA| < theta`
  - negative otherwise

Config concept:

```yaml
contrastive_loss:
  enabled: true
  type: soft_contrastive
  focus_dim: a
  weight: 0.1
  temperature: 0.07
  sigma: 0.5
```

Paper-faithful extension:

```yaml
contrastive_loss:
  enabled: true
  type: threshold_contrastive
  focus_dim: a
  weight: 0.1
  temperature: 0.07
  theta: 0.35
```

Expected metric pattern:
- `ΔPCC_A`: `+0.02 ~ +0.05`
- `Δstd_gap_a`: `-0.02 ~ -0.06`
- should help more on ordinal separation than plain quantile/calibration

Minimal ablation:
1. `W2`
2. `W2 + soft_contrastive(a)`
3. `W2 + ranking_enhanced(a)`
4. `W2 + threshold_contrastive(a)` if implemented

Pilot targets:
- `jpn_hotel`
- `eng_environmental_protection`

### `P5` SupReMix-style hard pair generation

Paper source:
- `SupReMix`

Closest repo support:
- no direct implementation
- nearest reusable parts are:
  - existing feature extraction path
  - contrastive loss module

Required patch:
- generate hard pairs in embedding space
- create:
  - anchor-inclusive mixed negatives
  - anchor-exclusive mixed positives
- weight negatives by `|ΔA|`

Config concept:

```yaml
contrastive_loss:
  enabled: true
  type: supremix_a
  weight: 0.1
  temperature: 0.07
  beta_alpha: 2.0
  beta_beta: 2.0
  gamma_window: 2
  distance_weighted_negatives: true
```

Expected metric pattern:
- higher upside than plain threshold contrastive
- best chance to reduce extreme-bin shrinkage
- but also higher chance to disturb already-good datasets

Minimal ablation:
1. best `P4` candidate
2. `SupReMix-a` with same backbone and same budget

Pilot target:
- `jpn_hotel` only

### `P6` Queue-backed A ranking / contrastive

Paper source:
- `CLSS` spectral seriation

Closest repo support:
- no queue or ranking-recovery module exists
- but current reviewed paper suggests the useful part is `ordinal structure recovery`, not raw histogram matching

Required patch:
- maintain a feature queue across recent batches
- recover approximate arousal ordering from queue similarities
- supervise current batch with:
  - queue-backed contrastive term
  - optional smaller ranking term

Config concept:

```yaml
queue_ranking:
  enabled: true
  focus_dim: a
  queue_size: 256
  warmup_steps: 100
  contrastive_weight: 0.05
  ranking_weight: 0.01
  similarity: cosine
```

Expected metric pattern:
- largest upside for `A` order recovery and extreme-bin bias
- highest engineering risk
- should only be attempted after `P4` or `P5` clarifies that pairwise supervision is helpful

Minimal ablation:
1. best pairwise candidate from `P4/P5`
2. queue-backed ranking version

Pilot target:
- `jpn_hotel` only

## Recommended execution order

### Phase 1: cheapest valid paper-aligned runs

1. `P0` quantile + calibration
2. `P2` LDS
3. `P1` grouped calibration

Reason:
- low patch cost
- closest to existing repo support
- enough to tell whether `W3` responds better to `distribution / calibration` fixes than to stronger representation shaping

### Phase 2: representation-side W3

4. `P4` threshold / soft contrastive on `A`
5. `P3` FDS

Reason:
- these are the first real tests of whether `A` needs better geometry instead of more scalar calibration

### Phase 3: high-risk research variants

6. `P5` SupReMix-style hard pair mixup
7. `P6` queue-backed ranking

Reason:
- these can be very good paper ideas, but only after we know simple contrastive/ranking actually helps

## Best compound recipes

### `W3-v2-lite`

Use:
- `P0` + `P1`

Practical form:
- `ordinal anti-collapse`
- `arousal_quantile`
- `grouped A calibration`

Claim:
- fix `A` through better conditional uncertainty + calibration, not through heavier training tricks

### `W3-v2-pro`

Use:
- `P2` or `P3`
- plus `P4`

Practical form:
- `A-focused LDS/FDS`
- `A-only contrastive hardening`

Claim:
- fix `A` by reshaping local order and local density structure in feature space

## Important non-goals

Do not treat these as the main next step:

- reviving global `distribution matching` under `batch_size=1`
- making `memory-bank` the headline method before proving pairwise/order supervision works
- spending new mainline budget on `family-aware` again
