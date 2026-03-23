# W3 Paper Notes (2026-03-19)

This note records the downloadable papers reviewed for possible `W3` upgrades in the
current small-LLM VA regression pipeline.

## Downloaded papers

- `project/docs/papers/2023_SupReMix_Mixup_Your_Own_Pairs.pdf`
- `project/docs/papers/2021_Deep_Imbalanced_Regression.pdf`
- `project/docs/papers/2019_Conformalized_Quantile_Regression.pdf`
- `project/docs/papers/2022_Improved_Conformalized_Quantile_Regression.pdf`
- `project/docs/papers/2023_Spectral_Seriation_Contrastive_Regression.pdf`
- `project/docs/papers/2023_Spectral_Seriation_Contrastive_Regression_supp.pdf`
- `project/docs/papers/2024_TractoSCR.pdf`

## Main takeaways

### 1. SupReMix

Core idea:
- Build harder contrastive pairs for regression by using label-aware mixup in latent space.
- `anchor-inclusive mixup` gives hard negatives.
- `anchor-exclusive mixup` gives hard positives.
- Negative pairs are weighted by label distance.

Implementation details worth borrowing:
- Regression supervision should not only use ordinal direction, but also "hardness".
- The paper explicitly uses label distance weighting in the contrastive loss.
- It avoids relying on input augmentation when modality-specific augmentation is weak.

Possible mapping to our pipeline:
- Instead of `memory-bank distribution matching`, we can try `A-only hard pair generation`.
- Use `|a_i - a_j|` to weight pairwise loss on arousal.
- This is more aligned with small-batch training than pure in-batch distribution matching.

### 2. Deep Imbalanced Regression (DIR)

Core idea:
- In continuous-label regression, empirical label density is misleading.
- Use `Label Distribution Smoothing (LDS)` to estimate effective density.
- Use `Feature Distribution Smoothing (FDS)` to smooth feature statistics across nearby labels.

Implementation details worth borrowing:
- LDS is kernel smoothing over label bins.
- FDS smooths per-bin feature mean and covariance, then applies whitening/re-coloring.
- FDS is designed as a feature calibration layer and can be plugged into many baselines.

Possible mapping to our pipeline:
- Replace naive A-tail balancing with `A-bin smoothing`.
- Maintain running mean / variance for arousal bins and smooth them across neighboring bins.
- This is a better small-batch-friendly direction than raw Wasserstein matching.

### 3. Conformalized Quantile Regression (CQR)

Core idea:
- Train lower and upper quantile regressors.
- Use a calibration split to compute a conformal correction term `q_hat`.
- Final interval is quantile interval plus/minus this correction.

Implementation details worth borrowing:
- Quantile levels can be tuned by cross-validation without breaking coverage.
- Lower and upper quantiles can share most network parameters via one model with two outputs.
- Symmetric and asymmetric conformalization are both possible.

Possible mapping to our pipeline:
- Add an `A-only quantile head`.
- Fit post-hoc conformal or calibration correction on dev.
- Even if we do not need full prediction intervals, the same recipe supports a better
  calibrated arousal estimate.

### 4. Improved CQR (ICQR)

Core idea:
- Standard CQR uses one global correction term.
- ICQR clusters inputs and computes one conformal correction per cluster.
- Clustering is feature-importance-weighted rather than plain Euclidean grouping.

Implementation details worth borrowing:
- Compute feature importance first.
- Weight features by importance.
- Cluster calibration samples.
- Compute one correction term per cluster.

Possible mapping to our pipeline:
- We do not need full K-means clustering at first.
- A simpler version is `lang/domain-aware A-calibration`, or `A-bin x lang/domain` grouped calibration.
- This is a strong fit for our multilingual setting because one global A calibration is likely too crude.

### 5. Spectral-Seriation Contrastive Regression

Core idea:
- Recover ordinal rankings from feature similarity matrices.
- Use recovered rankings to supervise contrastive learning and ranking losses.

Implementation details worth borrowing:
- The supplementary shows the method is fairly stable to unlabeled batch size.
- The most useful component appears to be the unlabeled contrastive term; ranking loss helps less.
- Hyperparameters in the supplement suggest moderate weights on supervised and unlabeled
  contrastive losses, with smaller ranking weight.

Possible mapping to our pipeline:
- If we later add a queue or memory, the most promising use is not histogram matching.
- Instead, use the queue to recover or approximate `A-order structure`.
- Start with `A-only queue-backed contrastive/ranking` before attempting full distribution alignment.

### 6. TractoSCR

Core idea:
- Define positive and negative pairs in regression using a threshold on absolute label difference.
- Use supervised contrastive learning with continuous labels.
- Pair construction is simple and robust.

Implementation details worth borrowing:
- Positive pair rule: `|y_i - y_j| < theta`.
- Negative pair rule: otherwise.
- Uses random feature corruption as augmentation for tabular data.
- Freezes encoder after contrastive stage, then fine-tunes a regression head.

Possible mapping to our pipeline:
- A simple `A-only pair threshold` loss is an easy first contrastive auxiliary for W3.
- We can reuse current staged training logic:
  - Stage2 backbone
  - freeze most of the backbone
  - add A-only contrastive hardening

## What looks most promising for W3

Priority order:

1. `A-only quantile head + post-hoc A calibration`
2. `A-bin LDS/FDS-style smoothing`
3. `A-only contrastive/ranking auxiliary using label distance`
4. `queue-backed ordinal structure recovery`

## What does not look like the best first move

- Directly reviving batch-level `distribution matching on A` under `batch_size=1`
- Treating `memory-bank` itself as the main method claim

The papers suggest that the stronger claim is:
- recover better local order / local density structure on A
- then calibrate or smooth it

instead of:
- match one global A distribution statistic
