"""
D41: Contrastive Learning Losses for VA Regression

Optimized based on recent research:
- Soft Contrastive Loss with Gaussian Kernel (Similarity Contrastive Estimation)
- Ranking-Enhanced Supervision (Ranking Enhanced SCL for Regression)
- VICReg Variance Regularization (VICReg, 2021)
- Multi-Scale Similarity (Speech Emotion Recognition)

References:
- "Similarity contrastive estimation for image and video soft contrastive self-supervised learning" (2023)
- "Ranking Enhanced Supervised Contrastive Learning for Regression" (2024)
- "VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning" (2021)
- "A Contrastive Learning Strategy for Speech Emotion Recognition" (2024)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# D41a: Soft Contrastive Loss with Gaussian Kernel
# ============================================================

def soft_contrastive_loss_arousal(
    features: torch.Tensor,
    arousal_targets: torch.Tensor,
    temperature: float = 0.07,
    sigma: float = 0.5,
    use_hard_negatives: bool = True,
    hard_neg_threshold: float = 1.0,
) -> torch.Tensor:
    """
    Soft supervised contrastive loss for continuous arousal regression.

    Uses Gaussian kernel to compute continuous similarity weights instead of
    hard positive/negative assignment. This is more suitable for regression
    where targets are continuous.

    Key innovation: Unlike standard SupCon which treats same-class samples as
    equally positive, we weight similarity by arousal distance using Gaussian kernel.

    Args:
        features: [B, D] L2-normalized feature vectors
        arousal_targets: [B] continuous arousal values
        temperature: Temperature for contrastive loss (default: 0.07)
        sigma: Gaussian kernel bandwidth for arousal similarity (default: 0.5)
               - sigma=0.5: samples with |Δa| < 0.5 are considered similar
               - sigma=0.3: stricter similarity requirement
        use_hard_negatives: If True, emphasize hard negatives (arousal_diff > threshold)
        hard_neg_threshold: Arousal difference threshold for hard negatives

    Returns:
        Scalar loss

    Example:
        If arousal_targets = [5.0, 5.2, 6.5, 6.7]:
        - (5.0, 5.2) have high similarity weight (~0.92)
        - (5.0, 6.5) have low similarity weight (~0.04)
        - Loss pulls (5.0, 5.2) together, pushes (5.0, 6.5) apart
    """
    batch_size = features.shape[0]
    device = features.device

    if batch_size < 2:
        return torch.tensor(0.0, device=device)

    # 1. Compute feature similarity matrix (cosine similarity)
    # features are assumed to be L2-normalized
    sim_matrix = torch.matmul(features, features.T) / temperature  # [B, B]

    # 2. Compute arousal similarity weights using Gaussian kernel
    # arousal_diff[i, j] = |arousal[i] - arousal[j]|
    arousal_diff = torch.abs(
        arousal_targets.unsqueeze(0) - arousal_targets.unsqueeze(1)
    )  # [B, B]

    # Gaussian kernel: exp(-diff^2 / (2*sigma^2))
    # High weight for similar arousal, low weight for different arousal
    arousal_sim_weight = torch.exp(-arousal_diff**2 / (2 * sigma**2))  # [B, B]

    # 3. Create masks
    # Remove self-similarity (diagonal)
    mask = 1 - torch.eye(batch_size, device=device)

    # Positive mask: arousal_sim_weight > 0.5 (adjustable threshold)
    # This means |Δa| < sigma * sqrt(2*ln(2)) ≈ 0.59*sigma
    pos_mask = (arousal_sim_weight > 0.5).float() * mask

    # Negative mask: all non-self samples
    neg_mask = mask

    # Optional: Hard negative mining
    # Emphasize samples with large arousal difference
    if use_hard_negatives:
        hard_neg_mask = (arousal_diff > hard_neg_threshold).float() * mask
        neg_mask = neg_mask * (0.5 + 0.5 * hard_neg_mask)  # Upweight hard negatives

    # 4. Compute contrastive loss
    # Standard InfoNCE-style loss with soft weighting
    exp_sim = torch.exp(sim_matrix) * mask  # [B, B]

    # Weighted positive similarity
    # Weight by arousal similarity to give more importance to very similar samples
    pos_sim = (exp_sim * pos_mask * arousal_sim_weight).sum(1)  # [B]

    # All negative similarity (denominator)
    neg_sim = (exp_sim * neg_mask).sum(1)  # [B]

    # Loss: -log(sum(pos) / sum(all))
    # Add small epsilon to avoid log(0)
    loss = -torch.log((pos_sim + 1e-8) / (neg_sim + 1e-8))

    # Only compute loss for samples that have at least one positive
    valid_mask = (pos_mask.sum(1) > 0).float()
    if valid_mask.sum() == 0:
        return torch.tensor(0.0, device=device)

    return (loss * valid_mask).sum() / valid_mask.sum()


# ============================================================
# D41b: Ranking-Enhanced Contrastive Loss
# ============================================================

def ranking_enhanced_contrastive_loss(
    features: torch.Tensor,
    arousal_targets: torch.Tensor,
    temperature: float = 0.07,
    margin: float = 0.2,
    ranking_weight: float = 0.5,
) -> torch.Tensor:
    """
    Ranking-enhanced supervised contrastive loss for arousal regression.

    Combines soft contrastive loss with explicit ranking constraints:
    - If arousal[i] > arousal[j], then feature[i] should be more similar
      to high-arousal anchors than feature[j]

    This is inspired by "Ranking Enhanced Supervised Contrastive Learning for
    Regression" (2024) which shows ranking constraints improve regression.

    Args:
        features: [B, D] L2-normalized feature vectors
        arousal_targets: [B] continuous arousal values
        temperature: Temperature for contrastive loss
        margin: Ranking margin (default: 0.2)
        ranking_weight: Weight for ranking loss vs contrastive loss

    Returns:
        Scalar loss = contrastive_loss + ranking_weight * ranking_loss
    """
    batch_size = features.shape[0]
    device = features.device

    if batch_size < 3:
        return torch.tensor(0.0, device=device)

    # 1. Soft contrastive loss (base)
    contrastive_loss = soft_contrastive_loss_arousal(
        features, arousal_targets, temperature=temperature
    )

    # 2. Ranking loss
    # For each triplet (i, j, k) where arousal[i] > arousal[j]:
    # - k is a high-arousal anchor (arousal[k] > arousal[i])
    # - Enforce: sim(i, k) > sim(j, k) + margin

    # Create arousal ordering matrix: order[i, j] = 1 if arousal[i] > arousal[j]
    arousal_order = (
        arousal_targets.unsqueeze(0) > arousal_targets.unsqueeze(1)
    ).float()  # [B, B]

    # Compute pairwise feature similarities
    sim_matrix = torch.matmul(features, features.T)  # [B, B]

    # For each pair (i, j) where arousal[i] > arousal[j]:
    # Find anchors k where arousal[k] > arousal[i]
    # Enforce sim[i, k] > sim[j, k] + margin

    ranking_loss = torch.tensor(0.0, device=device)
    n_triplets = 0

    for i in range(batch_size):
        for j in range(batch_size):
            if arousal_order[i, j] > 0.5:  # arousal[i] > arousal[j]
                # Find high-arousal anchors
                high_anchors = (arousal_targets > arousal_targets[i]).nonzero(as_tuple=True)[0]

                if len(high_anchors) > 0:
                    # sim[i, k] should be > sim[j, k] + margin for all k in high_anchors
                    sim_i_k = sim_matrix[i, high_anchors]  # [n_anchors]
                    sim_j_k = sim_matrix[j, high_anchors]  # [n_anchors]

                    # Hinge loss: max(0, margin + sim_j_k - sim_i_k)
                    triplet_loss = F.relu(margin + sim_j_k - sim_i_k)
                    ranking_loss = ranking_loss + triplet_loss.sum()
                    n_triplets += len(high_anchors)

    if n_triplets > 0:
        ranking_loss = ranking_loss / n_triplets

    return contrastive_loss + ranking_weight * ranking_loss


# ============================================================
# D41c: VICReg-style Variance Regularization
# ============================================================

def vicreg_arousal_loss(
    features: torch.Tensor,
    arousal_targets: torch.Tensor,
    lambda_var: float = 1.0,
    lambda_cov: float = 0.04,
    lambda_inv: float = 1.0,
    sigma: float = 0.5,
) -> torch.Tensor:
    """
    VICReg-style loss adapted for arousal regression.

    Three components:
    1. Variance: Prevent feature collapse by enforcing std >= 1 per dimension
    2. Covariance: Decorrelate feature dimensions
    3. Invariance: Similar arousal → similar features (arousal-aware)

    This directly addresses the variance collapse problem by explicitly
    penalizing low feature variance.

    Based on "VICReg: Variance-Invariance-Covariance Regularization for
    Self-Supervised Learning" (Bardes et al., ICLR 2022).

    Args:
        features: [B, D] feature vectors (NOT normalized)
        arousal_targets: [B] continuous arousal values
        lambda_var: Weight for variance loss (default: 1.0)
        lambda_cov: Weight for covariance loss (default: 0.04)
        lambda_inv: Weight for invariance loss (default: 1.0)
        sigma: Gaussian kernel bandwidth for arousal similarity

    Returns:
        Scalar loss = lambda_var * var_loss + lambda_cov * cov_loss + lambda_inv * inv_loss
    """
    batch_size, dim = features.shape
    device = features.device

    if batch_size < 4:
        return torch.tensor(0.0, device=device)

    # 1. Variance loss: Penalize std < 1 for each dimension
    # This prevents feature collapse
    std = torch.sqrt(features.var(dim=0) + 1e-4)  # [D]
    var_loss = torch.mean(F.relu(1.0 - std))  # Hinge loss: penalize std < 1

    # 2. Covariance loss: Decorrelate feature dimensions
    # This prevents dimensional collapse (all dimensions becoming identical)
    features_centered = features - features.mean(dim=0)  # [B, D]
    cov = (features_centered.T @ features_centered) / (batch_size - 1)  # [D, D]

    # Off-diagonal covariance should be small
    cov_loss = (cov**2).sum() / dim - (torch.diagonal(cov)**2).sum() / dim

    # 3. Invariance loss: Similar arousal → similar features
    # Compute arousal similarity using Gaussian kernel
    arousal_diff = torch.abs(
        arousal_targets.unsqueeze(0) - arousal_targets.unsqueeze(1)
    )  # [B, B]
    arousal_sim = torch.exp(-arousal_diff**2 / (2 * sigma**2))  # [B, B]

    # Compute feature distance (L2)
    feature_dist = torch.cdist(features, features, p=2)  # [B, B]

    # Weighted invariance: arousal-similar samples should have small feature distance
    # Remove diagonal (self-distance)
    mask = 1 - torch.eye(batch_size, device=device)
    inv_loss = (arousal_sim * feature_dist * mask).sum() / mask.sum()

    # Total loss
    total_loss = (
        lambda_var * var_loss +
        lambda_cov * cov_loss +
        lambda_inv * inv_loss
    )

    return total_loss


# ============================================================
# D41d: Multi-Scale Contrastive Loss
# ============================================================

def multiscale_contrastive_loss(
    features: torch.Tensor,
    arousal_targets: torch.Tensor,
    temperature: float = 0.07,
    sigmas: list[float] = [0.3, 0.5, 0.8],
    weights: list[float] = [0.3, 0.5, 0.2],
) -> torch.Tensor:
    """
    Multi-scale soft contrastive loss with multiple Gaussian kernels.

    Uses multiple sigma values to capture similarity at different scales:
    - Small sigma (0.3): Strict similarity, only very close arousal values
    - Medium sigma (0.5): Moderate similarity
    - Large sigma (0.8): Loose similarity, broader neighborhood

    This is inspired by multi-scale approaches in speech emotion recognition
    where different temporal scales capture different aspects of emotion.

    Args:
        features: [B, D] L2-normalized feature vectors
        arousal_targets: [B] continuous arousal values
        temperature: Temperature for contrastive loss
        sigmas: List of Gaussian kernel bandwidths (default: [0.3, 0.5, 0.8])
        weights: Weights for each scale (default: [0.3, 0.5, 0.2])

    Returns:
        Weighted sum of losses across scales
    """
    assert len(sigmas) == len(weights), "sigmas and weights must have same length"

    total_loss = torch.tensor(0.0, device=features.device)

    for sigma, weight in zip(sigmas, weights):
        scale_loss = soft_contrastive_loss_arousal(
            features, arousal_targets,
            temperature=temperature,
            sigma=sigma,
            use_hard_negatives=False,
        )
        total_loss = total_loss + weight * scale_loss

    return total_loss


# ============================================================
# D41e: Hybrid Loss (Contrastive + VICReg)
# ============================================================

def hybrid_contrastive_vicreg_loss(
    features: torch.Tensor,
    arousal_targets: torch.Tensor,
    temperature: float = 0.07,
    sigma: float = 0.5,
    lambda_var: float = 1.0,
    lambda_cov: float = 0.04,
    lambda_inv: float = 1.0,
    contrastive_weight: float = 0.5,
    vicreg_weight: float = 0.5,
) -> torch.Tensor:
    """
    Hybrid loss combining soft contrastive learning and VICReg regularization.

    This is the most powerful variant, combining:
    - Contrastive learning: Learns discriminative features
    - VICReg: Prevents variance collapse and decorrelates dimensions

    Args:
        features: [B, D] feature vectors (will be normalized for contrastive part)
        arousal_targets: [B] continuous arousal values
        temperature: Temperature for contrastive loss
        sigma: Gaussian kernel bandwidth
        lambda_var, lambda_cov, lambda_inv: VICReg weights
        contrastive_weight: Weight for contrastive loss
        vicreg_weight: Weight for VICReg loss

    Returns:
        Weighted sum of contrastive and VICReg losses
    """
    # Normalize features for contrastive loss
    features_norm = F.normalize(features, p=2, dim=1)

    # Contrastive loss (on normalized features)
    contrastive_loss = soft_contrastive_loss_arousal(
        features_norm, arousal_targets,
        temperature=temperature,
        sigma=sigma,
    )

    # VICReg loss (on unnormalized features)
    vicreg_loss = vicreg_arousal_loss(
        features, arousal_targets,
        lambda_var=lambda_var,
        lambda_cov=lambda_cov,
        lambda_inv=lambda_inv,
        sigma=sigma,
    )

    return contrastive_weight * contrastive_loss + vicreg_weight * vicreg_loss
