"""W5: Distributional VA Prediction with Label Smoothing.

Instead of predicting point estimates, predict Gaussian distributions.
This naturally encourages wider prediction ranges and handles label uncertainty.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DistributionalVAHead(nn.Module):
    """Predict VA as Gaussian distributions N(μ, σ²)."""

    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.mean_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2)  # V_mean, A_mean
        )
        self.logvar_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2)  # V_logvar, A_logvar
        )

    def forward(self, features):
        """
        Args:
            features: (B, hidden_dim)

        Returns:
            mean: (B, 2) - predicted means
            logvar: (B, 2) - predicted log variances
        """
        mean = self.mean_head(features)
        logvar = self.logvar_head(features)
        return mean, logvar


def distributional_va_loss(
    pred_mean: torch.Tensor,
    pred_logvar: torch.Tensor,
    target: torch.Tensor,
    label_smoothing_std: float = 0.3,
) -> torch.Tensor:
    """Negative log-likelihood loss for Gaussian predictions.

    Args:
        pred_mean: (B, 2) predicted means
        pred_logvar: (B, 2) predicted log variances
        target: (B, 2) ground truth VA
        label_smoothing_std: std for label smoothing (treat labels as distributions)

    Returns:
        NLL loss scalar
    """
    # Predicted distribution: N(pred_mean, exp(pred_logvar))
    pred_var = torch.exp(pred_logvar)

    # Label smoothing: treat target as N(target, label_smoothing_std²)
    label_var = label_smoothing_std ** 2

    # NLL for Gaussian: 0.5 * (log(2π) + log(σ²) + (x-μ)²/σ²)
    # Combined variance: pred_var + label_var
    total_var = pred_var + label_var

    nll = 0.5 * (
        torch.log(2 * torch.pi * total_var) +
        (target - pred_mean) ** 2 / total_var
    )

    return nll.mean()
