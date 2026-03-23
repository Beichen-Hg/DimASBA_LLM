"""Calibration metrics: ECE and Brier score."""
import numpy as np


def ece_score(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error for multi-label (per-class average)."""
    if probs.ndim == 1:
        probs = probs.reshape(-1, 1)
        labels = labels.reshape(-1, 1)
    n_classes = probs.shape[1]
    eces = []
    for c in range(n_classes):
        p_c, y_c = probs[:, c], labels[:, c]
        bin_edges = np.linspace(0, 1, n_bins + 1)
        ece_c = 0.0
        for i in range(n_bins):
            mask = (p_c >= bin_edges[i]) & (p_c < bin_edges[i + 1])
            if mask.sum() == 0:
                continue
            ece_c += mask.sum() / len(p_c) * abs(p_c[mask].mean() - y_c[mask].mean())
        eces.append(ece_c)
    return float(np.mean(eces))


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    return float(((probs - labels) ** 2).mean())
