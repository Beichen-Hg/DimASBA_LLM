"""Debiasing calibrator for arousal predictions.

Addresses systematic extreme value regression bias where low A is pulled up
and high A is pushed down.
"""
import numpy as np
from scipy.interpolate import UnivariateSpline
from typing import Optional, Tuple


class DebiasingCalibrator:
    """Learn and apply bias correction function for arousal predictions."""

    def __init__(
        self,
        method: str = "spline",
        n_bins: int = 20,
        smoothing: float = 0.1,
        clip_range: Tuple[float, float] = (1.0, 9.0)
    ):
        """
        Args:
            method: "spline" or "binned"
            n_bins: Number of bins for binned method
            smoothing: Smoothing factor for spline (0=interpolation, >0=smoothing)
            clip_range: Final output clipping range
        """
        self.method = method
        self.n_bins = n_bins
        self.smoothing = smoothing
        self.clip_range = clip_range

        # Learned bias function
        self.bias_fn = None
        self.bin_edges = None
        self.bin_biases = None

    def fit(self, pred_a: np.ndarray, true_a: np.ndarray) -> None:
        """Learn bias correction from dev set predictions.

        Args:
            pred_a: Predicted arousal values (N,)
            true_a: True arousal values (N,)
        """
        bias = pred_a - true_a  # Positive = over-prediction

        if self.method == "spline":
            # Sort by prediction for spline fitting
            sort_idx = np.argsort(pred_a)
            pred_sorted = pred_a[sort_idx]
            bias_sorted = bias[sort_idx]

            # Fit smoothing spline with error handling
            try:
                self.bias_fn = UnivariateSpline(
                    pred_sorted,
                    bias_sorted,
                    s=self.smoothing * len(pred_a),  # Smoothing parameter
                    k=min(3, len(pred_a) - 1),  # Cubic or lower if not enough points
                    ext=3  # Return boundary value for extrapolation
                )
            except Exception as e:
                print(f"Warning: Spline fitting failed ({e}), using linear fallback")
                # Fallback to linear fit
                from numpy.polynomial import Polynomial
                p = Polynomial.fit(pred_sorted, bias_sorted, deg=1)
                self.bias_fn = lambda x: p(x)

        elif self.method == "binned":
            # Bin-based bias estimation
            self.bin_edges = np.linspace(
                self.clip_range[0],
                self.clip_range[1],
                self.n_bins + 1
            )
            self.bin_biases = np.zeros(self.n_bins)

            for i in range(self.n_bins):
                mask = (pred_a >= self.bin_edges[i]) & (pred_a < self.bin_edges[i+1])
                if mask.sum() > 0:
                    self.bin_biases[i] = bias[mask].mean()

        else:
            raise ValueError(f"Unknown method: {self.method}")

    def transform(self, pred_a: np.ndarray) -> np.ndarray:
        """Apply bias correction to predictions.

        Args:
            pred_a: Predicted arousal values (N,)

        Returns:
            Corrected arousal values (N,)
        """
        if self.bias_fn is None and self.bin_biases is None:
            raise RuntimeError("Must call fit() before transform()")

        if self.method == "spline":
            # Apply spline correction
            bias_correction = self.bias_fn(pred_a)
            corrected = pred_a - bias_correction

        elif self.method == "binned":
            # Apply binned correction
            corrected = pred_a.copy()
            for i in range(self.n_bins):
                mask = (pred_a >= self.bin_edges[i]) & (pred_a < self.bin_edges[i+1])
                corrected[mask] -= self.bin_biases[i]

        # Clip to valid range
        corrected = np.clip(corrected, self.clip_range[0], self.clip_range[1])

        return corrected

    def fit_transform(self, pred_a: np.ndarray, true_a: np.ndarray) -> np.ndarray:
        """Fit and transform in one step."""
        self.fit(pred_a, true_a)
        return self.transform(pred_a)
