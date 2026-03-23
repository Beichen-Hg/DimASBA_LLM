"""Collapse Pattern Modeling - Learn and invert the collapse function.

Core idea: Instead of fighting collapse, understand and reverse it.
Model the systematic compression pattern from dev data, then invert it.
"""
import numpy as np
from scipy.optimize import curve_fit
from typing import Tuple, Callable


class CollapsePatternModeler:
    """Learn the collapse pattern and invert it."""

    def __init__(self, method: str = "polynomial"):
        """
        Args:
            method: "polynomial", "sigmoid", or "piecewise"
        """
        self.method = method
        self.collapse_params = None
        self.true_mean = None
        self.true_std = None
        self.pred_mean = None
        self.pred_std = None

    def fit(self, pred_a: np.ndarray, true_a: np.ndarray) -> None:
        """Learn the collapse pattern from dev data.

        Args:
            pred_a: Predicted arousal (N,)
            true_a: True arousal (N,)
        """
        # Store statistics
        self.true_mean = true_a.mean()
        self.true_std = true_a.std()
        self.pred_mean = pred_a.mean()
        self.pred_std = pred_a.std()

        if self.method == "polynomial":
            self._fit_polynomial(pred_a, true_a)
        elif self.method == "sigmoid":
            self._fit_sigmoid(pred_a, true_a)
        elif self.method == "piecewise":
            self._fit_piecewise(pred_a, true_a)

    def _fit_polynomial(self, pred_a: np.ndarray, true_a: np.ndarray) -> None:
        """Fit polynomial: true = a*pred^2 + b*pred + c"""
        # Fit quadratic
        self.collapse_params = np.polyfit(pred_a, true_a, deg=2)

    def _fit_sigmoid(self, pred_a: np.ndarray, true_a: np.ndarray) -> None:
        """Fit sigmoid compression: true = L/(1+exp(-k*(pred-x0))) + offset"""
        def sigmoid(x, L, k, x0, offset):
            return L / (1 + np.exp(-k * (x - x0))) + offset

        # Initial guess
        p0 = [
            true_a.max() - true_a.min(),  # L
            1.0,  # k
            pred_a.mean(),  # x0
            true_a.min()  # offset
        ]

        try:
            self.collapse_params, _ = curve_fit(
                sigmoid, pred_a, true_a, p0=p0, maxfev=5000
            )
        except:
            # Fallback to polynomial
            print("Sigmoid fit failed, using polynomial")
            self._fit_polynomial(pred_a, true_a)
            self.method = "polynomial"

    def _fit_piecewise(self, pred_a: np.ndarray, true_a: np.ndarray) -> None:
        """Fit piecewise linear: different slopes for low/mid/high regions."""
        # Define regions
        low_thresh = np.percentile(pred_a, 33)
        high_thresh = np.percentile(pred_a, 67)

        # Fit each region
        low_mask = pred_a < low_thresh
        mid_mask = (pred_a >= low_thresh) & (pred_a < high_thresh)
        high_mask = pred_a >= high_thresh

        params = {}
        for name, mask in [("low", low_mask), ("mid", mid_mask), ("high", high_mask)]:
            if mask.sum() > 1:
                slope, intercept = np.polyfit(pred_a[mask], true_a[mask], deg=1)
                params[name] = (slope, intercept)

        self.collapse_params = {
            "thresholds": (low_thresh, high_thresh),
            "params": params
        }

    def transform(self, pred_a: np.ndarray) -> np.ndarray:
        """Invert the collapse pattern.

        Args:
            pred_a: Predicted arousal (N,)

        Returns:
            Recovered arousal (N,)
        """
        if self.collapse_params is None:
            raise RuntimeError("Must call fit() first")

        if self.method == "polynomial":
            # Apply learned polynomial mapping
            recovered = np.polyval(self.collapse_params, pred_a)

        elif self.method == "sigmoid":
            L, k, x0, offset = self.collapse_params
            recovered = L / (1 + np.exp(-k * (pred_a - x0))) + offset

        elif self.method == "piecewise":
            recovered = pred_a.copy()
            thresholds = self.collapse_params["thresholds"]
            params = self.collapse_params["params"]

            low_mask = pred_a < thresholds[0]
            mid_mask = (pred_a >= thresholds[0]) & (pred_a < thresholds[1])
            high_mask = pred_a >= thresholds[1]

            for name, mask in [("low", low_mask), ("mid", mid_mask), ("high", high_mask)]:
                if name in params and mask.sum() > 0:
                    slope, intercept = params[name]
                    recovered[mask] = slope * pred_a[mask] + intercept

        # Clip to valid range
        recovered = np.clip(recovered, 1.0, 9.0)

        return recovered

    def fit_transform(self, pred_a: np.ndarray, true_a: np.ndarray) -> np.ndarray:
        """Fit and transform in one step."""
        self.fit(pred_a, true_a)
        return self.transform(pred_a)
