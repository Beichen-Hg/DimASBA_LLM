"""Test RMSE metrics for VA regression."""
import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.eval.metrics_va import rmse_v, rmse_a, rmse_va


class TestRMSE:
    def test_perfect(self):
        v = np.array([5.0, 3.0])
        a = np.array([7.0, 2.0])
        assert rmse_v(v, v) == 0.0
        assert rmse_a(a, a) == 0.0
        assert rmse_va(v, a, v, a) == 0.0

    def test_known_values(self):
        vp = np.array([2.0, 4.0])
        vt = np.array([1.0, 3.0])
        # MSE_v = ((1)^2 + (1)^2)/2 = 1, RMSE_v = 1.0
        assert abs(rmse_v(vp, vt) - 1.0) < 1e-9

    def test_rmse_va_combined(self):
        vp = np.array([2.0])
        ap = np.array([5.0])
        vt = np.array([1.0])
        at = np.array([3.0])
        # (1^2 + 2^2) = 5, mean=5, sqrt=2.2360...
        assert abs(rmse_va(vp, ap, vt, at) - np.sqrt(5.0)) < 1e-6

    def test_single_element(self):
        assert abs(rmse_v(np.array([9.0]), np.array([1.0])) - 8.0) < 1e-9
