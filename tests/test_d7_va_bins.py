"""Tests for D7 va_bins module."""
import numpy as np
import pytest
import sys
sys.path.insert(0, ".")

from src.methods.D7_expl_teacher.va_bins import (
    va_to_coarse_bin,
    va_pair_to_coarse_labels,
    continuous_to_soft_bins,
    summarize_va_distribution,
)


class TestVaToCoarseBin3bin:
    """test_va_to_coarse_bin_3bin_basic"""

    def test_neg_bin(self):
        assert va_to_coarse_bin(1.0) == 0
        assert va_to_coarse_bin(2.5) == 0
        assert va_to_coarse_bin(3.99) == 0

    def test_neu_bin(self):
        assert va_to_coarse_bin(4.0) == 1
        assert va_to_coarse_bin(5.0) == 1
        assert va_to_coarse_bin(5.99) == 1

    def test_pos_bin(self):
        assert va_to_coarse_bin(6.0) == 2
        assert va_to_coarse_bin(7.5) == 2
        assert va_to_coarse_bin(9.0) == 2

    def test_boundary_clamp(self):
        assert va_to_coarse_bin(0.5) == 0  # below min
        assert va_to_coarse_bin(10.0) == 2  # above max


class TestVaPairToCoarseLabels:
    def test_basic(self):
        result = va_pair_to_coarse_labels(2.0, 7.0)
        assert result["valence_bin"] == "neg"
        assert result["arousal_bin"] == "high"
        assert result["valence_bin_id"] == 0
        assert result["arousal_bin_id"] == 2

    def test_neutral_mid(self):
        result = va_pair_to_coarse_labels(5.0, 5.0)
        assert result["valence_bin"] == "neu"
        assert result["arousal_bin"] == "mid"


class TestContinuousToSoftBins:
    """test_continuous_to_soft_bins_normalized + boundary"""

    def test_normalized(self):
        dist = continuous_to_soft_bins(5.0, num_bins=9)
        assert dist.shape == (9,)
        assert abs(dist.sum() - 1.0) < 1e-6

    def test_boundary_low(self):
        dist = continuous_to_soft_bins(1.0, num_bins=9)
        assert abs(dist.sum() - 1.0) < 1e-6
        assert dist[0] > dist[-1]  # mass concentrated at low end

    def test_boundary_high(self):
        dist = continuous_to_soft_bins(9.0, num_bins=9)
        assert abs(dist.sum() - 1.0) < 1e-6
        assert dist[-1] > dist[0]  # mass concentrated at high end

    def test_gaussian_mode(self):
        dist = continuous_to_soft_bins(5.0, num_bins=9, mode="gaussian")
        assert dist.shape == (9,)
        assert abs(dist.sum() - 1.0) < 1e-6

    def test_peak_at_center(self):
        dist = continuous_to_soft_bins(5.0, num_bins=9)
        center_idx = 4  # bin center at 5.0
        assert dist[center_idx] == dist.max()


class TestSummarizeVaDistribution:
    """test_summarize_va_distribution_basic"""

    def test_basic(self):
        values = [1.0, 3.0, 5.0, 7.0, 9.0]
        result = summarize_va_distribution(values, label="valence")
        assert result["count"] == 5
        assert result["label"] == "valence"
        assert result["unique_count"] == 5
        assert result["min"] == 1.0
        assert result["max"] == 9.0
        assert result["integer_ratio"] == 1.0  # all integers

    def test_empty(self):
        result = summarize_va_distribution([], label="v")
        assert result["count"] == 0

    def test_discrete_detection(self):
        # all integer values → integer_ratio = 1.0
        values = [1.0, 2.0, 3.0, 4.0, 5.0] * 10
        result = summarize_va_distribution(values)
        assert result["integer_ratio"] == 1.0
        assert result["top3_mass"] > 0.5
