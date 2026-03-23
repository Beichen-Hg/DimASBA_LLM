"""Test loss functions."""
import sys
import os
import torch
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models.losses import (
    masked_bce, masked_mse, kl_divergence, js_divergence,
    distill_kl, info_nce, sinkhorn_ot, va_loss,
)


class TestMaskedLosses:
    def test_masked_bce_shape(self):
        logits = torch.randn(4, 6)
        targets = torch.randint(0, 2, (4, 6)).float()
        mask = torch.ones(4, 6)
        loss = masked_bce(logits, targets, mask)
        assert loss.shape == ()
        assert loss.item() >= 0

    def test_masked_bce_zero_mask(self):
        logits = torch.randn(4, 6)
        targets = torch.randint(0, 2, (4, 6)).float()
        mask = torch.zeros(4, 6)
        loss = masked_bce(logits, targets, mask)
        assert loss.item() == 0.0 or abs(loss.item()) < 1e-6

    def test_masked_mse(self):
        pred = torch.randn(4, 6)
        targets = torch.randn(4, 6)
        mask = torch.ones(4, 6)
        loss = masked_mse(pred, targets, mask)
        assert loss.item() >= 0

    def test_va_loss_auxiliary_group_weighting(self):
        pred = torch.tensor([
            [1.0, 1.0],
            [1.0, 1.0],
            [2.0, 2.0],
            [2.0, 2.0],
        ])
        target = torch.zeros_like(pred)
        is_auxiliary = torch.tensor([0.0, 0.0, 1.0, 1.0])

        loss = va_loss(
            pred,
            target,
            is_auxiliary=is_auxiliary,
            auxiliary_loss_weight=0.5,
        )

        # primary mean = 1.0, auxiliary mean = 4.0 → 1.0 + 0.5 * 4.0 = 3.0
        assert abs(loss.item() - 3.0) < 1e-6


class TestDistribLosses:
    def test_kl_identical(self):
        p = torch.softmax(torch.randn(4, 6), dim=-1)
        loss = kl_divergence(p, p)
        assert abs(loss.item()) < 1e-4

    def test_kl_nonneg(self):
        p = torch.softmax(torch.randn(4, 6), dim=-1)
        q = torch.softmax(torch.randn(4, 6), dim=-1)
        loss = kl_divergence(p, q)
        assert loss.item() >= -1e-6

    def test_js_symmetric(self):
        p = torch.softmax(torch.randn(4, 6), dim=-1)
        q = torch.softmax(torch.randn(4, 6), dim=-1)
        js1 = js_divergence(p, q)
        js2 = js_divergence(q, p)
        assert abs(js1.item() - js2.item()) < 1e-5

    def test_js_bounded(self):
        p = torch.softmax(torch.randn(4, 6), dim=-1)
        q = torch.softmax(torch.randn(4, 6), dim=-1)
        js = js_divergence(p, q)
        assert js.item() >= -1e-6
        assert js.item() <= np.log(2) + 0.01

    def test_kl_all_zeros_input(self):
        """Edge case: all-zero input (should not crash due to eps)."""
        p = torch.zeros(4, 6)
        q = torch.softmax(torch.randn(4, 6), dim=-1)
        loss = kl_divergence(p, q)
        assert not torch.isnan(loss)

    def test_kl_all_ones_input(self):
        p = torch.ones(4, 6) / 6
        q = torch.ones(4, 6) / 6
        loss = kl_divergence(p, q)
        assert abs(loss.item()) < 1e-4


class TestInfoNCE:
    def test_info_nce_shape(self):
        anchors = torch.randn(8, 32)
        positives = torch.randn(8, 32)
        loss = info_nce(anchors, positives)
        assert loss.shape == ()
        assert loss.item() >= 0


class TestSinkhornOT:
    def test_sinkhorn_shape(self):
        cost = torch.rand(10, 4)
        T = sinkhorn_ot(cost, reg=0.1, n_iter=20)
        assert T.shape == (10, 4)
        assert T.sum().item() > 0

    def test_distill_kl(self):
        teacher = torch.softmax(torch.randn(4, 6), dim=-1)
        student_logits = torch.randn(4, 6)
        loss = distill_kl(teacher, student_logits)
        assert loss.shape == ()
        assert loss.item() >= 0
