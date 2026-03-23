"""Tests for W3: Arousal quantile regression head and pinball loss."""
import sys
import os
import torch
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models.heads import ArousalQuantileHead
from src.models.losses import quantile_pinball_loss


class TestArousalQuantileHead:
    def test_output_shape_default(self):
        head = ArousalQuantileHead(hidden_dim=256)
        h = torch.randn(8, 256)
        out = head(h)
        assert out.shape == (8, 5)  # default 5 quantiles

    def test_output_shape_custom(self):
        head = ArousalQuantileHead(hidden_dim=128, quantiles=[0.25, 0.5, 0.75])
        h = torch.randn(4, 128)
        out = head(h)
        assert out.shape == (4, 3)

    def test_tau_buffer(self):
        qs = [0.1, 0.5, 0.9]
        head = ArousalQuantileHead(hidden_dim=64, quantiles=qs)
        assert torch.allclose(head.tau, torch.tensor(qs))

    def test_predict_median(self):
        head = ArousalQuantileHead(hidden_dim=64, quantiles=[0.1, 0.25, 0.5, 0.75, 0.9])
        head.eval()  # disable dropout for deterministic comparison
        h = torch.randn(4, 64)
        median = head.predict_median(h)
        assert median.shape == (4,)
        # median should equal the 3rd quantile (index 2, tau=0.5)
        full = head(h)
        assert torch.allclose(median, full[:, 2])

    def test_gradient_flows(self):
        head = ArousalQuantileHead(hidden_dim=32)
        h = torch.randn(4, 32, requires_grad=True)
        out = head(h)
        out.sum().backward()
        assert h.grad is not None


class TestQuantilePinballLoss:
    def test_basic_shape_and_positive(self):
        preds = torch.randn(8, 5)
        target = torch.randn(8) * 2 + 5
        tau = torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9])
        loss = quantile_pinball_loss(preds, target, tau)
        assert loss.shape == ()
        assert loss.item() >= 0

    def test_perfect_prediction_at_median(self):
        """When pred == target for all quantiles, loss should be small."""
        target = torch.tensor([3.0, 5.0, 7.0])
        # All quantile predictions equal to target
        preds = target.unsqueeze(1).expand(-1, 3)  # (3, 3)
        tau = torch.tensor([0.25, 0.5, 0.75])
        loss = quantile_pinball_loss(preds, target, tau)
        assert loss.item() < 1e-6

    def test_asymmetry(self):
        """Pinball loss should be asymmetric: overestimate penalized differently."""
        tau = torch.tensor([0.9])  # high quantile
        target = torch.tensor([5.0])
        # Underestimate: pred < target → error positive → tau * error
        pred_under = torch.tensor([[3.0]])
        loss_under = quantile_pinball_loss(pred_under, target, tau)
        # Overestimate: pred > target → error negative → (1-tau) * |error|
        pred_over = torch.tensor([[7.0]])
        loss_over = quantile_pinball_loss(pred_over, target, tau)
        # For tau=0.9, underestimate should be penalized more
        assert loss_under.item() > loss_over.item()

    def test_with_sample_weights(self):
        preds = torch.randn(4, 3)
        target = torch.randn(4) + 5
        tau = torch.tensor([0.25, 0.5, 0.75])
        w = torch.ones(4)
        loss_unweighted = quantile_pinball_loss(preds, target, tau)
        loss_weighted = quantile_pinball_loss(preds, target, tau, sample_weights=w)
        assert torch.allclose(loss_unweighted, loss_weighted, atol=1e-5)

    def test_with_auxiliary_mask(self):
        preds = torch.randn(6, 3)
        target = torch.randn(6) + 5
        tau = torch.tensor([0.25, 0.5, 0.75])
        is_aux = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.float32)
        loss = quantile_pinball_loss(preds, target, tau,
                                     is_auxiliary=is_aux, auxiliary_loss_weight=0.5)
        assert loss.shape == ()
        assert loss.item() >= 0

    def test_gradient_flows(self):
        preds = torch.randn(4, 5, requires_grad=True)
        target = torch.randn(4) + 5
        tau = torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9])
        loss = quantile_pinball_loss(preds, target, tau)
        loss.backward()
        assert preds.grad is not None
