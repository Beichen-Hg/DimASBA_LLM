"""Tests for the minimal MoE VA head."""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models.heads import VAMixtureOfExpertsHead, build_va_head


def test_build_va_head_moe_forward_shape():
    cfg = {
        "head_type": "moe",
        "moe_head": {
            "num_experts": 4,
            "top_k": 2,
            "expert_hidden": 16,
            "dropout": 0.0,
        },
    }
    head = build_va_head(cfg, hidden_dim=8)
    x = torch.randn(3, 8)
    out = head(x)
    assert out.shape == (3, 2)
    assert head._last_dispatch_mask is not None
    assert torch.all(head._last_dispatch_mask.sum(dim=-1) == 2)


def test_moe_head_regularization_loss_scalar():
    head = VAMixtureOfExpertsHead(
        hidden_dim=8,
        num_experts=4,
        top_k=2,
        expert_hidden=12,
        dropout=0.0,
        router_aux_weight=0.01,
        router_z_weight=0.001,
    )
    x = torch.randn(5, 8)
    _ = head(x)
    reg = head.regularization_loss()
    assert reg is not None
    assert reg.shape == ()
    assert torch.isfinite(reg)


def test_moe_head_predict_clamps_range():
    head = VAMixtureOfExpertsHead(
        hidden_dim=8,
        num_experts=3,
        top_k=1,
        expert_hidden=10,
        dropout=0.0,
    )
    x = torch.randn(4, 8)
    pred = head.predict(x)
    assert pred.shape == (4, 2)
    assert torch.all(pred >= 1.0)
    assert torch.all(pred <= 9.0)
