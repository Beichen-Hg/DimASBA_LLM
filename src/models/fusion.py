"""Feature fusion modules for combining encoder and offline LLM representations."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConcatProjectionFusion(nn.Module):
    """Project offline LLM embeddings and concatenate them with encoder features."""

    def __init__(self, text_dim: int, llm_dim: int, proj_dim: int = 256,
                 dropout: float = 0.1, normalize_input: bool = True):
        super().__init__()
        self.text_dim = int(text_dim)
        self.llm_dim = int(llm_dim)
        self.proj_dim = int(proj_dim)
        self.output_dim = self.text_dim + self.proj_dim
        self.normalize_input = normalize_input
        self.fusion_type = "concat"
        self.llm_norm = nn.LayerNorm(self.llm_dim)
        self.proj = nn.Sequential(
            nn.Linear(self.llm_dim, self.proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, text_h: torch.Tensor, llm_emb: torch.Tensor,
                llm_mask: torch.Tensor | None = None) -> torch.Tensor:
        llm_emb = llm_emb.to(text_h.dtype)
        if self.normalize_input:
            llm_emb = F.normalize(llm_emb, dim=-1)
        llm_proj = self.proj(self.llm_norm(llm_emb))
        if llm_mask is not None:
            llm_proj = llm_proj * llm_mask.unsqueeze(-1).to(llm_proj.dtype)
        return torch.cat([text_h, llm_proj], dim=-1)


class GatedResidualFusion(nn.Module):
    """Inject offline LLM features as a gated residual update over encoder states.

    This keeps the output dimension equal to ``text_dim`` so existing VA heads can be
    reused from encoder-only checkpoints.
    """

    def __init__(self, text_dim: int, llm_dim: int, proj_dim: int = 128,
                 dropout: float = 0.1, normalize_input: bool = True):
        super().__init__()
        self.text_dim = int(text_dim)
        self.llm_dim = int(llm_dim)
        self.proj_dim = int(proj_dim)
        self.output_dim = self.text_dim
        self.normalize_input = normalize_input
        self.fusion_type = "gated_residual"
        self.llm_norm = nn.LayerNorm(self.llm_dim)
        self.llm_proj = nn.Sequential(
            nn.Linear(self.llm_dim, self.proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.proj_dim, self.text_dim),
        )
        self.gate = nn.Linear(self.text_dim * 2, self.text_dim)
        self.resid_dropout = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(self.text_dim)

    def forward(self, text_h: torch.Tensor, llm_emb: torch.Tensor,
                llm_mask: torch.Tensor | None = None) -> torch.Tensor:
        llm_emb = llm_emb.to(text_h.dtype)
        if self.normalize_input:
            llm_emb = F.normalize(llm_emb, dim=-1)
        llm_hidden = self.llm_proj(self.llm_norm(llm_emb))
        if llm_mask is not None:
            llm_hidden = llm_hidden * llm_mask.unsqueeze(-1).to(llm_hidden.dtype)
        gate = torch.sigmoid(self.gate(torch.cat([text_h, llm_hidden], dim=-1)))
        if llm_mask is not None:
            gate = gate * llm_mask.unsqueeze(-1).to(gate.dtype)
        fused = text_h + self.resid_dropout(gate * llm_hidden)
        return self.out_norm(fused)


def build_fusion_module(text_dim: int, cfg: dict, llm_dim: int):
    fusion_type = cfg.get("fusion", "concat")
    common_kwargs = {
        "text_dim": text_dim,
        "llm_dim": llm_dim,
        "proj_dim": cfg.get("proj_dim", 256),
        "dropout": cfg.get("dropout", 0.1),
        "normalize_input": cfg.get("normalize_input", True),
    }
    if fusion_type == "concat":
        return ConcatProjectionFusion(**common_kwargs)
    if fusion_type == "gated_residual":
        return GatedResidualFusion(**common_kwargs)
    raise ValueError(f"Unsupported llm_repr fusion type: {fusion_type}")
