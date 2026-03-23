"""Helpers for offline LLM representation sidecars and fusion."""
from __future__ import annotations

from pathlib import Path

import torch

from src.data.llm_sidecar import audit_llm_sidecar_coverage, load_llm_sidecar
from src.models.fusion import build_fusion_module


def resolve_llm_sidecar_dir(llm_cfg: dict, split: str) -> str | None:
    direct = llm_cfg.get(f"{split}_dir")
    if direct:
        return direct
    base = llm_cfg.get("sidecar_dir")
    if base:
        return str(Path(base) / split)
    return None


def setup_llm_repr(llm_cfg: dict, train_data: list[dict], dev_data: list[dict],
                   test_data: list[dict], hidden_dim: int, device, logger):
    if not llm_cfg.get("enabled", False):
        return {
            "enabled": False,
            "train_sidecar": None,
            "dev_sidecar": None,
            "test_sidecar": None,
            "fusion_module": None,
            "head_input_dim": hidden_dim,
            "coverage": {},
        }

    mmap = llm_cfg.get("mmap", True)
    train_dir = resolve_llm_sidecar_dir(llm_cfg, "train")
    if not train_dir:
        raise ValueError("llm_repr.enabled=true but llm_repr.train_dir/sidecar_dir is missing")
    train_sidecar = load_llm_sidecar(train_dir, mmap=mmap)

    dev_dir = resolve_llm_sidecar_dir(llm_cfg, "dev")
    dev_sidecar = load_llm_sidecar(dev_dir, mmap=mmap) if dev_dir and Path(dev_dir).exists() else None
    test_dir = resolve_llm_sidecar_dir(llm_cfg, "test")
    test_sidecar = load_llm_sidecar(test_dir, mmap=mmap) if test_dir and Path(test_dir).exists() else None

    fusion_module = build_fusion_module(hidden_dim, llm_cfg, llm_dim=train_sidecar.dim).to(device)
    coverage = {
        "train": audit_llm_sidecar_coverage(train_sidecar, train_data),
        "dev": audit_llm_sidecar_coverage(dev_sidecar, dev_data),
        "test": audit_llm_sidecar_coverage(test_sidecar, test_data),
    }
    logger.info(
        "LLM repr enabled: llm_dim=%s proj_dim=%s train_hit=%s dev_hit=%s test_hit=%s",
        train_sidecar.dim,
        getattr(fusion_module, "proj_dim", None),
        coverage["train"]["hit_rate"],
        coverage["dev"]["hit_rate"],
        coverage["test"]["hit_rate"],
    )

    return {
        "enabled": True,
        "train_sidecar": train_sidecar,
        "dev_sidecar": dev_sidecar,
        "test_sidecar": test_sidecar,
        "fusion_module": fusion_module,
        "head_input_dim": fusion_module.output_dim,
        "coverage": coverage,
    }


def apply_feature_fusion(hidden: torch.Tensor, batch: dict, fusion_module, device):
    if fusion_module is None:
        return hidden

    if "llm_emb" in batch:
        llm_emb = batch["llm_emb"].to(device)
        llm_mask = batch.get("llm_mask")
        if llm_mask is not None:
            llm_mask = llm_mask.to(device)
    else:
        llm_emb = torch.zeros(hidden.size(0), fusion_module.llm_dim, device=device, dtype=hidden.dtype)
        llm_mask = torch.zeros(hidden.size(0), device=device, dtype=hidden.dtype)
    return fusion_module(hidden, llm_emb, llm_mask)
