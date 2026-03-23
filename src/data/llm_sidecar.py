"""Utilities for loading and auditing offline LLM embedding sidecars."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.data.sample_keys import candidate_sample_keys_from_sample, to_legacy_sample_key


class LLMEmbeddingSidecar:
    """Memory-efficient view over offline LLM embeddings.

    Expected directory layout:
      - embeddings.npy
      - keys.jsonl
      - meta.json
    """

    def __init__(self, emb_path: str | Path, key_path: str | Path,
                 meta_path: str | Path | None = None, mmap: bool = True):
        self.emb_path = Path(emb_path)
        self.key_path = Path(key_path)
        self.meta_path = Path(meta_path) if meta_path else None
        self.embeddings = np.load(self.emb_path, mmap_mode="r" if mmap else None)
        self.n_samples = int(self.embeddings.shape[0])
        self.dim = int(self.embeddings.shape[1]) if self.embeddings.ndim == 2 else 0
        self.meta = {}
        if self.meta_path and self.meta_path.exists():
            self.meta = json.loads(self.meta_path.read_text())
        self.key_to_index = self._load_key_index(self.key_path)

    @staticmethod
    def _load_key_index(key_path: Path) -> dict[str, int]:
        key_to_index = {}
        with open(key_path) as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                sample_key = rec.get("sample_key")
                if sample_key:
                    key_to_index[sample_key] = i
                    legacy_key = to_legacy_sample_key(sample_key)
                    key_to_index.setdefault(legacy_key, i)
        return key_to_index

    def get(self, sample_key: str):
        idx = self.key_to_index.get(sample_key)
        if idx is None:
            return None
        return self.embeddings[idx]

    def lookup_sample(self, sample: dict):
        for sample_key in candidate_sample_keys_from_sample(sample):
            emb = self.get(sample_key)
            if emb is not None:
                return emb, sample_key
        return None, None


def load_llm_sidecar(sidecar_dir: str | Path, mmap: bool = True) -> LLMEmbeddingSidecar:
    sidecar_dir = Path(sidecar_dir)
    emb_path = sidecar_dir / "embeddings.npy"
    key_path = sidecar_dir / "keys.jsonl"
    meta_path = sidecar_dir / "meta.json"
    if not emb_path.exists():
        raise FileNotFoundError(f"LLM sidecar embeddings not found: {emb_path}")
    if not key_path.exists():
        raise FileNotFoundError(f"LLM sidecar keys not found: {key_path}")
    return LLMEmbeddingSidecar(emb_path, key_path, meta_path, mmap=mmap)


def audit_llm_sidecar_coverage(sidecar: LLMEmbeddingSidecar | None, samples: list[dict]) -> dict:
    if sidecar is None:
        return {"n_dataset": len(samples), "n_hit": 0, "hit_rate": 0.0}

    n_hit = 0
    for sample in samples:
        emb, _ = sidecar.lookup_sample(sample)
        if emb is not None:
            n_hit += 1

    return {
        "n_dataset": len(samples),
        "n_hit": n_hit,
        "hit_rate": round(n_hit / max(len(samples), 1), 4),
    }
