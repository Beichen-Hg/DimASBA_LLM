"""Test reproducibility: same seed + config -> same metrics (DimABSA)."""
import sys
import os
import json
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.dimabsa2026 import expand_to_aspect_level


def _model_cached(name="bert-base-uncased"):
    """Check if a HF model is already cached locally."""
    try:
        from transformers.utils import TRANSFORMERS_CACHE
        from pathlib import Path
        cache = Path(TRANSFORMERS_CACHE)
        if not cache.exists():
            return False
        # HF cache uses models--org--name format
        safe_name = name.replace("/", "--")
        return any(safe_name in d.name for d in cache.iterdir() if d.is_dir())
    except Exception:
        return False


_skip_no_model = pytest.mark.skipif(
    not _model_cached("bert-base-uncased"),
    reason="bert-base-uncased not cached locally, skip to avoid download timeout",
)


def _write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


TINY_DATA = [
    {"ID": "1", "Text": "The food was great", "Aspect_VA": [
        {"Aspect": "food", "VA": "7.50#6.00"}, {"Aspect": "service", "VA": "5.00#4.00"}]},
    {"ID": "2", "Text": "Terrible place", "Aspect_VA": [
        {"Aspect": "place", "VA": "2.00#7.00"}]},
    {"ID": "3", "Text": "Nice view and good drinks", "Aspect_VA": [
        {"Aspect": "view", "VA": "8.00#5.00"}, {"Aspect": "drinks", "VA": "6.50#4.50"}]},
    {"ID": "4", "Text": "Slow but tasty", "Aspect_VA": [
        {"Aspect": "speed", "VA": "3.00#6.00"}]},
]


@_skip_no_model
class TestReproducibility:
    def _run(self, tmp_path, seed=42):
        from src.train.train_dimasr import train_dimasr
        _write_jsonl(tmp_path / "train.jsonl", TINY_DATA)
        _write_jsonl(tmp_path / "dev.jsonl", TINY_DATA[:2])
        cfg = {
            "seed": seed, "device": "auto",
            "batch_size": 2, "lr": 1e-3, "n_epochs": 2,
            "tag": f"repro_test_{seed}",
            "data_dir": str(tmp_path),
            "task": "dimasr",
            "encoder": {"model_name": "bert-base-uncased", "pooling": "mean"},
        }
        return train_dimasr(cfg)

    def test_same_seed_same_result(self, tmp_path):
        m1 = self._run(tmp_path, seed=42)
        m2 = self._run(tmp_path, seed=42)
        assert abs(m1.get("rmse_va", 0) - m2.get("rmse_va", 0)) < 1e-5

    def test_different_seed_may_differ(self, tmp_path):
        m1 = self._run(tmp_path, seed=42)
        m2 = self._run(tmp_path, seed=123)
        assert "rmse_va" in m1 or "run_dir" in m1
        assert "rmse_va" in m2 or "run_dir" in m2
