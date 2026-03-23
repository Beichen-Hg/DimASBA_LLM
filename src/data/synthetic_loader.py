"""Load synthetic JSONL data and convert to DimASRDataset-compatible format."""
import json
from pathlib import Path
from src.utils.logging import get_logger

logger = get_logger(__name__)


def load_synthetic_samples(path: str, max_uncertainty: float = 2.0, lang: str = None) -> list[dict]:
    """Load synthetic JSONL and convert to aspect-level sample dicts.

    Each synthetic sample becomes one entry compatible with DimASRDataset,
    with extra fields for uncertainty weighting.

    Args:
        path: Path to synthetic JSONL file.
        max_uncertainty: Filter out samples with uncertainty above this threshold.
        lang: Language code for synthetic samples. If None, infer from filename.

    Returns:
        List of sample dicts with keys:
            id, aspect_index, text, aspect, v, a, sample_aspects,
            is_synthetic, synth_uncertainty_v, synth_uncertainty_a,
            synth_region, synth_n_samples, lang
    """
    path = Path(path)
    if not path.exists():
        logger.warning(f"Synthetic data not found: {path}")
        return []

    # Infer language from filename if not provided
    if lang is None:
        filename = path.stem.lower()
        if 'zho' in filename or 'chinese' in filename:
            lang = 'zho'
        elif 'eng' in filename or 'english' in filename:
            lang = 'eng'
        elif 'jpn' in filename or 'japanese' in filename:
            lang = 'jpn'
        else:
            lang = 'unknown'
        logger.info(f"Inferred language '{lang}' from filename: {path.name}")

    samples = []
    n_filtered = 0
    for i, line in enumerate(path.read_text().strip().split("\n")):
        if not line.strip():
            continue
        rec = json.loads(line)

        unc_v = rec.get("uncertainty_v", 1.0)
        unc_a = rec.get("uncertainty_a", 1.0)
        if unc_v > max_uncertainty or unc_a > max_uncertainty:
            n_filtered += 1
            continue

        samples.append({
            "id": f"synth_{i:05d}",
            "aspect_index": 0,
            "text": rec["text"],
            "aspect": rec["aspect"],
            "v": rec["v"],
            "a": rec["a"],
            "sample_aspects": [rec["aspect"]],
            "lang": lang,  # Add language field
            # Synthetic-specific fields
            "is_synthetic": True,
            "synth_uncertainty_v": unc_v,
            "synth_uncertainty_a": unc_a,
            "synth_region": rec.get("region", "unknown"),
            "synth_n_samples": rec.get("n_samples", 1),
        })

    logger.info(f"Loaded {len(samples)} synthetic samples from {path} "
                f"(filtered {n_filtered} high-uncertainty)")
    # Log region distribution
    from collections import Counter
    region_counts = Counter(s["synth_region"] for s in samples)
    for r, c in sorted(region_counts.items()):
        logger.info(f"  {r}: {c}")

    return samples
