"""VA binning utilities for coarse-to-fine analysis and soft distribution targets.

Serves three purposes:
1. Coarse bin labels (neg/neu/pos, low/mid/high) for audit & explanation prompts
2. Soft bin distributions for D7-v2 bin-aware distillation
3. Label geometry audit (discreteness detection)
"""
import numpy as np
from typing import Optional

# Default 3-bin boundaries (valence / arousal share same scale 1-9)
DEFAULT_3BIN_EDGES = [1.0, 4.0, 6.0, 9.0]  # [1,4), [4,6), [6,9]
VALENCE_3BIN_NAMES = ["neg", "neu", "pos"]
AROUSAL_3BIN_NAMES = ["low", "mid", "high"]


def va_to_coarse_bin(value: float, scheme: str = "3bin",
                     edges: Optional[list[float]] = None) -> int:
    """Map a continuous VA value to a coarse bin index.

    Args:
        value: VA value in [1, 9]
        scheme: "3bin" (default) or "5bin"
        edges: custom bin edges (len = num_bins + 1), overrides scheme

    Returns:
        bin index (0-based)
    """
    if edges is None:
        if scheme == "5bin":
            edges = [1.0, 2.6, 4.2, 5.8, 7.4, 9.0]
        else:
            edges = DEFAULT_3BIN_EDGES

    value = max(edges[0], min(edges[-1], value))
    for i in range(len(edges) - 1):
        if value < edges[i + 1] or i == len(edges) - 2:
            return i
    return len(edges) - 2  # fallback


def va_pair_to_coarse_labels(v: float, a: float,
                             scheme: str = "3bin",
                             v_edges: Optional[list[float]] = None,
                             a_edges: Optional[list[float]] = None) -> dict:
    """Map a VA pair to coarse string labels.

    Returns:
        {"valence_bin": "neg"/"neu"/"pos", "arousal_bin": "low"/"mid"/"high",
         "valence_bin_id": int, "arousal_bin_id": int}
    """
    v_names = VALENCE_3BIN_NAMES if scheme == "3bin" else [str(i) for i in range(5)]
    a_names = AROUSAL_3BIN_NAMES if scheme == "3bin" else [str(i) for i in range(5)]

    v_id = va_to_coarse_bin(v, scheme=scheme, edges=v_edges)
    a_id = va_to_coarse_bin(a, scheme=scheme, edges=a_edges)

    return {
        "valence_bin": v_names[v_id] if v_id < len(v_names) else str(v_id),
        "arousal_bin": a_names[a_id] if a_id < len(a_names) else str(a_id),
        "valence_bin_id": v_id,
        "arousal_bin_id": a_id,
    }


# ============================================================
# Soft bin distributions (D7-v2 foundation)
# ============================================================

def continuous_to_soft_bins(value: float, num_bins: int = 9,
                            min_val: float = 1.0, max_val: float = 9.0,
                            mode: str = "triangular",
                            sigma: float = 0.75) -> np.ndarray:
    """Map a continuous value to a soft probability distribution over bins.

    Bin centers are evenly spaced in [min_val, max_val].

    Args:
        value: continuous value
        num_bins: number of bins
        min_val/max_val: value range
        mode: "triangular" or "gaussian"
        sigma: spread parameter

    Returns:
        np.ndarray of shape (num_bins,), sums to 1.0
    """
    centers = np.linspace(min_val, max_val, num_bins)
    value = max(min_val, min(max_val, value))

    if mode == "gaussian":
        logits = -0.5 * ((centers - value) / sigma) ** 2
    else:  # triangular
        dists = np.abs(centers - value)
        logits = np.maximum(0.0, 1.0 - dists / sigma)
        if logits.sum() < 1e-12:
            # fallback: nearest bin
            logits[np.argmin(dists)] = 1.0

    # normalize
    total = logits.sum()
    if total < 1e-12:
        # fallback: uniform
        return np.ones(num_bins) / num_bins
    return logits / total


# ============================================================
# Label geometry audit
# ============================================================

def summarize_va_distribution(values: list[float],
                              label: str = "v") -> dict:
    """Compute discreteness/geometry statistics for a list of VA values.

    Returns dict with: count, unique_count, integer_ratio, half_int_ratio,
    mean, std, min, max, range_covered, top3_mass.
    """
    if not values:
        return {"count": 0, "label": label}

    arr = np.array(values)
    n = len(arr)
    unique = np.unique(arr)

    # integer ratio: values that are exact integers (within tolerance)
    int_count = sum(1 for v in arr if abs(v - round(v)) < 0.01)
    # half-integer ratio: values at .0 or .5
    half_count = sum(1 for v in arr if abs(v * 2 - round(v * 2)) < 0.02)

    # top-3 most frequent values mass
    from collections import Counter
    rounded = [round(v, 2) for v in arr]
    counts = Counter(rounded)
    top3 = counts.most_common(3)
    top3_mass = sum(c for _, c in top3) / n

    return {
        "label": label,
        "count": n,
        "unique_count": len(unique),
        "unique_ratio": round(len(unique) / n, 4),
        "integer_ratio": round(int_count / n, 4),
        "half_int_ratio": round(half_count / n, 4),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "min": round(float(arr.min()), 2),
        "max": round(float(arr.max()), 2),
        "range_covered": round(float(arr.max() - arr.min()), 2),
        "top3_values": [(v, c) for v, c in top3],
        "top3_mass": round(top3_mass, 4),
    }


def summarize_va_distribution_by_lang(records: list[dict]) -> dict:
    """Per-language VA geometry statistics.

    Args:
        records: list of aspect-level dicts with keys: lang, v, a

    Returns:
        {lang: {"valence": {...}, "arousal": {...}}}
    """
    by_lang: dict[str, dict[str, list]] = {}
    for r in records:
        lang = r.get("lang", "unknown")
        if lang not in by_lang:
            by_lang[lang] = {"v": [], "a": []}
        if r.get("v") is not None:
            by_lang[lang]["v"].append(float(r["v"]))
        if r.get("a") is not None:
            by_lang[lang]["a"].append(float(r["a"]))

    result = {}
    for lang in sorted(by_lang):
        result[lang] = {
            "valence": summarize_va_distribution(by_lang[lang]["v"], "valence"),
            "arousal": summarize_va_distribution(by_lang[lang]["a"], "arousal"),
        }
    return result
