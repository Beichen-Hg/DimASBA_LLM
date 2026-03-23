"""D7 teacher sample-wise weighting module.

Computes per-sample teacher loss weights from multiple signals:
- confidence (from teacher artifact)
- explanation quality (from teacher artifact)
- teacher-gold disagreement (computed at load time)
- lang weights (from config)

Default (all disabled): returns uniform weights of 1.0.
"""
import numpy as np
from typing import Optional


def compute_teacher_weights(
    sample_keys: list[str],
    teacher_map: dict[str, dict],
    gold_va: dict[str, tuple[float, float]],
    cfg: Optional[dict] = None,
) -> dict[str, float]:
    """Compute per-sample teacher weights and diagnostics.

    Args:
        sample_keys: list of sample keys
        teacher_map: {key: {teacher_v, teacher_a, teacher_confidence, ...}}
        gold_va: {key: (v, a)} ground truth
        cfg: teacher.weighting config block

    Returns:
        weights: {sample_key: float}
        diagnostics: dict with mean/std/component stats
    """
    if cfg is None:
        cfg = {}

    enabled = cfg.get("enabled", False)
    use_conf = cfg.get("use_confidence", False)
    use_explq = cfg.get("use_expl_quality", False)
    use_disagree = cfg.get("use_disagreement", False)
    disagree_mode = cfg.get("disagreement_mode", "linear_decay")
    disagree_clip = cfg.get("disagreement_clip", 4.0)
    min_w = cfg.get("min_weight", 0.2)
    max_w = cfg.get("max_weight", 1.0)

    weights = {}
    # diagnostics accumulators
    d_conf = []
    d_explq = []
    d_disagree = []
    d_final = []

    for key in sample_keys:
        rec = teacher_map.get(key)
        if rec is None:
            weights[key] = 0.0
            continue

        if not enabled:
            weights[key] = 1.0
            d_final.append(1.0)
            continue

        w = 1.0

        # confidence component
        if use_conf:
            c = float(rec.get("teacher_confidence", 1.0))
            c = max(0.0, min(1.0, c))
            w *= c
            d_conf.append(c)

        # explanation quality component
        if use_explq:
            eq = float(rec.get("teacher_expl_quality", 1.0))
            eq = max(0.0, min(1.0, eq))
            w *= eq
            d_explq.append(eq)

        # disagreement component
        if use_disagree and key in gold_va:
            gv, ga = gold_va[key]
            tv = rec.get("teacher_v", gv)
            ta = rec.get("teacher_a", ga)
            dist = ((tv - gv) ** 2 + (ta - ga) ** 2) ** 0.5
            d_disagree.append(dist)

            if disagree_mode == "linear_decay":
                # w_disagree = 1 - dist/clip, clamped
                w_d = max(0.0, 1.0 - dist / max(disagree_clip, 1e-6))
                w *= w_d
            elif disagree_mode == "huber_like":
                # smooth decay: 1/(1 + dist)
                w *= 1.0 / (1.0 + dist)

        # clamp
        w = max(min_w, min(max_w, w))
        weights[key] = w
        d_final.append(w)

    diagnostics = {
        "num_weighted": len(d_final),
        "mean_teacher_weight": round(np.mean(d_final), 4) if d_final else 0.0,
        "std_teacher_weight": round(np.std(d_final), 4) if d_final else 0.0,
    }
    if d_conf:
        diagnostics["mean_weight_conf"] = round(np.mean(d_conf), 4)
    if d_explq:
        diagnostics["mean_weight_explq"] = round(np.mean(d_explq), 4)
    if d_disagree:
        diagnostics["mean_disagreement"] = round(np.mean(d_disagree), 4)
        diagnostics["p90_disagreement"] = round(
            float(np.percentile(d_disagree, 90)), 4)

    return weights, diagnostics
