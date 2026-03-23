"""Tests for D7 teacher artifacts, weighting, and train integration."""
import json
import tempfile
import pytest
import sys
sys.path.insert(0, ".")

from src.methods.D6_teacher.teacher_artifacts import (
    load_teacher_map, join_teacher_to_samples,
)
from src.methods.D7_expl_teacher.teacher_weighting import compute_teacher_weights
from src.train.train_dimasr import teacher_weight_schedule, resolve_teacher_loss_mode


# ============================================================
# Teacher artifact backward compatibility
# ============================================================

class TestTeacherArtifactPlainBackwardCompat:
    """D6 plain artifact must load without errors and have no D7 fields."""

    def test_plain_load(self, tmp_path):
        art = tmp_path / "plain.jsonl"
        lines = [
            {"sample_key": "s1::0", "teacher_v": 5.0, "teacher_a": 4.0,
             "teacher_confidence": 0.9, "lang": "eng"},
            {"sample_key": "s2::0", "teacher_v": 3.0, "teacher_a": 6.0,
             "lang": "eng"},
        ]
        art.write_text("\n".join(json.dumps(r) for r in lines))
        tmap = load_teacher_map(art)
        assert len(tmap) == 2
        assert tmap["s1::0"]["teacher_v"] == 5.0
        assert tmap["s1::0"]["teacher_confidence"] == 0.9
        # No D7 fields
        assert "teacher_explanation" not in tmap["s1::0"]
        assert "teacher_expl_quality" not in tmap["s1::0"]

    def test_plain_join_audit_variant(self, tmp_path):
        """Plain artifact → audit.teacher_artifact_variant == 'plain'."""
        art = tmp_path / "plain.jsonl"
        lines = [
            {"sample_key": "s1::0", "teacher_v": 5.0, "teacher_a": 4.0, "lang": "eng"},
        ]
        art.write_text("\n".join(json.dumps(r) for r in lines))
        tmap = load_teacher_map(art)
        _, audit = join_teacher_to_samples(
            sample_keys=["s1::0"], teacher_map=tmap,
            sample_langs=["eng"])
        assert audit["teacher_artifact_variant"] == "plain"
        assert audit["explanation_coverage_ratio"] == 0

    def test_multi_file_load_with_override(self, tmp_path):
        """Later teacher files should override earlier records on duplicate keys."""
        art1 = tmp_path / "part1.jsonl"
        art2 = tmp_path / "part2.jsonl"
        art1.write_text("\n".join([
            json.dumps({"sample_key": "eng::s1::0", "teacher_v": 5.0, "teacher_a": 4.0}),
            json.dumps({"sample_key": "eng::s2::0", "teacher_v": 3.0, "teacher_a": 6.0}),
        ]))
        art2.write_text(json.dumps({"sample_key": "eng::s1::0", "teacher_v": 8.0, "teacher_a": 7.0}))

        tmap = load_teacher_map([art1, art2])
        assert len(tmap) == 2
        assert tmap["eng::s1::0"]["teacher_v"] == 8.0
        assert tmap["eng::s2::0"]["teacher_a"] == 6.0

    def test_multi_file_missing_path_raises(self, tmp_path):
        """Final-artifact flow should fail fast on missing configured files."""
        art = tmp_path / "part1.jsonl"
        art.write_text(json.dumps({"sample_key": "eng::s1::0", "teacher_v": 5.0, "teacher_a": 4.0}))

        with pytest.raises(FileNotFoundError):
            load_teacher_map([art, tmp_path / "missing.jsonl"])

    def test_lang_aware_key_join(self, tmp_path):
        """New lang-aware key should join directly."""
        art = tmp_path / "langaware.jsonl"
        lines = [
            {"sample_key": "eng::s1::0", "teacher_v": 5.0, "teacher_a": 4.0, "lang": "eng"},
        ]
        art.write_text("\n".join(json.dumps(r) for r in lines))
        tmap = load_teacher_map(art)
        joined, audit = join_teacher_to_samples(
            sample_keys=["eng::s1::0"], teacher_map=tmap, sample_langs=["eng"]
        )
        assert joined["eng::s1::0"]["teacher_mask"] == 1
        assert audit["num_teacher_matched"] == 1

    def test_lang_key_fallback_to_legacy_artifact(self, tmp_path):
        """New lang-aware runtime key should fallback to legacy artifact key."""
        art = tmp_path / "legacy.jsonl"
        lines = [
            {"sample_key": "s1::0", "teacher_v": 5.0, "teacher_a": 4.0, "lang": "eng"},
        ]
        art.write_text("\n".join(json.dumps(r) for r in lines))
        tmap = load_teacher_map(art)
        joined, audit = join_teacher_to_samples(
            sample_keys=["eng::s1::0"], teacher_map=tmap, sample_langs=["eng"]
        )
        assert joined["eng::s1::0"]["teacher_mask"] == 1
        assert audit["num_teacher_matched"] == 1


# ============================================================
# Explanation-aware artifact fields
# ============================================================

class TestTeacherArtifactExplFields:
    """D7 explanation-aware artifact loads D7 fields and audit reports them."""

    def test_expl_load(self, tmp_path):
        art = tmp_path / "expl.jsonl"
        lines = [
            {"sample_key": "s1::0", "teacher_v": 5.0, "teacher_a": 4.0,
             "teacher_confidence": 0.9, "lang": "eng",
             "teacher_explanation": "positive sentiment",
             "teacher_expl_quality": 0.85,
             "teacher_prompt_valence_bin": "pos",
             "teacher_prompt_arousal_bin": "mid"},
            {"sample_key": "s2::0", "teacher_v": 3.0, "teacher_a": 6.0,
             "lang": "eng",
             "teacher_explanation": "negative tone",
             "teacher_expl_quality": 0.72},
        ]
        art.write_text("\n".join(json.dumps(r) for r in lines))
        tmap = load_teacher_map(art)
        assert tmap["s1::0"]["teacher_explanation"] == "positive sentiment"
        assert tmap["s1::0"]["teacher_expl_quality"] == 0.85
        assert tmap["s1::0"]["teacher_prompt_valence_bin"] == "pos"
        assert "teacher_prompt_valence_bin" not in tmap["s2::0"]

    def test_expl_audit(self, tmp_path):
        art = tmp_path / "expl.jsonl"
        lines = [
            {"sample_key": "s1::0", "teacher_v": 5.0, "teacher_a": 4.0,
             "lang": "eng", "teacher_explanation": "good",
             "teacher_expl_quality": 0.8},
            {"sample_key": "s2::0", "teacher_v": 3.0, "teacher_a": 6.0,
             "lang": "eng"},  # no explanation
        ]
        art.write_text("\n".join(json.dumps(r) for r in lines))
        tmap = load_teacher_map(art)
        _, audit = join_teacher_to_samples(
            sample_keys=["s1::0", "s2::0"], teacher_map=tmap,
            sample_langs=["eng", "eng"])
        assert audit["teacher_artifact_variant"] == "explanation_aware"
        assert audit["num_with_explanation"] == 1
        assert audit["explanation_coverage_ratio"] == 0.5
        assert audit["expl_quality_mean"] == 0.8


# ============================================================
# Teacher weighting
# ============================================================

class TestTeacherWeightingDefaultAllOne:
    """When weighting.enabled=false, all weights should be 1.0."""

    def test_disabled(self):
        keys = ["s1::0", "s2::0"]
        tmap = {
            "s1::0": {"teacher_v": 5.0, "teacher_a": 4.0, "teacher_mask": 1,
                       "teacher_confidence": 0.5, "teacher_expl_quality": 0.3},
            "s2::0": {"teacher_v": 3.0, "teacher_a": 6.0, "teacher_mask": 1},
        }
        gold = {"s1::0": (5.0, 4.0), "s2::0": (3.0, 6.0)}
        cfg = {"enabled": False}
        weights, diag = compute_teacher_weights(keys, tmap, gold, cfg)
        assert weights["s1::0"] == 1.0
        assert weights["s2::0"] == 1.0

    def test_missing_teacher_gets_zero(self):
        keys = ["s1::0", "s2::0"]
        tmap = {"s1::0": {"teacher_v": 5.0, "teacher_a": 4.0, "teacher_mask": 1}}
        gold = {}
        cfg = {"enabled": True}
        weights, _ = compute_teacher_weights(keys, tmap, gold, cfg)
        assert weights["s2::0"] == 0.0


class TestTeacherWeightingConfAndExplQ:
    """use_confidence + use_expl_quality → multiplicative."""

    def test_conf_only(self):
        keys = ["s1::0"]
        tmap = {"s1::0": {"teacher_v": 5.0, "teacher_a": 4.0,
                           "teacher_mask": 1, "teacher_confidence": 0.6}}
        gold = {"s1::0": (5.0, 4.0)}
        cfg = {"enabled": True, "use_confidence": True,
               "use_expl_quality": False, "use_disagreement": False,
               "min_weight": 0.0, "max_weight": 1.0}
        weights, diag = compute_teacher_weights(keys, tmap, gold, cfg)
        assert abs(weights["s1::0"] - 0.6) < 1e-6

    def test_explq_only(self):
        keys = ["s1::0"]
        tmap = {"s1::0": {"teacher_v": 5.0, "teacher_a": 4.0,
                           "teacher_mask": 1, "teacher_expl_quality": 0.7}}
        gold = {"s1::0": (5.0, 4.0)}
        cfg = {"enabled": True, "use_confidence": False,
               "use_expl_quality": True, "use_disagreement": False,
               "min_weight": 0.0, "max_weight": 1.0}
        weights, _ = compute_teacher_weights(keys, tmap, gold, cfg)
        assert abs(weights["s1::0"] - 0.7) < 1e-6

    def test_conf_times_explq(self):
        keys = ["s1::0"]
        tmap = {"s1::0": {"teacher_v": 5.0, "teacher_a": 4.0,
                           "teacher_mask": 1, "teacher_confidence": 0.8,
                           "teacher_expl_quality": 0.5}}
        gold = {"s1::0": (5.0, 4.0)}
        cfg = {"enabled": True, "use_confidence": True,
               "use_expl_quality": True, "use_disagreement": False,
               "min_weight": 0.0, "max_weight": 1.0}
        weights, _ = compute_teacher_weights(keys, tmap, gold, cfg)
        assert abs(weights["s1::0"] - 0.4) < 1e-6  # 0.8 * 0.5


class TestTeacherWeightingDisagreement:
    """Disagreement-based weighting: linear_decay and huber_like."""

    def test_linear_decay_zero_dist(self):
        """Perfect agreement → weight = 1.0."""
        keys = ["s1::0"]
        tmap = {"s1::0": {"teacher_v": 5.0, "teacher_a": 4.0, "teacher_mask": 1}}
        gold = {"s1::0": (5.0, 4.0)}
        cfg = {"enabled": True, "use_confidence": False,
               "use_expl_quality": False, "use_disagreement": True,
               "disagreement_mode": "linear_decay",
               "disagreement_clip": 4.0,
               "min_weight": 0.0, "max_weight": 1.0}
        weights, diag = compute_teacher_weights(keys, tmap, gold, cfg)
        assert abs(weights["s1::0"] - 1.0) < 1e-6
        assert diag["mean_disagreement"] == 0.0

    def test_linear_decay_large_dist(self):
        """Large disagreement → weight near min."""
        keys = ["s1::0"]
        # dist = sqrt((8-2)^2 + (8-2)^2) = sqrt(72) ≈ 8.49 > clip=4
        tmap = {"s1::0": {"teacher_v": 8.0, "teacher_a": 8.0, "teacher_mask": 1}}
        gold = {"s1::0": (2.0, 2.0)}
        cfg = {"enabled": True, "use_confidence": False,
               "use_expl_quality": False, "use_disagreement": True,
               "disagreement_mode": "linear_decay",
               "disagreement_clip": 4.0,
               "min_weight": 0.0, "max_weight": 1.0}
        weights, _ = compute_teacher_weights(keys, tmap, gold, cfg)
        assert weights["s1::0"] == 0.0  # dist > clip → 0

    def test_huber_like(self):
        """huber_like: w = 1/(1+dist)."""
        keys = ["s1::0"]
        # dist = sqrt((6-5)^2 + (5-4)^2) = sqrt(2) ≈ 1.414
        tmap = {"s1::0": {"teacher_v": 6.0, "teacher_a": 5.0, "teacher_mask": 1}}
        gold = {"s1::0": (5.0, 4.0)}
        cfg = {"enabled": True, "use_confidence": False,
               "use_expl_quality": False, "use_disagreement": True,
               "disagreement_mode": "huber_like",
               "min_weight": 0.0, "max_weight": 1.0}
        weights, _ = compute_teacher_weights(keys, tmap, gold, cfg)
        import math
        expected = 1.0 / (1.0 + math.sqrt(2))
        assert abs(weights["s1::0"] - expected) < 1e-4


# ============================================================
# Teacher lambda schedule (warmup + ramp)
# ============================================================

class TestTeacherLambdaSchedule:
    """test_teacher_lambda_schedule_warmup_ramp"""

    def test_no_warmup_no_ramp(self):
        assert teacher_weight_schedule(0, 0.3, warmup_epochs=0, ramp_epochs=0) == 0.3
        assert teacher_weight_schedule(4, 0.3, warmup_epochs=0, ramp_epochs=0) == 0.3

    def test_warmup_only(self):
        # epoch < warmup → 0
        assert teacher_weight_schedule(0, 0.3, warmup_epochs=2, ramp_epochs=0) == 0.0
        assert teacher_weight_schedule(1, 0.3, warmup_epochs=2, ramp_epochs=0) == 0.0
        # epoch >= warmup → full
        assert teacher_weight_schedule(2, 0.3, warmup_epochs=2, ramp_epochs=0) == 0.3

    def test_ramp_only(self):
        # ramp over 3 epochs (no warmup)
        w0 = teacher_weight_schedule(0, 0.3, warmup_epochs=0, ramp_epochs=3)
        w1 = teacher_weight_schedule(1, 0.3, warmup_epochs=0, ramp_epochs=3)
        w2 = teacher_weight_schedule(2, 0.3, warmup_epochs=0, ramp_epochs=3)
        w3 = teacher_weight_schedule(3, 0.3, warmup_epochs=0, ramp_epochs=3)
        assert abs(w0 - 0.1) < 1e-6   # 0.3 * 1/3
        assert abs(w1 - 0.2) < 1e-6   # 0.3 * 2/3
        assert abs(w2 - 0.3) < 1e-6   # 0.3 * 3/3
        assert abs(w3 - 0.3) < 1e-6   # full

    def test_warmup_plus_ramp(self):
        # warmup=1, ramp=2
        assert teacher_weight_schedule(0, 0.3, warmup_epochs=1, ramp_epochs=2) == 0.0
        w1 = teacher_weight_schedule(1, 0.3, warmup_epochs=1, ramp_epochs=2)
        w2 = teacher_weight_schedule(2, 0.3, warmup_epochs=1, ramp_epochs=2)
        w3 = teacher_weight_schedule(3, 0.3, warmup_epochs=1, ramp_epochs=2)
        assert abs(w1 - 0.15) < 1e-6  # 0.3 * 1/2
        assert abs(w2 - 0.3) < 1e-6   # 0.3 * 2/2
        assert abs(w3 - 0.3) < 1e-6   # full


class TestTeacherLossModeResolution:
    def test_prefers_loss_mode(self):
        cfg = {"loss_mode": "huber", "mode": "mse"}
        assert resolve_teacher_loss_mode(cfg) == "huber"

    def test_falls_back_to_legacy_mode(self):
        cfg = {"mode": "mse"}
        assert resolve_teacher_loss_mode(cfg) == "mse"
