"""Test DimABSA2026 official format: JSONL I/O, field order, VA range, rounding."""
import sys
import os
import json
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models.losses import format_va
from src.eval.writer_va import write_predictions
from src.data.dimabsa2026 import load_samples, expand_to_aspect_level


SAMPLE_TRAIN = [
    {"ID": "1", "Text": "The food was great", "Aspect": ["food", "Service"],
     "Aspect_VA": [{"Aspect": "food", "VA": "7.50#6.00"}, {"Aspect": "Service", "VA": "5.00#4.00"}]},
    {"ID": "2", "Text": "Terrible place", "Aspect": ["place"],
     "Aspect_VA": [{"Aspect": "place", "VA": "2.00#7.00"}]},
]

SAMPLE_TEST_NO_GOLD = [
    {"ID": "3", "Text": "Nice ambiance", "Aspect": ["ambiance", "Decor"]},
]


def _write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


class TestFormatVA:
    def test_basic(self):
        assert format_va(5.0, 3.0) == "5.00#3.00"

    def test_clamp_low(self):
        assert format_va(0.5, 0.1) == "1.00#1.00"

    def test_clamp_high(self):
        assert format_va(10.0, 99.0) == "9.00#9.00"

    def test_rounding(self):
        assert format_va(5.556, 3.444) == "5.56#3.44"

    def test_boundary(self):
        assert format_va(1.0, 9.0) == "1.00#9.00"


class TestDataLoading:
    def test_load_with_gold(self, tmp_path):
        _write_jsonl(tmp_path / "train.jsonl", SAMPLE_TRAIN)
        cfg = {"data_dir": str(tmp_path)}
        samples = load_samples(cfg, "train")
        assert len(samples) == 2
        assert samples[0]["aspects"] == ["food", "Service"]
        assert samples[0]["gold_va"] == [(7.5, 6.0), (5.0, 4.0)]

    def test_load_no_gold(self, tmp_path):
        _write_jsonl(tmp_path / "test.jsonl", SAMPLE_TEST_NO_GOLD)
        cfg = {"data_dir": str(tmp_path)}
        samples = load_samples(cfg, "test")
        assert samples[0]["gold_va"] is None

    def test_expand_aspect_level(self, tmp_path):
        _write_jsonl(tmp_path / "train.jsonl", SAMPLE_TRAIN)
        cfg = {"data_dir": str(tmp_path)}
        samples = load_samples(cfg, "train")
        aspects = expand_to_aspect_level(samples)
        assert len(aspects) == 3  # 2 + 1
        assert aspects[0]["aspect"] == "food"
        assert aspects[1]["aspect"] == "Service"
        assert aspects[2]["aspect"] == "place"

    def test_missing_file(self, tmp_path):
        cfg = {"data_dir": str(tmp_path)}
        samples = load_samples(cfg, "nonexistent")
        assert samples == []


class TestWriter:
    def test_predictions_format(self, tmp_path):
        preds = [
            {"id": "1", "aspect": "food", "aspect_index": 0,
             "sample_aspects": ["food", "Service"], "v_pred": 7.5, "a_pred": 6.0},
            {"id": "1", "aspect": "Service", "aspect_index": 1,
             "sample_aspects": ["food", "Service"], "v_pred": 5.0, "a_pred": 4.0},
            {"id": "2", "aspect": "place", "aspect_index": 0,
             "sample_aspects": ["place"], "v_pred": 2.0, "a_pred": 7.0},
        ]
        out = tmp_path / "predictions.jsonl"
        write_predictions(preds, out)

        lines = out.read_text().strip().split("\n")
        assert len(lines) == 2

        r1 = json.loads(lines[0])
        assert r1["ID"] == "1"
        assert len(r1["Aspect_VA"]) == 2
        assert r1["Aspect_VA"][0]["Aspect"] == "food"
        assert r1["Aspect_VA"][1]["Aspect"] == "Service"
        assert "#" in r1["Aspect_VA"][0]["VA"]

        # Check VA format: two decimals
        v, a = r1["Aspect_VA"][0]["VA"].split("#")
        assert len(v.split(".")[1]) == 2
        assert len(a.split(".")[1]) == 2

    def test_order_preserved(self, tmp_path):
        """Aspect order must match input order even if preds arrive shuffled."""
        preds = [
            {"id": "X", "aspect": "B", "aspect_index": 1,
             "sample_aspects": ["A", "B"], "v_pred": 3.0, "a_pred": 3.0},
            {"id": "X", "aspect": "A", "aspect_index": 0,
             "sample_aspects": ["A", "B"], "v_pred": 5.0, "a_pred": 5.0},
        ]
        out = tmp_path / "pred.jsonl"
        write_predictions(preds, out)
        r = json.loads(out.read_text().strip())
        assert r["Aspect_VA"][0]["Aspect"] == "A"
        assert r["Aspect_VA"][1]["Aspect"] == "B"

    def test_clamp_in_output(self, tmp_path):
        preds = [
            {"id": "Z", "aspect": "x", "aspect_index": 0,
             "sample_aspects": ["x"], "v_pred": 0.5, "a_pred": 10.0},
        ]
        out = tmp_path / "pred.jsonl"
        write_predictions(preds, out)
        r = json.loads(out.read_text().strip())
        v, a = r["Aspect_VA"][0]["VA"].split("#")
        assert float(v) >= 1.0
        assert float(a) <= 9.0

    def test_no_gold_still_writes(self, tmp_path):
        """Test that predictions are written even when no gold labels exist."""
        _write_jsonl(tmp_path / "test.jsonl", SAMPLE_TEST_NO_GOLD)
        cfg = {"data_dir": str(tmp_path)}
        samples = load_samples(cfg, "test")
        assert samples[0]["gold_va"] is None
        aspects = expand_to_aspect_level(samples)
        assert len(aspects) == 2
        assert aspects[0]["v"] is None
        # Simulate predictions
        preds = [
            {"id": "3", "aspect": "ambiance", "aspect_index": 0,
             "sample_aspects": ["ambiance", "Decor"], "v_pred": 5.0, "a_pred": 5.0},
            {"id": "3", "aspect": "Decor", "aspect_index": 1,
             "sample_aspects": ["ambiance", "Decor"], "v_pred": 6.0, "a_pred": 4.0},
        ]
        out = tmp_path / "pred.jsonl"
        write_predictions(preds, out)
        r = json.loads(out.read_text().strip())
        assert r["ID"] == "3"
        assert len(r["Aspect_VA"]) == 2
        assert r["Aspect_VA"][0]["Aspect"] == "ambiance"
        assert r["Aspect_VA"][1]["Aspect"] == "Decor"


# class TestCheckPredictions:
#     def test_valid_predictions(self, tmp_path):
#         from scripts.check_predictions import check
#         _write_jsonl(tmp_path / "input.jsonl", SAMPLE_TRAIN)
#         preds = [
#             {"ID": "1", "Aspect_VA": [
#                 {"Aspect": "food", "VA": "7.50#6.00"},
#                 {"Aspect": "Service", "VA": "5.00#4.00"}]},
#             {"ID": "2", "Aspect_VA": [
#                 {"Aspect": "place", "VA": "2.00#7.00"}]},
#         ]
#         _write_jsonl(tmp_path / "pred.jsonl", preds)
#         errors = check(str(tmp_path / "input.jsonl"), str(tmp_path / "pred.jsonl"))
#         assert errors == []
#
#     def test_wrong_aspect_order(self, tmp_path):
#         from scripts.check_predictions import check
#         _write_jsonl(tmp_path / "input.jsonl", SAMPLE_TRAIN[:1])
#         preds = [{"ID": "1", "Aspect_VA": [
#             {"Aspect": "Service", "VA": "5.00#4.00"},
#             {"Aspect": "food", "VA": "7.50#6.00"}]}]
#         _write_jsonl(tmp_path / "pred.jsonl", preds)
#         errors = check(str(tmp_path / "input.jsonl"), str(tmp_path / "pred.jsonl"))
#         assert len(errors) > 0
