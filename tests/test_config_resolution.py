"""Tests for experiment config discovery and resolution."""

from pathlib import Path

import pytest
import yaml

from src.utils.configs import discover_method_configs, list_method_tags, resolve_method_config


def _write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=True), encoding="utf-8")


def test_resolve_direct_path(tmp_path):
    path = tmp_path / "custom.yaml"
    _write_yaml(path, {"tag": "custom_tag", "task": "dimasr"})

    assert resolve_method_config(str(path), methods_dir=tmp_path) == str(path)


def test_identical_duplicate_tags_choose_shallowest(tmp_path):
    shallow = tmp_path / "d18.yaml"
    deep = tmp_path / "core" / "d18.yaml"
    cfg = {"tag": "d18", "task": "dimasr", "lr": 1e-5}
    _write_yaml(shallow, cfg)
    _write_yaml(deep, cfg)

    resolved, conflicts = discover_method_configs(tmp_path)

    assert conflicts == {}
    assert resolved["d18"] == str(shallow)
    assert resolve_method_config("d18", methods_dir=tmp_path) == str(shallow)


def test_conflicting_duplicate_tags_raise(tmp_path):
    shallow = tmp_path / "d18.yaml"
    deep = tmp_path / "core" / "d18.yaml"
    _write_yaml(shallow, {"tag": "d18", "task": "dimasr", "lr": 1e-5})
    _write_yaml(deep, {"tag": "d18", "task": "dimasr", "lr": 2e-5})

    resolved, conflicts = discover_method_configs(tmp_path)
    assert "d18" not in resolved
    assert len(conflicts["d18"]) == 2
    assert sorted(list_method_tags(tmp_path)) == ["d18"]

    with pytest.raises(ValueError):
        resolve_method_config("d18", methods_dir=tmp_path)
