"""Helpers for resolving experiment config files."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import yaml


def _load_yaml_dict(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _sort_config_paths(path: Path) -> tuple[int, str]:
    return (len(path.parts), str(path))


def discover_method_configs(methods_dir: str | Path = "configs/methods") -> tuple[dict[str, str], dict[str, list[str]]]:
    """Discover tagged method configs under ``methods_dir``.

    Returns:
        ``(resolved, conflicts)`` where:
        - ``resolved`` maps tag -> canonical path
        - ``conflicts`` maps tag -> list[path] for duplicate tags with differing content

    Duplicate tags with identical YAML content are allowed; the shallowest path wins.
    """
    root = Path(methods_dir)
    tag_to_entries: dict[str, list[tuple[Path, dict]]] = defaultdict(list)

    for path in sorted(root.rglob("*.yaml"), key=_sort_config_paths):
        cfg = _load_yaml_dict(path)
        tag = cfg.get("tag")
        if tag:
            tag_to_entries[str(tag)].append((path, cfg))

    resolved: dict[str, str] = {}
    conflicts: dict[str, list[str]] = {}
    for tag, entries in tag_to_entries.items():
        entries = sorted(entries, key=lambda item: _sort_config_paths(item[0]))
        canonical_cfg = entries[0][1]
        if any(cfg != canonical_cfg for _, cfg in entries[1:]):
            conflicts[tag] = [str(path) for path, _ in entries]
            continue
        resolved[tag] = str(entries[0][0])
    return resolved, conflicts


def list_method_tags(methods_dir: str | Path = "configs/methods") -> list[str]:
    resolved, conflicts = discover_method_configs(methods_dir)
    return sorted(set(resolved) | set(conflicts))


def resolve_method_config(identifier: str, methods_dir: str | Path = "configs/methods") -> str:
    """Resolve a config identifier to a YAML path.

    ``identifier`` may be either:
    - a direct path to a YAML file, or
    - a config ``tag`` discovered under ``methods_dir``
    """
    path = Path(identifier)
    if path.exists():
        return str(path)

    resolved, conflicts = discover_method_configs(methods_dir)
    if identifier in conflicts:
        conflict_paths = "\n  - ".join(conflicts[identifier])
        raise ValueError(
            f"tag {identifier} is ambiguous across multiple non-identical configs:\n  - {conflict_paths}\n"
            "Please pass the config file path explicitly."
        )
    if identifier not in resolved:
        raise KeyError(identifier)
    return resolved[identifier]
