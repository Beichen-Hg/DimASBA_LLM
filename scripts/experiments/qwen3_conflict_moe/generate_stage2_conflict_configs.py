#!/usr/bin/env python3
"""Generate isolated conflict-analysis and MoE Stage2 configs."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml


SCRIPT_DIR = Path(__file__).resolve().parent
MAIN_TABLE_DIR = SCRIPT_DIR.parent / "qwen3_w123_main_table"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "generated"

BASE_STAGE1_12DS = MAIN_TABLE_DIR / "search8_qwen3_w2_stage1_12ds.yaml"
BASE_STAGE2_12DS = MAIN_TABLE_DIR / "search8_qwen3_w2_stage2_12ds.yaml"
BASE_STAGE2_UNIFORM = MAIN_TABLE_DIR / "search8_qwen3_w2_stage2.yaml"

ADDED_12DS_SOURCE_KEYS = [
    "jpn_hotel",
    "jpn_finance",
    "rus_restaurant",
    "zho_finance",
    "zho_environmental_protection",
    "pcm_politics",
]


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"expected dict yaml at {path}")
    return data


def dump_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def source_key(source: dict) -> str:
    return f"{source['lang']}_{source['domain']}"


def set_common_tag_fields(cfg: dict, tag: str) -> dict:
    cfg["tag"] = tag
    cfg["recipe_name"] = tag
    return cfg


def clone_stage1(base_cfg: dict, tag: str) -> dict:
    cfg = copy.deepcopy(base_cfg)
    return set_common_tag_fields(cfg, tag)


def clone_stage2(base_cfg: dict, tag: str) -> dict:
    cfg = copy.deepcopy(base_cfg)
    cfg["pretrain_from"] = "__STAGE1_RUN__"
    if "pretrain_load" not in cfg:
        cfg["pretrain_load"] = {"load_backbone": True, "load_head": "never"}
    return set_common_tag_fields(cfg, tag)


def filter_sources(cfg: dict, drop_keys: set[str]) -> dict:
    cfg = copy.deepcopy(cfg)
    aux_sources = cfg.get("auxiliary_data", {}).get("sources", [])
    cfg["auxiliary_data"]["sources"] = [
        src for src in aux_sources
        if source_key(src) not in drop_keys
    ]
    return cfg


def reweight_sources(cfg: dict, weight_overrides: dict[str, float]) -> dict:
    cfg = copy.deepcopy(cfg)
    for src in cfg.get("auxiliary_data", {}).get("sources", []):
        key = source_key(src)
        if key in weight_overrides:
            src["weight"] = float(weight_overrides[key])
    return cfg


def append_source(cfg: dict, source: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    aux_sources = cfg.get("auxiliary_data", {}).setdefault("sources", [])
    keys = {source_key(src) for src in aux_sources}
    new_key = source_key(source)
    if new_key not in keys:
        aux_sources.append(copy.deepcopy(source))
    return cfg


def build_moe_variant(cfg: dict, tag: str) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg["head_type"] = "moe"
    cfg.pop("dual_head_mlp", None)
    cfg["moe_head"] = {
        "num_experts": 4,
        "top_k": 2,
        "expert_hidden": 256,
        "dropout": 0.1,
        "router_aux_weight": 0.01,
        "router_z_weight": 0.001,
    }
    return set_common_tag_fields(cfg, tag)


def generate_configs(output_dir: Path) -> list[Path]:
    stage1_base = load_yaml(BASE_STAGE1_12DS)
    stage2_12ds_base = load_yaml(BASE_STAGE2_12DS)
    stage2_uniform_base = load_yaml(BASE_STAGE2_UNIFORM)
    uniform_eng_env = next(
        src for src in stage2_uniform_base["auxiliary_data"]["sources"]
        if source_key(src) == "eng_environmental_protection"
    )

    generated: list[tuple[str, dict]] = []

    generated.append((
        "qwen3_conflict_stage1_12ds",
        clone_stage1(stage1_base, "qwen3_conflict_stage1_12ds"),
    ))

    ref_cfg = clone_stage2(stage2_12ds_base, "qwen3_conflict_stage2_12ds_ref")
    generated.append((ref_cfg["tag"], ref_cfg))

    for key in ADDED_12DS_SOURCE_KEYS:
        tag = f"qwen3_conflict_stage2_12ds_loso_{key}"
        cfg = filter_sources(ref_cfg, {key})
        generated.append((tag, set_common_tag_fields(cfg, tag)))

    restore_eng_env_cfg = append_source(ref_cfg, uniform_eng_env)
    restore_eng_env_cfg = set_common_tag_fields(
        restore_eng_env_cfg,
        "qwen3_conflict_stage2_12ds_restore_eng_environmental_protection",
    )
    generated.append((restore_eng_env_cfg["tag"], restore_eng_env_cfg))

    added_half_cfg = reweight_sources(ref_cfg, {key: 0.5 for key in ADDED_12DS_SOURCE_KEYS})
    added_half_cfg = set_common_tag_fields(
        added_half_cfg,
        "qwen3_conflict_stage2_12ds_weight_added_half",
    )
    generated.append((added_half_cfg["tag"], added_half_cfg))

    added_quarter_cfg = reweight_sources(ref_cfg, {key: 0.25 for key in ADDED_12DS_SOURCE_KEYS})
    added_quarter_cfg = set_common_tag_fields(
        added_quarter_cfg,
        "qwen3_conflict_stage2_12ds_weight_added_quarter",
    )
    generated.append((added_quarter_cfg["tag"], added_quarter_cfg))

    cjk_soft_cfg = reweight_sources(
        ref_cfg,
        {
            "jpn_hotel": 1.15,
            "jpn_finance": 1.15,
            "zho_laptop": 1.10,
            "zho_restaurant": 1.10,
            "zho_finance": 1.10,
            "zho_environmental_protection": 1.10,
            "eng_restaurant": 0.80,
            "eng_laptop": 0.80,
            "deu_politics": 0.75,
            "ukr_restaurant": 0.75,
            "rus_restaurant": 0.75,
            "pcm_politics": 0.75,
        },
    )
    cjk_soft_cfg = set_common_tag_fields(
        cjk_soft_cfg,
        "qwen3_conflict_stage2_12ds_weight_cjk_soft",
    )
    generated.append((cjk_soft_cfg["tag"], cjk_soft_cfg))

    moe_ref_cfg = build_moe_variant(ref_cfg, "qwen3_conflict_stage2_12ds_moe_ref")
    generated.append((moe_ref_cfg["tag"], moe_ref_cfg))

    moe_added_half_cfg = build_moe_variant(added_half_cfg, "qwen3_conflict_stage2_12ds_moe_added_half")
    generated.append((moe_added_half_cfg["tag"], moe_added_half_cfg))

    output_paths: list[Path] = []
    for tag, cfg in generated:
        path = output_dir / f"{tag}.yaml"
        dump_yaml(path, cfg)
        output_paths.append(path)
    return output_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where generated YAML configs will be written.",
    )
    args = parser.parse_args()
    paths = generate_configs(args.output_dir)
    print(f"Generated {len(paths)} configs in {args.output_dir}")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
