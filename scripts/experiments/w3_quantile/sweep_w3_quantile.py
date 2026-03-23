#!/usr/bin/env python3
"""
W3 Quantile Regression 扫参脚本 — 从 w2_stage2 checkpoint 出发，jpn_hotel，1 epoch

用法:
  CUDA_VISIBLE_DEVICES=3 python scripts/experiments/w3_quantile/sweep_w3_quantile.py

每个配置约 12 分钟，全部 ~1.5h 完成。
"""

import copy
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
os.chdir(PROJECT_ROOT)

W2_STAGE2_CHECKPOINT = "outputs/runs/20260318_034311_search8_qwen3_w2_stage2_seed42"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs" / "w3_quantile"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# 基础配置：从 w2_stage2 出发，只用 jpn_hotel，1 epoch
BASE_CONFIG = {
    "amp": True,
    "amp_dtype": "bf16",
    "auxiliary_data": {"enabled": False},
    "batch_size": 1,
    "data_dir": "data/DimABSA2026/task-dataset/track_a/subtask_1/jpn",
    "dev_file": "jpn_hotel_dev_task1.jsonl",
    "device": "auto",
    "dataloader_num_workers": 0,
    "dataloader_persistent_workers": False,
    "domain": "hotel",
    "dual_head_mlp": {"branch_hidden": 256, "dropout": 0.1, "shared_hidden": 512},
    "eval_dataloader_num_workers": 0,
    "eval_dataloader_persistent_workers": False,
    "eval_batch_size": 1,
    "freeze_until": 24,
    "grad_accum": 4,
    "grad_clip": 1.0,
    "head_type": "dual_mlp",
    "input_format": "instruction_va_v1",
    "lang": "jpn",
    "lora": {
        "alpha": 32, "bias": "none", "dropout": 0.05, "enabled": True,
        "rank": 16, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "task_type": "feature_extraction",
    },
    "loss": "huber",
    "lr": 0.0002,
    "max_len": 192,
    "n_epochs": 1,
    "pretrain_from": W2_STAGE2_CHECKPOINT,
    "pretrain_load": {"load_backbone": True, "load_head": "always"},
    "run_test": True,
    "save_full_backbone_checkpoint": False,
    "scheduler": "cosine",
    "seed": 42,
    "small_llm": {
        "feature_dropout": 0.1,
        "gradient_checkpointing": True,
        "local_files_only": True,
        "model_name": "outputs/cache/hf_models/Qwen__Qwen3-8B-Base",
        "pooling": "gated_last_mean",
        "prompt_template": (
            "You are a multilingual valence-arousal regression backbone.\n\n"
            "Read the text and the target aspect, then produce a hidden representation for\n"
            "continuous affect prediction.\n\n"
            "Aspect: {aspect}\n\nText: {text}"
        ),
        "torch_dtype": "bfloat16",
    },
    "task": "small_llm_va",
    "teacher": {"enabled": False},
    "test_file": "jpn_hotel_test_task1.jsonl",
    "track": "A",
    "train_file": "jpn_hotel_train_alltasks.jsonl",
    "va_calibration": False,
    "va_target_normalization": True,
    "warmup_ratio": 0.1,
    "weight_decay": 0.01,
}

# W3 Quantile 扫参配置
SWEEP_CONFIGS = [
    # 0. 对照组：无 quantile
    {
        "name": "quantile_off",
        "arousal_quantile": {"enabled": False},
    },
    # 1. weight=0.1, 5 quantiles (default)
    {
        "name": "quantile_w01",
        "arousal_quantile": {
            "enabled": True, "weight": 0.1,
            "quantiles": [0.1, 0.25, 0.5, 0.75, 0.9], "dropout": 0.1,
        },
    },
    # 2. weight=0.3, 5 quantiles
    {
        "name": "quantile_w03",
        "arousal_quantile": {
            "enabled": True, "weight": 0.3,
            "quantiles": [0.1, 0.25, 0.5, 0.75, 0.9], "dropout": 0.1,
        },
    },
    # 3. weight=0.5, 5 quantiles
    {
        "name": "quantile_w05",
        "arousal_quantile": {
            "enabled": True, "weight": 0.5,
            "quantiles": [0.1, 0.25, 0.5, 0.75, 0.9], "dropout": 0.1,
        },
    },
    # 4. weight=0.3, 3 quantiles (sparse)
    {
        "name": "quantile_3q",
        "arousal_quantile": {
            "enabled": True, "weight": 0.3,
            "quantiles": [0.25, 0.5, 0.75], "dropout": 0.1,
        },
    },
    # 5. weight=0.3, 7 quantiles (dense)
    {
        "name": "quantile_7q",
        "arousal_quantile": {
            "enabled": True, "weight": 0.3,
            "quantiles": [0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95], "dropout": 0.1,
        },
    },
]


def run_one(name: str, overrides: dict) -> dict | None:
    cfg = copy.deepcopy(BASE_CONFIG)
    cfg.update(overrides)
    cfg.pop("name", None)

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", prefix=f"w3q_{name}_", delete=False, dir=str(LOG_DIR)
    ) as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
        cfg_path = f.name

    log_path = LOG_DIR / f"{name}.log"
    cmd = [
        sys.executable, "-m", "src.train.train_small_llm_va",
        "--config", cfg_path,
    ]
    print(f"\n{'='*60}")
    print(f"Running: {name}")
    print(f"Config: {cfg_path}")
    print(f"Log: {log_path}")
    print(f"{'='*60}")

    t0 = time.time()
    with open(log_path, "w") as lf:
        result = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(PROJECT_ROOT))
    elapsed = time.time() - t0
    print(f"  Finished in {elapsed:.0f}s, exit code={result.returncode}")

    # Try to read metrics
    try:
        with open(log_path) as lf:
            lines = lf.readlines()
        for line in reversed(lines):
            if "metrics.json" in line or "test_rmse_va" in line:
                print(f"  {line.strip()}")
    except Exception:
        pass

    return {"name": name, "elapsed": elapsed, "returncode": result.returncode}


def main():
    results = []
    for sweep_cfg in SWEEP_CONFIGS:
        name = sweep_cfg.pop("name")
        r = run_one(name, sweep_cfg)
        results.append(r)

    print(f"\n{'='*60}")
    print("Summary:")
    for r in results:
        status = "OK" if r["returncode"] == 0 else "FAIL"
        print(f"  {r['name']:30s} {status:5s} {r['elapsed']:.0f}s")


if __name__ == "__main__":
    main()
