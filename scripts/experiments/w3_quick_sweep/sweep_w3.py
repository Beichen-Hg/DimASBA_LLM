#!/usr/bin/env python3
"""
W3 快速扫参脚本 — 从 w2_stage2 checkpoint 出发，只用 jpn_hotel，1 epoch，~12min/run

用法:
  CUDA_VISIBLE_DEVICES=3 python scripts/experiments/w3_quick_sweep/sweep_w3.py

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
LOG_DIR = PROJECT_ROOT / "outputs" / "logs" / "w3_quick_sweep"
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

# W3 扫参配置
SWEEP_CONFIGS = [
    # 0. 无 W3 (对照组)
    {
        "name": "w3_off",
        "arousal_anti_collapse": {"enabled": False},
    },
    # 1. ordinal, weight=0.3, default boundaries
    {
        "name": "w3_ordinal_w03",
        "arousal_anti_collapse": {
            "enabled": True, "mode": "ordinal",
            "loss_weight": 0.3, "boundaries": [4.8, 5.2, 5.8, 6.2],
        },
    },
    # 2. ordinal, weight=0.1
    {
        "name": "w3_ordinal_w01",
        "arousal_anti_collapse": {
            "enabled": True, "mode": "ordinal",
            "loss_weight": 0.1, "boundaries": [4.8, 5.2, 5.8, 6.2],
        },
    },
    # 3. ordinal, weight=0.5
    {
        "name": "w3_ordinal_w05",
        "arousal_anti_collapse": {
            "enabled": True, "mode": "ordinal",
            "loss_weight": 0.5, "boundaries": [4.8, 5.2, 5.8, 6.2],
        },
    },
    # 4. ordinal, weight=0.3, 更密 boundaries
    {
        "name": "w3_ordinal_dense",
        "arousal_anti_collapse": {
            "enabled": True, "mode": "ordinal",
            "loss_weight": 0.3, "boundaries": [4.5, 5.0, 5.5, 6.0, 6.5, 7.0],
        },
    },
    # 5. ordinal, weight=0.3, temperature=0.3 (更锐利)
    {
        "name": "w3_ordinal_temp03",
        "arousal_anti_collapse": {
            "enabled": True, "mode": "ordinal",
            "loss_weight": 0.3, "boundaries": [4.8, 5.2, 5.8, 6.2],
            "ordinal_temperature": 0.3,
        },
    },
    # 6. ordinal, weight=0.3, temperature=1.0 (更平滑)
    {
        "name": "w3_ordinal_temp10",
        "arousal_anti_collapse": {
            "enabled": True, "mode": "ordinal",
            "loss_weight": 0.3, "boundaries": [4.8, 5.2, 5.8, 6.2],
            "ordinal_temperature": 1.0,
        },
    },
    # 7. ordinal, weight=0.3, primary_only=True
    {
        "name": "w3_ordinal_primary",
        "arousal_anti_collapse": {
            "enabled": True, "mode": "ordinal",
            "loss_weight": 0.3, "boundaries": [4.8, 5.2, 5.8, 6.2],
            "primary_only": True,
        },
    },
]


def run_one(sweep_cfg: dict) -> dict | None:
    """Run a single W3 config and return metrics."""
    name = sweep_cfg["name"]
    cfg = copy.deepcopy(BASE_CONFIG)
    cfg["arousal_anti_collapse"] = sweep_cfg["arousal_anti_collapse"]
    cfg["tag"] = f"w3_quick_{name}"
    cfg["recipe_name"] = f"w3_quick_{name}"

    # Write temp yaml
    import yaml
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, prefix=f"w3_{name}_")
    yaml.dump(cfg, tmp, default_flow_style=False, allow_unicode=True)
    tmp.close()

    log_path = LOG_DIR / f"{name}.log"
    print(f"\n{'='*60}")
    print(f"[{time.strftime('%H:%M:%S')}] 启动: {name}")
    print(f"  config: {tmp.name}")
    print(f"  log: {log_path}")
    print(f"{'='*60}")

    try:
        result = subprocess.run(
            ["bash", "scripts/run_one.sh", "42", tmp.name],
            capture_output=True, text=True, timeout=1800,  # 30min timeout
        )
        log_path.write_text(result.stdout + "\n" + result.stderr)

        if result.returncode != 0:
            print(f"  ❌ 失败 (exit={result.returncode})")
            # Print last 5 lines of stderr
            for line in result.stderr.strip().split("\n")[-5:]:
                print(f"    {line}")
            return None
    except subprocess.TimeoutExpired:
        print(f"  ❌ 超时 (>30min)")
        return None
    finally:
        os.unlink(tmp.name)

    # Find metrics
    import glob
    runs = sorted(glob.glob(f"outputs/runs/*w3_quick_{name}_seed42"))
    if not runs:
        print(f"  ❌ 未找到 run 目录")
        return None

    metrics_path = Path(runs[-1]) / "metrics.json"
    if not metrics_path.exists():
        print(f"  ❌ 未找到 metrics.json")
        return None

    metrics = json.loads(metrics_path.read_text())
    print(f"  ✅ 完成:")
    print(f"    dev_rmse_va  = {metrics.get('best_dev_rmse_va', 'N/A'):.4f}")
    print(f"    test_rmse_va = {metrics.get('test_rmse_va', 'N/A'):.4f}")
    print(f"    test_pcc_a   = {metrics.get('test_pcc_a', 'N/A'):.4f}")
    print(f"    test_std_gap_a = {metrics.get('test_std_gap_a', 'N/A'):.4f}")

    return {"name": name, **metrics}


def main():
    print("=" * 60)
    print("W3 快速扫参")
    print(f"  checkpoint: {W2_STAGE2_CHECKPOINT}")
    print(f"  数据: jpn_hotel only (2846 samples)")
    print(f"  epochs: 1")
    print(f"  预计每 run: ~12 min")
    print(f"  总计 {len(SWEEP_CONFIGS)} 个配置: ~{len(SWEEP_CONFIGS) * 12} min")
    print("=" * 60)

    results = []
    for sweep_cfg in SWEEP_CONFIGS:
        r = run_one(sweep_cfg)
        if r:
            results.append(r)

    # Summary
    print("\n" + "=" * 80)
    print("W3 扫参结果汇总")
    print("=" * 80)
    print(f"\n{'Name':<25} {'test_rmse_va':<14} {'test_pcc_a':<12} {'test_std_gap_a':<16} {'dev_rmse_va':<14}")
    print("-" * 80)

    for r in results:
        print(f"{r['name']:<25} "
              f"{r.get('test_rmse_va', 0):<14.4f} "
              f"{r.get('test_pcc_a', 0):<12.4f} "
              f"{r.get('test_std_gap_a', 0):<16.4f} "
              f"{r.get('best_dev_rmse_va', 0):<14.4f}")

    # Save summary
    summary_path = LOG_DIR / "sweep_summary.json"
    json.dump(results, open(summary_path, "w"), indent=2, default=str)
    print(f"\n结果已保存: {summary_path}")


if __name__ == "__main__":
    main()
