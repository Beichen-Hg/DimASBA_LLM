#!/usr/bin/env python3
"""D32b 统一评估脚本：用一个 checkpoint 在所有数据集上做推理评估

用法：
    python scripts/eval_all_datasets.py <checkpoint_dir>

例如：
    python scripts/eval_all_datasets.py outputs/runs/20260303_210957_d32b_7lang_optimized
"""
import sys
import json
import yaml
import torch
import numpy as np
from pathlib import Path

sys.path.insert(0, ".")

from src.data.dimabsa2026 import load_samples, expand_to_aspect_level
from src.models.encoder import build_encoder
from src.models.heads import VARegressionHead, VARegressionMLPHead
from src.data.datamodule import build_dimasr_dataloader
from src.eval.metrics_va import rmse_v, rmse_a, rmse_va, pcc_v, pcc_a
from src.train.calibration import make_calibrator

# 所有要评估的数据集 (排除 TAT 和 PCM: XLM-R 不支持)
EVAL_DATASETS = [
    # (name, track, lang, domain, data_dir, dev_file, test_file)
    ("ZHO env", "B", "zho", "environmental_protection",
     "data/DimABSA2026/task-dataset/track_b/subtask_1/zho",
     "zho_environmental_protection_dev_task1.jsonl",
     "zho_environmental_protection_test_task1.jsonl"),
    ("ZHO finance", "A", "zho", "finance",
     "data/DimABSA2026/task-dataset/track_a/subtask_1/zho",
     "zho_finance_dev_task1.jsonl",
     "zho_finance_test_task1.jsonl"),
    ("ZHO restaurant", "A", "zho", "restaurant",
     "data/DimABSA2026/task-dataset/track_a/subtask_1/zho",
     "zho_restaurant_dev_task1.jsonl",
     "zho_restaurant_test_task1.jsonl"),
    ("ZHO laptop", "A", "zho", "laptop",
     "data/DimABSA2026/task-dataset/track_a/subtask_1/zho",
     "zho_laptop_dev_task1.jsonl",
     "zho_laptop_test_task1.jsonl"),
    ("ENG env", "B", "eng", "environmental_protection",
     "data/DimABSA2026/task-dataset/track_b/subtask_1/eng",
     "eng_environmental_protection_dev_task1.jsonl",
     "eng_environmental_protection_test_task1.jsonl"),
    ("ENG laptop", "A", "eng", "laptop",
     "data/DimABSA2026/task-dataset/track_a/subtask_1/eng",
     "eng_laptop_dev_task1.jsonl",
     "eng_laptop_test_task1.jsonl"),
    ("ENG restaurant", "A", "eng", "restaurant",
     "data/DimABSA2026/task-dataset/track_a/subtask_1/eng",
     "eng_restaurant_dev_task1.jsonl",
     "eng_restaurant_test_task1.jsonl"),
    ("JPN finance", "A", "jpn", "finance",
     "data/DimABSA2026/task-dataset/track_a/subtask_1/jpn",
     "jpn_finance_dev_task1.jsonl",
     "jpn_finance_test_task1.jsonl"),
    ("JPN hotel", "A", "jpn", "hotel",
     "data/DimABSA2026/task-dataset/track_a/subtask_1/jpn",
     "jpn_hotel_dev_task1.jsonl",
     "jpn_hotel_test_task1.jsonl"),
    ("DEU politics", "B", "deu", "politics",
     "data/DimABSA2026/task-dataset/track_b/subtask_1/deu",
     "deu_politics_dev_task1.jsonl",
     "deu_politics_test_task1.jsonl"),
    ("RUS restaurant", "A", "rus", "restaurant",
     "data/DimABSA2026/task-dataset/track_a/subtask_1/rus",
     "rus_restaurant_dev_task1.jsonl",
     "rus_restaurant_test_task1.jsonl"),
    ("UKR restaurant", "A", "ukr", "restaurant",
     "data/DimABSA2026/task-dataset/track_a/subtask_1/ukr",
     "ukr_restaurant_dev_task1.jsonl",
     "ukr_restaurant_test_task1.jsonl"),
    ("SWA politics", "B", "swa", "politics",
     "data/DimABSA2026/task-dataset/track_b/subtask_1/swa",
     "swa_politics_dev_task1.jsonl",
     "swa_politics_test_task1.jsonl"),
]

# D18d 基线结果
D18D_BASELINE = {
    "ZHO env": 0.5583,
    "ZHO finance": 0.5018,
    "ZHO restaurant": 0.9770,
    "ZHO laptop": 0.6686,
    "ENG env": 1.6836,
    "ENG laptop": 1.2950,
    "ENG restaurant": 1.3595,
    "JPN finance": 0.8435,
    "JPN hotel": 0.6792,
    "DEU politics": 1.4011,
    "RUS restaurant": 1.3144,
    "UKR restaurant": 1.2814,
    "SWA politics": 1.9208,
}


def predict(encoder, va_head, data, tokenizer, device, max_len=128, input_format="aspect_sep_text"):
    encoder.eval()
    va_head.eval()
    loader = build_dimasr_dataloader(
        data, tokenizer, batch_size=32, shuffle=False,
        max_len=max_len, input_format=input_format)
    preds = []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            h = encoder(ids, mask)
            va = va_head.predict(h).cpu()
            for i, idx in enumerate(batch["idx"]):
                s = data[idx]
                p = {
                    "v_pred": va[i, 0].item(),
                    "a_pred": va[i, 1].item(),
                }
                if s.get("v") is not None:
                    p["v_true"] = s["v"]
                    p["a_true"] = s["a"]
                preds.append(p)
    return preds


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/eval_all_datasets.py <checkpoint_dir>")
        sys.exit(1)

    ckpt_dir = Path(sys.argv[1])
    ckpt_path = ckpt_dir / "checkpoint.pt"
    cfg_path = ckpt_dir / "config.yaml"

    if not ckpt_path.exists():
        print(f"Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    cfg = yaml.safe_load(open(cfg_path))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    encoder, tokenizer, hidden = build_encoder(cfg)
    head_hidden = cfg.get("head_hidden", 0)
    if head_hidden > 0:
        va_head = VARegressionMLPHead(hidden, head_hidden)
    else:
        va_head = VARegressionHead(hidden)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    encoder.load_state_dict(ckpt["encoder"])
    va_head.load_state_dict(ckpt["va_head"])
    encoder = encoder.to(device)
    va_head = va_head.to(device)

    max_len = cfg.get("max_len", 128)
    input_fmt = cfg.get("input_format", "aspect_sep_text")

    print(f"\nEvaluating checkpoint: {ckpt_dir}")
    print(f"{'='*85}")
    print(f"{'Dataset':<20} {'test_rmse_va':>12} {'D18d':>8} {'Change':>8} {'Status':>8}")
    print(f"{'-'*85}")

    all_results = {}
    improved = 0
    total = 0

    for name, track, lang, domain, data_dir, dev_file, test_file in EVAL_DATASETS:
        load_cfg = {
            "data_dir": data_dir,
            "dev_file": dev_file,
            "test_file": test_file,
            "track": track,
            "lang": lang,
            "domain": domain,
        }

        # Load dev & test
        try:
            dev_raw = load_samples({**load_cfg, "dev_file": dev_file}, "dev")
            dev_data = expand_to_aspect_level(dev_raw)
            dev_data = [s for s in dev_data if s.get("v") is not None]

            test_raw = load_samples({**load_cfg, "test_file": test_file}, "test")
            test_data = expand_to_aspect_level(test_raw)
        except Exception as e:
            print(f"{name:<20} {'ERROR':>12} — {e}")
            continue

        # Predict on dev → fit calibration
        dev_preds = predict(encoder, va_head, dev_data, tokenizer, device, max_len, input_fmt)
        has_dev_gold = all(p.get("v_true") is not None for p in dev_preds)

        calib_v, calib_a = None, None
        if has_dev_gold:
            vp = np.array([p["v_pred"] for p in dev_preds])
            ap = np.array([p["a_pred"] for p in dev_preds])
            vt = np.array([p["v_true"] for p in dev_preds])
            at = np.array([p["a_true"] for p in dev_preds])
            calib_v = make_calibrator("ols").fit(vp, vt)
            calib_a = make_calibrator("ols").fit(ap, at)

        # Predict on test
        test_preds = predict(encoder, va_head, test_data, tokenizer, device, max_len, input_fmt)

        # Apply calibration
        if calib_v is not None:
            vp_raw = np.array([p["v_pred"] for p in test_preds])
            ap_raw = np.array([p["a_pred"] for p in test_preds])
            vp_cal = np.clip(calib_v.transform(vp_raw), 1.0, 9.0)
            ap_cal = np.clip(calib_a.transform(ap_raw), 1.0, 9.0)
            for i, p in enumerate(test_preds):
                p["v_pred"] = float(vp_cal[i])
                p["a_pred"] = float(ap_cal[i])

        # Compute metrics
        has_test_gold = all(p.get("v_true") is not None for p in test_preds)
        if has_test_gold:
            vp = np.array([p["v_pred"] for p in test_preds])
            ap = np.array([p["a_pred"] for p in test_preds])
            vt = np.array([p["v_true"] for p in test_preds])
            at = np.array([p["a_true"] for p in test_preds])
            r = rmse_va(vp, ap, vt, at)
            baseline = D18D_BASELINE.get(name)
            if baseline:
                change = (r - baseline) / baseline * 100
                status = "BETTER" if change < 0 else "WORSE"
                if change < 0:
                    improved += 1
                total += 1
                print(f"{name:<20} {r:>12.4f} {baseline:>8.4f} {change:>+7.1f}% {'✅' if change < 0 else '❌':>5}")
            else:
                print(f"{name:<20} {r:>12.4f} {'—':>8} {'—':>8} {'—':>8}")
                total += 1
            all_results[name] = r
        else:
            print(f"{name:<20} {'no gold':>12}")

    print(f"{'-'*85}")
    print(f"Improvement rate: {improved}/{total} ({improved/max(total,1)*100:.0f}%)")

    # Save results
    out_path = ckpt_dir / "eval_all_datasets.json"
    json.dump(all_results, open(out_path, "w"), indent=2)
    print(f"\nResults saved to: {out_path}")


if __name__ == "__main__":
    main()
