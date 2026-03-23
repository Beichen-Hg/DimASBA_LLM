"""Training loop for DimABSA2026 Subtask 2 (DimASTE): aspect-opinion-VA triplet."""
import torch
import numpy as np
from pathlib import Path
from src.utils.seed import set_seed
from src.utils.io import make_run_dir, save_config, save_metrics
from src.utils.logging import get_logger, add_file_handler
from src.utils.device import setup_device
from src.models.encoder import build_encoder
from src.models.heads import VARegressionHead
from src.models.losses import va_loss
from src.data.dimabsa2026 import load_splits
from src.data.datamodule import build_dimasr_dataloader
from src.eval.metrics_va import rmse_v, rmse_a, rmse_va
from src.eval.writer_va import write_predictions

logger = get_logger(__name__)


def _filter_null(data: list[dict]) -> list[dict]:
    """Remove entries with NULL aspect or opinion."""
    return [d for d in data if d["aspect"] != "NULL" and d.get("opinion") not in (None, "NULL")]


def train_dimaste(cfg: dict) -> dict:
    seed = cfg.get("seed", 42)
    set_seed(seed)
    device = setup_device(cfg.get("device", "auto"))
    run_dir = make_run_dir(tag=cfg.get("tag", "dimaste"))
    save_config(cfg, run_dir)
    add_file_handler(logger, run_dir / "stdout.log")

    task = cfg.get("subtask", 2)
    splits = load_splits(cfg)
    train_data = _filter_null(splits["train"])
    dev_data = _filter_null(splits["dev"])
    test_data = _filter_null(splits["test"])

    logger.info(f"After NULL filter: train={len(train_data)}, dev={len(dev_data)}, test={len(test_data)}")

    if not train_data:
        logger.error("No training data after filtering")
        return {"run_dir": str(run_dir)}

    encoder, tokenizer, hidden = build_encoder(cfg)
    encoder = encoder.to(device)
    va_head = VARegressionHead(hidden).to(device)

    params = list(encoder.parameters()) + list(va_head.parameters())
    optimizer = torch.optim.Adam(params, lr=cfg.get("lr", 2e-5))

    input_fmt = cfg.get("input_format", "asp_opi_sep_text")
    max_len = cfg.get("max_len", 128)
    bs = cfg.get("batch_size", 16)
    loss_mode = cfg.get("loss", "mse")

    train_loader = build_dimasr_dataloader(
        train_data, tokenizer, batch_size=bs, shuffle=True,
        max_len=max_len, input_format=input_fmt)

    n_epochs = cfg.get("n_epochs", 5)
    for epoch in range(n_epochs):
        encoder.train(); va_head.train()
        total_loss, n_batches = 0.0, 0
        for batch in train_loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            if "va" not in batch:
                continue
            target = batch["va"].to(device)
            pred = va_head(encoder(ids, mask))
            loss = va_loss(pred, target, mode=loss_mode)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        logger.info(f"Epoch {epoch+1}/{n_epochs} loss={total_loss / max(n_batches, 1):.4f}")

    # Evaluate
    metrics = {"run_dir": str(run_dir)}
    for split_name, data in [("dev", dev_data), ("test", test_data)]:
        if not data:
            continue
        preds = _predict(encoder, va_head, data, tokenizer, device, cfg)
        write_predictions(preds, run_dir / f"predictions_{split_name}.jsonl")

        has_gold = all(p.get("v_true") is not None for p in preds)
        if has_gold:
            pfx = f"{split_name}_" if split_name != "dev" else ""
            vp = np.array([p["v_pred"] for p in preds])
            ap = np.array([p["a_pred"] for p in preds])
            vt = np.array([p["v_true"] for p in preds])
            at = np.array([p["a_true"] for p in preds])
            metrics[f"{pfx}rmse_va"] = rmse_va(vp, ap, vt, at)

    # Copy main predictions
    for src in ["predictions_test.jsonl", "predictions_dev.jsonl"]:
        p = run_dir / src
        if p.exists():
            import shutil
            shutil.copy(p, run_dir / "predictions.jsonl")
            break

    save_metrics(metrics, run_dir)
    logger.info(f"Metrics: {metrics}")
    return metrics


def _predict(encoder, va_head, data, tokenizer, device, cfg):
    encoder.eval(); va_head.eval()
    loader = build_dimasr_dataloader(
        data, tokenizer, batch_size=cfg.get("batch_size", 16), shuffle=False,
        max_len=cfg.get("max_len", 128), input_format=cfg.get("input_format", "asp_opi_sep_text"))
    preds = []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            va = va_head.predict(encoder(ids, mask)).cpu()
            for i, idx in enumerate(batch["idx"]):
                s = data[idx]
                p = {
                    "id": s["id"], "aspect": s["aspect"], "opinion": s.get("opinion", ""),
                    "aspect_index": s["aspect_index"], "category": s.get("category", ""),
                    "v_pred": va[i, 0].item(), "a_pred": va[i, 1].item(),
                }
                if s.get("v") is not None:
                    p["v_true"] = s["v"]
                    p["a_true"] = s["a"]
                preds.append(p)
    return preds
