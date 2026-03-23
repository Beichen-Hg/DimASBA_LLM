#!/usr/bin/env python3
"""W5: Standalone script for distributional VA prediction.

Test distributional prediction without modifying main training code.
"""
import sys
import yaml
import torch
import torch.nn as nn
from pathlib import Path
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dimabsa2026 import load_splits
from src.models.distributional_va import DistributionalVAHead, distributional_va_loss
from src.models.small_llm_regressor import build_small_llm_regressor


def train_distributional(cfg):
    """Train with distributional VA prediction."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load main data
    print("Loading main data...")
    splits = load_splits(cfg)
    train_samples = splits["train"]
    dev_samples = splits["dev"]

    print(f"Main train: {len(train_samples)} samples")

    # Load auxiliary data if enabled
    aux_cfg = cfg.get("auxiliary_data", {})
    if aux_cfg.get("enabled", False):
        print("Loading auxiliary data...")
        for aux_src in aux_cfg.get("sources", []):
            aux_train_cfg = {
                "data_dir": aux_src["data_dir"],
                "train_file": aux_src["train_file"],
            }
            aux_splits = load_splits(aux_train_cfg)
            aux_train = aux_splits["train"]
            print(f"  + {aux_src.get('lang', 'unk')}_{aux_src.get('domain', 'unk')}: {len(aux_train)} samples")
            train_samples.extend(aux_train)

    print(f"Total train: {len(train_samples)} samples")
    print(f"Dev: {len(dev_samples)} samples")

    # Build model
    print("Building model...")
    model, tokenizer, hidden_dim = build_small_llm_regressor(cfg)
    model = model.to(device)

    # Replace head with distributional head (match model dtype)
    model_dtype = next(model.parameters()).dtype
    dist_head = DistributionalVAHead(hidden_dim, dropout=0.1).to(device).to(model_dtype)
    model.head = dist_head

    # Load pretrained weights (backbone only)
    if "pretrain_from" in cfg:
        ckpt_path = Path(cfg["pretrain_from"]) / "checkpoint.pt"
        if ckpt_path.exists():
            print(f"Loading checkpoint from {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location=device)
            # Load backbone only
            if "backbone_peft" in ckpt:
                from peft import set_peft_model_state_dict
                set_peft_model_state_dict(model.backbone, ckpt["backbone_peft"])
                print("Loaded PEFT weights")

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("lr", 2e-5)),
        weight_decay=float(cfg.get("weight_decay", 0.01))
    )

    # Training loop
    n_epochs = cfg.get("n_epochs", 3)
    label_smoothing_std = cfg.get("distributional_va", {}).get("label_smoothing_std", 0.3)

    print(f"\nTraining for {n_epochs} epochs...")
    print(f"Label smoothing std: {label_smoothing_std}")

    for epoch in range(n_epochs):
        model.train()
        total_loss = 0.0

        for sample in tqdm(train_samples, desc=f"Epoch {epoch+1}/{n_epochs}"):
            # Prepare input
            text = f"{sample['aspect']} : {sample['text']}"
            inputs = tokenizer(
                text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            ).to(device)

            # Forward
            features = model.encode(inputs["input_ids"], inputs["attention_mask"])
            pred_mean, pred_logvar = model.head(features)

            # Target
            target = torch.tensor([[sample["v"], sample["a"]]], device=device)

            # Loss
            loss = distributional_va_loss(
                pred_mean, pred_logvar, target,
                label_smoothing_std=label_smoothing_std
            )

            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_samples)
        print(f"Epoch {epoch+1} - Train loss: {avg_loss:.4f}")

        # Eval on dev
        model.eval()
        dev_preds = []
        dev_targets = []

        with torch.no_grad():
            for sample in dev_samples:
                text = f"{sample['aspect']} : {sample['text']}"
                inputs = tokenizer(
                    text,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512
                ).to(device)

                features = model.encode(inputs["input_ids"], inputs["attention_mask"])
                pred_mean, _ = model.head(features)

                dev_preds.append(pred_mean[0].cpu())
                dev_targets.append(torch.tensor([sample["v"], sample["a"]]))

        dev_preds = torch.stack(dev_preds)
        dev_targets = torch.stack(dev_targets)

        # Compute RMSE
        rmse_va = torch.sqrt(((dev_preds - dev_targets) ** 2).sum(dim=1).mean())
        print(f"Epoch {epoch+1} - Dev RMSE_VA: {rmse_va:.4f}")

    print("\nTraining complete!")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python w5_distributional_train.py <config.yaml>")
        sys.exit(1)

    config_path = sys.argv[1]
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    train_distributional(cfg)
