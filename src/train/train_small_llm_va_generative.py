"""Generative SFT for VA prediction with outputs like ``[6.33#5.12]``."""
from __future__ import annotations

from functools import partial
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

from src.data.dimabsa2026 import expand_to_aspect_level, load_samples, load_splits
from src.eval.generative_va import format_va_bracket, parse_generated_va
from src.eval.metrics_va import pcc_a, pcc_v, rmse_a, rmse_v, rmse_va
from src.eval.writer_va import write_predictions
from src.models.small_llm_causal import build_small_llm_causal, freeze_small_llm_causal_layers
from src.utils.device import setup_device
from src.utils.io import make_run_dir, save_config, save_metrics
from src.utils.logging import add_file_handler, get_logger
from src.utils.seed import set_cuda_seed, set_seed

logger = get_logger(__name__)


DEFAULT_GENERATIVE_PROMPT = (
    "Instruction: Predict the valence and arousal of the identified aspect in the sentence "
    "on a scale from 1 to 9.\n"
    "Return only one bracketed pair in the format [valence#arousal].\n\n"
    "Text: {text}\n\n"
    "Aspect Term: {aspect}\n\n"
    "Answer:"
)


DEFAULT_CHAT_SYSTEM_PROMPT = (
    "Instruction: Output one pair [valence#arousal] for the sentiment toward the target aspect in the text. "
    "Both values must be real numbers on a 1 to 9 scale. "
    "Valence: 1 = most negative, 9 = most positive. "
    "Arousal: 1 = calm or low intensity, 9 = excited or high intensity. "
    "Return only [valence#arousal]."
)


DEFAULT_CHAT_USER_PROMPT = "Text: {text}\nAspect Term: {aspect}"


def _format_prompt_fields(sample: dict, template: str) -> str:
    return template.format(
        id=sample.get("id", ""),
        aspect=sample["aspect"],
        text=sample["text"],
        opinion=sample.get("opinion") or "",
        category=sample.get("category") or "",
        track=sample.get("track") or "",
        lang=sample.get("lang") or "",
        domain=sample.get("domain") or "",
    )


def _render_chat_prompt(sample: dict, tokenizer, gen_cfg: dict) -> str:
    system_prompt = _format_prompt_fields(
        sample,
        gen_cfg.get("system_prompt", DEFAULT_CHAT_SYSTEM_PROMPT),
    )
    user_prompt = _format_prompt_fields(
        sample,
        gen_cfg.get("user_prompt_template", DEFAULT_CHAT_USER_PROMPT),
    )
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    return (
        "<|im_start|>system\n"
        f"{system_prompt}<|im_end|>\n"
        "<|im_start|>user\n"
        f"{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def _render_prompt(sample: dict, tokenizer, gen_cfg: dict) -> str:
    if gen_cfg.get("prompt_mode", "plain") == "chat":
        return _render_chat_prompt(sample, tokenizer, gen_cfg)
    return _format_prompt_fields(sample, gen_cfg.get("prompt_template", DEFAULT_GENERATIVE_PROMPT))


def _limit_split(data: list[dict], cfg: dict, split: str) -> list[dict]:
    limit = cfg.get(f"limit_{split}_samples")
    if limit is None:
        return data
    limit = int(limit)
    if limit <= 0:
        return []
    return data[:limit]


def _merge_auxiliary_data(cfg: dict, train_data: list[dict]) -> list[dict]:
    aux_cfg = cfg.get("auxiliary_data", {})
    merged = list(train_data)
    if not aux_cfg.get("enabled", False):
        return merged

    n_before = len(merged)
    aux_counts: dict[str, int] = {}
    for src_cfg in aux_cfg.get("sources", []):
        aux_load_cfg = {
            "data_dir": src_cfg["data_dir"],
            "train_file": src_cfg.get("train_file", "train.jsonl"),
            "track": src_cfg.get("track", "A"),
            "lang": src_cfg.get("lang", "unknown"),
            "domain": src_cfg.get("domain", "unknown"),
        }
        aux_key = f"{aux_load_cfg['lang']}_{aux_load_cfg['domain']}"
        aux_samples = expand_to_aspect_level(load_samples(aux_load_cfg, "train"))
        aux_counts[aux_key] = len(aux_samples)
        for sample in aux_samples:
            sample["_is_auxiliary"] = True
            sample["_aux_source"] = aux_key
        merged.extend(aux_samples)

    logger.info("Auxiliary data: %s -> %s aspect-level samples", n_before, len(merged))
    if aux_counts:
        logger.info("Auxiliary sources: %s", aux_counts)
    return merged


class GenerativeVATrainDataset(Dataset):
    def __init__(
        self,
        samples: list[dict],
        tokenizer,
        max_len: int,
        generative_cfg: dict,
        add_eos_token: bool = True,
    ):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.generative_cfg = generative_cfg
        self.add_eos_token = add_eos_token
        self._cache: dict[int, dict] = {}

    def __len__(self):
        return len(self.samples)

    def _encode(self, idx: int):
        if idx in self._cache:
            return self._cache[idx]

        sample = self.samples[idx]
        prompt = _render_prompt(sample, self.tokenizer, self.generative_cfg)
        target = format_va_bracket(
            sample["v"],
            sample["a"],
            decimal_places=int(self.generative_cfg.get("decimal_places", 2)),
        )

        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        target_ids = self.tokenizer(target, add_special_tokens=False)["input_ids"]
        eos_ids = [self.tokenizer.eos_token_id] if self.add_eos_token and self.tokenizer.eos_token_id is not None else []
        loss_scope = self.generative_cfg.get("loss_scope", "answer_only")

        max_prompt_len = max(self.max_len - len(target_ids) - len(eos_ids), 0)
        if len(prompt_ids) > max_prompt_len:
            prompt_ids = prompt_ids[-max_prompt_len:]

        input_ids = prompt_ids + target_ids + eos_ids
        if loss_scope == "full_sequence":
            labels = list(input_ids)
        elif loss_scope == "answer_only":
            labels = ([-100] * len(prompt_ids)) + target_ids + eos_ids
        else:
            raise ValueError(f"Unsupported generative.loss_scope={loss_scope!r}")
        attention_mask = [1] * len(input_ids)

        item = {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "idx": idx,
        }
        self._cache[idx] = item
        return item

    def __getitem__(self, idx):
        return self._encode(idx)


def _collate_train(batch: list[dict], pad_token_id: int) -> dict:
    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids = []
    attention_mask = []
    labels = []
    indices = []
    for item in batch:
        pad = max_len - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_token_id] * pad)
        attention_mask.append(item["attention_mask"] + [0] * pad)
        labels.append(item["labels"] + [-100] * pad)
        indices.append(item["idx"])
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "idx": indices,
    }


def _build_scheduler(cfg: dict, optimizer, total_steps: int):
    if total_steps <= 0:
        return None
    warmup_ratio = float(cfg.get("warmup_ratio", 0.1))
    warmup_steps = int(total_steps * warmup_ratio)
    name = cfg.get("scheduler", "cosine")
    if name == "linear":
        return get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    if name in {"cosine", "cos"}:
        return get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    return None


def _save_checkpoint(
    model,
    run_dir: Path,
    epoch: int,
    metrics: dict,
    cfg: dict,
    ckpt_name: str = "checkpoint.pt",
):
    payload = {
        "epoch": epoch,
        "metrics": metrics,
        "checkpoint_type": "causal_lm_peft" if hasattr(model, "peft_config") else "causal_lm_full",
        "cfg_tag": cfg.get("tag", "small_llm_va_generative"),
    }
    if hasattr(model, "peft_config"):
        from peft import get_peft_model_state_dict

        payload["model_peft"] = get_peft_model_state_dict(model)
    else:
        payload["model"] = model.state_dict()
    torch.save(payload, run_dir / ckpt_name)


def _load_checkpoint(model, ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    report = {
        "ckpt_path": str(ckpt_path),
        "checkpoint_type": ckpt.get("checkpoint_type", "unknown"),
    }
    if "model_peft" in ckpt:
        from peft import set_peft_model_state_dict

        status = set_peft_model_state_dict(model, ckpt["model_peft"], adapter_name="default")
        report["loaded_peft_keys"] = len(ckpt["model_peft"])
        report["load_status"] = str(status)
        return ckpt, report

    status = model.load_state_dict(ckpt.get("model", {}), strict=False)
    report["missing_keys"] = list(getattr(status, "missing_keys", []))
    report["unexpected_keys"] = list(getattr(status, "unexpected_keys", []))
    return ckpt, report


def _evaluate_dev_loss(model, loader, device, amp_enabled: bool, amp_dtype):
    model.eval()
    total_loss = 0.0
    total_batches = 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    use_cache=False,
                    return_dict=True,
                )
            total_loss += float(outputs.loss.item())
            total_batches += 1
    return total_loss / max(total_batches, 1)


def _write_rows(rows: list[dict], out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _generation_summary(rows: list[dict], failure_policy: str) -> dict:
    parse_failed = sum(1 for row in rows if row.get("parse_failed"))
    return {
        "num_samples": len(rows),
        "num_ok": len(rows) - parse_failed,
        "num_parse_failed": parse_failed,
        "failure_policy": failure_policy,
    }


def _compute_eval_metrics(rows: list[dict]) -> dict:
    if not rows:
        return {
            "coverage": 0.0,
            "num_joined": 0,
            "num_parse_failed_rows": 0,
            "unparsable_rate": 1.0,
        }

    vp = np.array([row["v_pred"] for row in rows], dtype=np.float64)
    ap = np.array([row["a_pred"] for row in rows], dtype=np.float64)
    vt = np.array([row["v_true"] for row in rows], dtype=np.float64)
    at = np.array([row["a_true"] for row in rows], dtype=np.float64)
    parse_failed = int(sum(1 for row in rows if row.get("parse_failed")))
    pccv = pcc_v(vp, vt)
    pcca = pcc_a(ap, at)
    return {
        "coverage": 1.0,
        "num_joined": len(rows),
        "rmse_v": float(rmse_v(vp, vt)),
        "rmse_a": float(rmse_a(ap, at)),
        "rmse_va": float(rmse_va(vp, ap, vt, at)),
        "pcc_v": float(pccv),
        "pcc_a": float(pcca),
        "pcc_macro": float((pccv + pcca) / 2.0),
        "pred_mean_v": float(np.mean(vp)),
        "pred_std_v": float(np.std(vp)),
        "true_mean_v": float(np.mean(vt)),
        "true_std_v": float(np.std(vt)),
        "pred_mean_a": float(np.mean(ap)),
        "pred_std_a": float(np.std(ap)),
        "true_mean_a": float(np.mean(at)),
        "true_std_a": float(np.std(at)),
        "std_gap_v": float(abs(np.std(vp) - np.std(vt))),
        "std_gap_a": float(abs(np.std(ap) - np.std(at))),
        "num_parse_failed_rows": parse_failed,
        "unparsable_rate": float(parse_failed / max(len(rows), 1)),
    }


def _predict_generative(model, tokenizer, data: list[dict], device, cfg: dict) -> list[dict]:
    model.eval()
    gen_cfg = cfg.get("generative", {})
    max_len = int(cfg.get("max_len", 256))
    batch_size = int(cfg.get("eval_batch_size", cfg.get("batch_size", 1)))
    max_new_tokens = int(gen_cfg.get("max_new_tokens", 12))
    do_sample = bool(gen_cfg.get("do_sample", False))
    temperature = float(gen_cfg.get("temperature", 0.0))
    num_beams = int(gen_cfg.get("num_beams", 1))
    failure_policy = gen_cfg.get("failure_policy", "neutral")
    if failure_policy != "neutral":
        raise ValueError("Only failure_policy='neutral' is supported in the current generative pipeline")
    neutral_score = float(gen_cfg.get("neutral_score", 5.0))
    valid_min = float(gen_cfg.get("valid_min", 1.0))
    valid_max = float(gen_cfg.get("valid_max", 9.0))

    rows: list[dict] = []
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    prev_use_cache = getattr(model.config, "use_cache", None)
    if prev_use_cache is not None:
        model.config.use_cache = True

    with torch.no_grad():
        for start in range(0, len(data), batch_size):
            batch = data[start:start + batch_size]
            prompts = [_render_prompt(sample, tokenizer, gen_cfg) for sample in batch]
            enc = tokenizer(
                prompts,
                padding=True,
                truncation=True,
                max_length=max_len,
                add_special_tokens=False,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            generate_kwargs = {
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "num_beams": num_beams,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
            if do_sample:
                generate_kwargs["temperature"] = temperature
            outputs = model.generate(**generate_kwargs)
            new_tokens = outputs[:, enc["input_ids"].shape[1]:]
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            for sample, raw_text in zip(batch, decoded):
                parsed = parse_generated_va(raw_text, valid_min=valid_min, valid_max=valid_max)
                parse_failed = 0
                if parsed is None:
                    parse_failed = 1
                    pred_v = neutral_score
                    pred_a = neutral_score
                    matched_text = None
                else:
                    pred_v = parsed["v"]
                    pred_a = parsed["a"]
                    matched_text = parsed["matched_text"]

                rows.append({
                    "id": sample["id"],
                    "aspect": sample["aspect"],
                    "aspect_index": sample["aspect_index"],
                    "sample_aspects": sample["sample_aspects"],
                    "v_pred": float(pred_v),
                    "a_pred": float(pred_a),
                    "v_true": sample.get("v"),
                    "a_true": sample.get("a"),
                    "raw_generation": raw_text,
                    "matched_text": matched_text,
                    "parse_failed": parse_failed,
                })

    tokenizer.padding_side = old_padding_side
    if prev_use_cache is not None:
        model.config.use_cache = prev_use_cache
    return rows


def train_small_llm_va_generative(cfg: dict) -> dict:
    seed = cfg.get("seed", 42)
    set_seed(seed)
    device = setup_device(cfg.get("device", "auto"))
    if device.type == "cuda":
        set_cuda_seed(seed)
    run_dir = make_run_dir(tag=cfg.get("tag", "small_llm_va_generative"), seed=seed)
    save_config(cfg, run_dir)
    add_file_handler(logger, run_dir / "stdout.log")

    splits = load_splits(cfg)
    train_data = _limit_split(splits["train"], cfg, "train")
    train_data = _merge_auxiliary_data(cfg, train_data)
    dev_data = _limit_split(splits["dev"], cfg, "dev")
    test_data = _limit_split(splits["test"], cfg, "test")
    if not train_data:
        logger.error("No training data found")
        return {"run_dir": str(run_dir)}

    gen_cfg = cfg.get("generative", {})
    add_eos_token = bool(gen_cfg.get("add_eos_token", True))
    max_len = int(cfg.get("max_len", 256))

    model, tokenizer = build_small_llm_causal(cfg, device=device)
    if not getattr(model, "_proposal_kbit_training", False):
        model.to(device)
    freeze_small_llm_causal_layers(model, int(cfg.get("freeze_until", 0)))

    train_dataset = GenerativeVATrainDataset(
        train_data,
        tokenizer=tokenizer,
        max_len=max_len,
        generative_cfg=gen_cfg,
        add_eos_token=add_eos_token,
    )
    dev_dataset = GenerativeVATrainDataset(
        dev_data,
        tokenizer=tokenizer,
        max_len=max_len,
        generative_cfg=gen_cfg,
        add_eos_token=add_eos_token,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=int(cfg.get("batch_size", 1)),
        shuffle=True,
        num_workers=max(int(cfg.get("dataloader_num_workers", 0)), 0),
        collate_fn=partial(_collate_train, pad_token_id=tokenizer.pad_token_id),
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=int(cfg.get("eval_batch_size", cfg.get("batch_size", 1))),
        shuffle=False,
        num_workers=max(int(cfg.get("dataloader_num_workers", 0)), 0),
        collate_fn=partial(_collate_train, pad_token_id=tokenizer.pad_token_id),
    )

    params = [p for p in model.parameters() if p.requires_grad]
    opt_cfg = cfg.get("optimizer", {})
    optimizer = torch.optim.AdamW(
        params,
        lr=float(cfg.get("lr", 2e-5)),
        weight_decay=float(cfg.get("weight_decay", 0.01)),
        betas=tuple(opt_cfg.get("betas", [0.9, 0.999])),
    )
    grad_accum = max(int(cfg.get("grad_accum", 1)), 1)
    n_epochs = int(cfg.get("n_epochs", 3))
    total_updates = math.ceil(len(train_loader) / grad_accum) * max(n_epochs, 1)
    scheduler = _build_scheduler(cfg, optimizer, total_updates)

    amp_enabled = bool(cfg.get("amp", device.type == "cuda")) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if cfg.get("amp_dtype", "bf16") == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)

    metrics = {
        "run_dir": str(run_dir),
        "num_train_samples": len(train_data),
        "num_dev_samples": len(dev_data),
        "num_test_samples": len(test_data),
    }
    best_dev_loss = None
    best_epoch = -1

    for epoch in range(n_epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        total_batches = 0
        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    use_cache=False,
                    return_dict=True,
                )
                loss = outputs.loss / grad_accum

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if step % grad_accum == 0 or step == len(train_loader):
                if float(cfg.get("grad_clip", 0.0)) > 0:
                    if scaler.is_enabled():
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(params, float(cfg.get("grad_clip", 1.0)))
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            total_loss += float(loss.item()) * grad_accum
            total_batches += 1

        train_loss = total_loss / max(total_batches, 1)
        dev_loss = _evaluate_dev_loss(model, dev_loader, device, amp_enabled, amp_dtype)
        metrics[f"epoch_{epoch}_train_loss"] = train_loss
        metrics[f"epoch_{epoch}_dev_loss"] = dev_loss
        logger.info(
            "Epoch %s/%s finished: train_loss=%.6f dev_loss=%.6f",
            epoch + 1, n_epochs, train_loss, dev_loss,
        )

        if best_dev_loss is None or dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            best_epoch = epoch
            _save_checkpoint(model, run_dir, epoch, metrics, cfg)
            logger.info("New best dev loss %.6f at epoch %s", dev_loss, epoch)

    metrics["best_epoch"] = best_epoch
    metrics["best_dev_loss"] = best_dev_loss

    # Always preserve the final-epoch weights in addition to the best-dev checkpoint.
    last_epoch = max(n_epochs - 1, 0)
    _save_checkpoint(model, run_dir, last_epoch, metrics, cfg, ckpt_name="checkpoint_last.pt")
    metrics["last_checkpoint"] = str(run_dir / "checkpoint_last.pt")
    logger.info("Saved final epoch checkpoint: %s", run_dir / "checkpoint_last.pt")

    ckpt_path = run_dir / "checkpoint_last.pt"
    if ckpt_path.exists():
        _, load_report = _load_checkpoint(model, ckpt_path)
        metrics["final_checkpoint_load_report"] = load_report
        logger.info("Reloaded last checkpoint for final generation eval: %s", load_report)

    dev_rows = _predict_generative(model, tokenizer, dev_data, device, cfg)
    write_predictions(dev_rows, run_dir / "predictions_dev.jsonl")
    _write_rows(dev_rows, run_dir / "generations_dev.jsonl")
    dev_summary = _generation_summary(dev_rows, gen_cfg.get("failure_policy", "neutral"))
    metrics["generation_summary_dev"] = dev_summary
    for key, value in _compute_eval_metrics(dev_rows).items():
        metrics[key] = value

    if cfg.get("run_test", False) and test_data:
        test_rows = _predict_generative(model, tokenizer, test_data, device, cfg)
        write_predictions(test_rows, run_dir / "predictions_test.jsonl")
        _write_rows(test_rows, run_dir / "generations_test.jsonl")
        metrics["generation_summary_test"] = _generation_summary(test_rows, gen_cfg.get("failure_policy", "neutral"))
        for key, value in _compute_eval_metrics(test_rows).items():
            metrics[f"test_{key}"] = value
        if (run_dir / "predictions_test.jsonl").exists():
            (run_dir / "predictions.jsonl").write_text((run_dir / "predictions_test.jsonl").read_text())
    elif (run_dir / "predictions_dev.jsonl").exists():
        (run_dir / "predictions.jsonl").write_text((run_dir / "predictions_dev.jsonl").read_text())

    save_metrics(metrics, run_dir)
    logger.info("Metrics: %s", metrics)
    return metrics
