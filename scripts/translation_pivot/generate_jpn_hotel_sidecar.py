#!/usr/bin/env python3
"""Generate a minimal translation-pivot sidecar using a local Qwen model.

Default target:
  jpn_hotel train split -> outputs/translation_pivot/jpn_hotel_train_sidecar.jsonl

Example:
  python scripts/translation_pivot/generate_jpn_hotel_sidecar.py \
    --limit 100 \
    --model outputs/cache/hf_models/Qwen__Qwen3-14B
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import torch
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dimabsa2026 import load_splits
from src.data.sample_keys import make_sample_key


DEFAULT_CONFIG = PROJECT_ROOT / "configs/methods/small_llm_qwen3_8b_base_jpn_hotel.yaml"
DEFAULT_MODEL = PROJECT_ROOT / "outputs/cache/hf_models/Qwen__Qwen3-8B-Base"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs/translation_pivot/jpn_hotel_train_sidecar.jsonl"


TRANSLATION_SYSTEM = (
    "You are a precise translation assistant for aspect-based sentiment data. "
    "Translate the source text and aspect term into natural English while preserving tone and intensity. "
    "Return only valid JSON."
)


TRANSLATION_USER = """Translate the following record into English.

Requirements:
1. Preserve sentiment intensity and nuance.
2. Keep aspect_en short and faithful to the original aspect.
3. Return JSON only.

Source language: {lang}
Domain: {domain}
Aspect: {aspect}
Text: {text}

Return exactly:
{{"text_en": "...", "aspect_en": "..."}}
"""


def load_cfg(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def try_parse_translation(raw: str) -> dict | None:
    if not raw:
        return None

    candidates = [raw.strip()]
    cleaned = re.sub(r"^```(?:json)?\s*\n?", "", raw.strip())
    cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    if cleaned not in candidates:
        candidates.append(cleaned)

    brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if brace_match:
        obj = brace_match.group()
        if obj not in candidates:
            candidates.append(obj)

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        text_en = parsed.get("text_en")
        aspect_en = parsed.get("aspect_en")
        if isinstance(text_en, str) and text_en.strip() and isinstance(aspect_en, str) and aspect_en.strip():
            return {
                "text_en": text_en.strip(),
                "aspect_en": aspect_en.strip(),
            }

    # Field-level fallback
    m_text = re.search(r'"text_en"\s*:\s*"(?P<val>.*?)"', cleaned, re.DOTALL)
    m_aspect = re.search(r'"aspect_en"\s*:\s*"(?P<val>.*?)"', cleaned, re.DOTALL)
    if m_text and m_aspect:
        text_en = m_text.group("val").replace('\\"', '"').strip()
        aspect_en = m_aspect.group("val").replace('\\"', '"').strip()
        if text_en and aspect_en:
            return {
                "text_en": text_en,
                "aspect_en": aspect_en,
            }
    return None


def build_prompt(tokenizer, lang: str, domain: str, aspect: str, text: str) -> str:
    user = TRANSLATION_USER.format(lang=lang, domain=domain, aspect=aspect, text=text)
    if getattr(tokenizer, "chat_template", None):
        messages = [
            {"role": "system", "content": TRANSLATION_SYSTEM},
            {"role": "user", "content": user},
        ]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"{TRANSLATION_SYSTEM}\n\n{user}"


def generate_one(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
    device = next(model.parameters()).device
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    gen_ids = out[0][enc["input_ids"].shape[1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True)


def existing_keys(output_path: Path) -> set[str]:
    if not output_path.exists():
        return set()
    keys = set()
    with open(output_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            sample_key = rec.get("sample_key")
            if sample_key:
                keys.add(sample_key)
    return keys


def resolve_dtype(name: str):
    mapping = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    return mapping[name]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--split", default="train", choices=["train", "dev", "test"])
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-failed", action="store_true", help="Skip records that fail parsing instead of copying source text.")
    args = parser.parse_args()

    cfg = load_cfg(Path(args.config))
    split_name = args.split
    split_data = load_splits(cfg)[split_name]
    if args.limit and args.limit > 0:
        split_data = split_data[:args.limit]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    done_keys = existing_keys(output_path) if args.resume else set()

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=resolve_dtype(args.dtype),
        device_map="auto",
    )
    model.eval()

    n_ok = 0
    n_skip = 0
    t0 = time.time()
    with open(output_path, "a", encoding="utf-8") as fout:
        for sample in tqdm(split_data, desc=f"translate-{split_name}"):
            sample_key = make_sample_key(sample["id"], sample["aspect_index"], sample.get("lang"))
            if sample_key in done_keys:
                continue

            lang = (sample.get("lang") or "").strip()
            if lang == "eng":
                rec = {
                    "sample_key": sample_key,
                    "id": sample["id"],
                    "aspect_index": sample["aspect_index"],
                    "lang": lang,
                    "text_en": sample["text"],
                    "aspect_en": sample["aspect"],
                    "mt_conf": 1.0,
                    "split": split_name,
                    "translation_model": str(args.model),
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_ok += 1
                continue

            prompt = build_prompt(
                tokenizer=tokenizer,
                lang=lang or "unknown",
                domain=sample.get("domain", "unknown"),
                aspect=sample["aspect"],
                text=sample["text"],
            )
            raw = generate_one(model, tokenizer, prompt, max_new_tokens=args.max_new_tokens)
            parsed = try_parse_translation(raw)

            if parsed is None:
                if args.skip_failed:
                    n_skip += 1
                    continue
                parsed = {
                    "text_en": sample["text"],
                    "aspect_en": sample["aspect"],
                }
                mt_conf = 0.0
            else:
                mt_conf = 1.0

            rec = {
                "sample_key": sample_key,
                "id": sample["id"],
                "aspect_index": sample["aspect_index"],
                "lang": lang,
                "text_en": parsed["text_en"],
                "aspect_en": parsed["aspect_en"],
                "mt_conf": mt_conf,
                "split": split_name,
                "translation_model": str(args.model),
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_ok += 1

    dt = time.time() - t0
    print(
        json.dumps(
            {
                "output": str(output_path),
                "split": split_name,
                "num_written": n_ok,
                "num_skipped_failed": n_skip,
                "elapsed_sec": round(dt, 2),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
