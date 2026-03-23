#!/usr/bin/env python3
"""使用本地 Qwen3-8B 模型运行 prompt baseline (zero-shot)。

Usage:
    python scripts/run_local_llm_prompt_baseline.py \
        --config configs/methods/small_llm_qwen3_8b_base_jpn_hotel.yaml \
        --split dev \
        --output outputs/prompt_baselines/jpn_hotel/qwen3_8b_base_dev.jsonl
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dimabsa2026 import load_splits
from src.data.sample_keys import make_sample_key
from src.methods.D7_expl_teacher.va_bins import va_pair_to_coarse_labels
from src.methods.D7_expl_teacher.prompts import get_prompts

VALID_MIN = 1.0
VALID_MAX = 9.0
NEUTRAL_SCORE = 5.0


def try_repair_json(raw: str):
    """尝试修复和解析 JSON 响应。"""
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        pass

    if not raw or not isinstance(raw, str):
        return None

    # 移除 markdown 代码块
    cleaned = re.sub(r"^```(?:json)?\s*\n?", "", raw.strip())
    cleaned = re.sub(r"\n?```\s*$", "", cleaned)

    # 尝试解析清理后的文本
    for candidate in (cleaned, raw):
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            pass

    # 尝试提取 JSON 对象
    match = re.search(r"\{[^{}]*\}", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except (json.JSONDecodeError, TypeError):
            pass

    # 字段级修复
    return _fieldwise_repair(raw)


def _fieldwise_repair(text: str):
    """字段级 JSON 修复。"""
    if not text or not isinstance(text, str):
        return None

    def _extract_num(name: str):
        pat = rf'"{re.escape(name)}"\s*:\s*(?P<val>"[^"]+"|[-+]?\d+(?:\.\d+)?)'
        m = re.search(pat, text, re.DOTALL)
        if not m:
            return None
        val = m.group("val").strip()
        if val.startswith('"') and val.endswith('"'):
            val = val[1:-1].strip()
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    # 提取 explanation
    m_expl = re.search(r'"teacher_explanation"\s*:\s*"', text, re.DOTALL)
    if not m_expl:
        return None
    start = m_expl.end()
    m_anchor = re.search(r'"\s*,\s*"teacher_expl_quality"\s*:', text[start:], re.DOTALL)
    if not m_anchor:
        return None
    end = start + m_anchor.start()
    explanation = text[start:end].strip().replace("\n", " ").replace("\t", " ").replace('\\"', '"').strip()
    if not explanation:
        return None

    teacher_v = _extract_num("teacher_v")
    teacher_a = _extract_num("teacher_a")
    teacher_confidence = _extract_num("teacher_confidence")
    teacher_expl_quality = _extract_num("teacher_expl_quality")

    if None in (teacher_v, teacher_a, teacher_confidence, teacher_expl_quality):
        return None

    return {
        "teacher_v": teacher_v,
        "teacher_a": teacher_a,
        "teacher_confidence": teacher_confidence,
        "teacher_explanation": explanation,
        "teacher_expl_quality": teacher_expl_quality,
    }


def _coerce_float(val, lo: float, hi: float):
    """强制转换为浮点数并限制范围。"""
    if val is None:
        return None
    if isinstance(val, str):
        try:
            val = float(val)
        except (ValueError, TypeError):
            return None
    if not isinstance(val, (int, float)):
        return None
    val = float(val)
    if val != val or val in (float("inf"), float("-inf")):
        return None
    return max(lo, min(hi, val))


def validate_and_normalize(parsed: dict):
    """验证和标准化解析结果。"""
    if not isinstance(parsed, dict):
        return None

    teacher_v = _coerce_float(parsed.get("teacher_v"), VALID_MIN, VALID_MAX)
    teacher_a = _coerce_float(parsed.get("teacher_a"), VALID_MIN, VALID_MAX)
    teacher_confidence = _coerce_float(parsed.get("teacher_confidence"), 0.0, 1.0)
    teacher_expl_quality = _coerce_float(parsed.get("teacher_expl_quality"), 0.0, 1.0)
    teacher_explanation = parsed.get("teacher_explanation", "")

    if None in (teacher_v, teacher_a, teacher_confidence, teacher_expl_quality):
        return None
    if not isinstance(teacher_explanation, str) or not teacher_explanation.strip():
        return None

    return {
        "teacher_v": round(teacher_v, 4),
        "teacher_a": round(teacher_a, 4),
        "teacher_confidence": round(teacher_confidence, 4),
        "teacher_explanation": teacher_explanation.strip(),
        "teacher_expl_quality": round(teacher_expl_quality, 4),
    }


def build_penalty_record(sample, sample_key: str, split_name: str, failure_policy: str, model_name: str):
    """构建解析失败的惩罚记录。"""
    if failure_policy == "reject":
        return None

    if failure_policy == "max_penalty" and sample.get("v") is not None and sample.get("a") is not None:
        teacher_v = VALID_MIN if float(sample["v"]) >= NEUTRAL_SCORE else VALID_MAX
        teacher_a = VALID_MIN if float(sample["a"]) >= NEUTRAL_SCORE else VALID_MAX
    else:
        teacher_v = NEUTRAL_SCORE
        teacher_a = NEUTRAL_SCORE

    bins = va_pair_to_coarse_labels(teacher_v, teacher_a)
    return {
        "sample_key": sample_key,
        "teacher_v": round(float(teacher_v), 4),
        "teacher_a": round(float(teacher_a), 4),
        "teacher_confidence": 0.0,
        "teacher_explanation": "__PARSE_FAILURE_PENALTY__",
        "teacher_expl_quality": 0.0,
        "teacher_prompt_valence_bin": bins["valence_bin"],
        "teacher_prompt_arousal_bin": bins["arousal_bin"],
        "teacher_source_model": model_name,
        "lang": sample.get("lang", ""),
        "split": split_name,
        "parse_failed": 1,
        "parse_failure_policy": failure_policy,
    }


def generate_response(model, tokenizer, system_prompt: str, user_prompt: str,
                     temperature: float = 0.3, max_new_tokens: int = 512):
    """使用本地模型生成响应。"""
    # 构建 chat 格式的输入
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    # 使用 tokenizer 的 chat template
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # Tokenize
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=2048)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )

    # Decode (只返回生成的部分)
    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return response


def process_one(sample, model, tokenizer, system_prompt, user_template, bin_func,
                split_name, model_name, temperature, max_new_tokens, failure_policy):
    """处理单个样本。"""
    sample_key = make_sample_key(
        sample["id"], sample["aspect_index"], sample.get("lang")
    )

    # 构建 user prompt (不使用 gold hints)
    vbin, abin = "unknown", "unknown"
    if sample.get("v") is not None and sample.get("a") is not None:
        bins = bin_func(sample["v"], sample["a"])
        vbin, abin = bins["valence_bin"], bins["arousal_bin"]

    user_prompt = user_template.format(
        text=sample["text"], aspect=sample["aspect"],
        valence_bin=vbin, arousal_bin=abin
    )

    # 生成响应
    try:
        raw_response = generate_response(
            model, tokenizer, system_prompt, user_prompt,
            temperature=temperature, max_new_tokens=max_new_tokens
        )
    except Exception as e:
        print(f"Generation error for {sample_key}: {e}")
        return build_penalty_record(sample, sample_key, split_name, failure_policy, model_name), None

    # 解析响应
    parsed = try_repair_json(raw_response)
    if parsed is not None:
        normalized = validate_and_normalize(parsed)
        if normalized is not None:
            bins = va_pair_to_coarse_labels(
                normalized["teacher_v"], normalized["teacher_a"]
            )
            record = {
                "sample_key": sample_key,
                **normalized,
                "teacher_prompt_valence_bin": bins["valence_bin"],
                "teacher_prompt_arousal_bin": bins["arousal_bin"],
                "teacher_source_model": model_name,
                "lang": sample.get("lang", ""),
                "split": split_name,
            }
            raw_record = {
                "sample_key": sample_key,
                "status": "ok",
                "raw_response": raw_response[:500],
            }
            return record, raw_record

    # 解析失败
    penalty_record = build_penalty_record(sample, sample_key, split_name, failure_policy, model_name)
    raw_record = {
        "sample_key": sample_key,
        "status": "parse_failed",
        "raw_response": raw_response[:500],
    }
    return penalty_record, raw_record


def main():
    parser = argparse.ArgumentParser(description="Run local LLM prompt baseline")
    parser.add_argument("--config", required=True, help="Method config YAML path")
    parser.add_argument("--split", required=True, choices=["dev", "test"], help="Split to evaluate (use 'test' for final comparison)")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--model_name", default="Qwen/Qwen3-8B-Base", help="Model name or path")
    parser.add_argument("--prompt_version", default="v2", choices=["v1", "v2"], help="Prompt version")
    parser.add_argument("--temperature", type=float, default=0.3, help="Generation temperature")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="Max new tokens")
    parser.add_argument("--failure_policy", default="neutral", choices=["reject", "neutral", "max_penalty"])
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size (currently only 1 supported)")
    parser.add_argument("--torch_dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    args = parser.parse_args()

    # 加载配置
    cfg = yaml.safe_load(Path(args.config).read_text())

    # 加载数据
    splits = load_splits(cfg)
    data = splits[args.split]
    print(f"Loaded {len(data)} samples from {args.split} split")

    # 获取 prompt 模板
    lang = cfg.get("lang", "eng")
    system_prompt, user_template, fewshot, bin_func = get_prompts(version=args.prompt_version, lang=lang)

    # 如果有 few-shot，添加到 system prompt
    if fewshot:
        system_prompt = system_prompt + "\n\n" + fewshot

    # 加载模型
    print(f"Loading model: {args.model_name}")
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    torch_dtype = dtype_map[args.torch_dtype]

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch_dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)

    # 确保有 pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()
    print(f"Model loaded on device: {model.device}")

    # 准备输出路径
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = output_path.with_name(output_path.stem + "_raw.jsonl")
    reject_path = output_path.with_name(output_path.stem + "_rejects.jsonl")

    # 清空输出文件
    output_path.write_text("")
    raw_path.write_text("")
    reject_path.write_text("")

    # 处理所有样本
    num_ok = 0
    num_failed = 0
    num_rejected = 0

    for sample in tqdm(data, desc="Processing samples"):
        record, raw_record = process_one(
            sample, model, tokenizer, system_prompt, user_template, bin_func,
            args.split, args.model_name, args.temperature, args.max_new_tokens,
            args.failure_policy
        )

        # 写入结果
        if raw_record:
            with raw_path.open("a") as f:
                f.write(json.dumps(raw_record, ensure_ascii=False) + "\n")

        if record is None:
            num_rejected += 1
            if raw_record:
                with reject_path.open("a") as f:
                    f.write(json.dumps(raw_record, ensure_ascii=False) + "\n")
        else:
            with output_path.open("a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if record.get("parse_failed", 0):
                num_failed += 1
            else:
                num_ok += 1

    # 打印统计
    print(f"\nResults:")
    print(f"  OK: {num_ok}")
    print(f"  Parse failed: {num_failed}")
    print(f"  Rejected: {num_rejected}")
    print(f"  Total: {len(data)}")
    print(f"\nOutput written to: {output_path}")
    print(f"Raw responses: {raw_path}")
    print(f"Rejects: {reject_path}")

    # 写入 summary
    summary = {
        "num_samples": len(data),
        "num_ok": num_ok,
        "num_parse_failed": num_failed,
        "num_rejected": num_rejected,
        "model_name": args.model_name,
        "prompt_version": args.prompt_version,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "failure_policy": args.failure_policy,
    }
    summary_path = output_path.with_name(output_path.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
