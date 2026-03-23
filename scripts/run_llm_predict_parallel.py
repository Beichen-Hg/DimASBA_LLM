#!/usr/bin/env python3
"""并发版 LLM VA 预测脚本，复用 generate_d7_teacher_artifact 的 prompt/parse 逻辑。

Usage:
    python scripts/run_llm_predict_parallel.py --split dev --workers 8
    python scripts/run_llm_predict_parallel.py --split test --workers 8 --resume
"""
import argparse
import json
import re
import sys
import time
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dimabsa2026 import load_splits
from src.data.sample_keys import candidate_sample_keys, make_sample_key
from src.methods.D7_expl_teacher.va_bins import va_pair_to_coarse_labels
from src.methods.D7_expl_teacher.prompts import get_prompts

# DashScope defaults
API_KEY = "sk-sp-774fb3d7d4f54379ad5fbe19dadf9c90"
BASE_URL = "https://coding.dashscope.aliyuncs.com/v1"
DEFAULT_MODEL = "qwen3.5-plus"
DEFAULT_CONFIG = str(PROJECT_ROOT / "configs/methods/d9c_synth_zho.yaml")

# Thread-safe file writer
_write_lock = threading.Lock()

VALID_MIN = 1.0
VALID_MAX = 9.0
NEUTRAL_SCORE = 5.0


def _fieldwise_repair(text: str):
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

    m_expl = re.search(r'"teacher_explanation"\s*:\s*"', text, re.DOTALL)
    if not m_expl:
        return None
    start = m_expl.end()
    m_anchor = re.search(r'"\s*,\s*"teacher_expl_quality"\s*:', text[start:], re.DOTALL)
    if not m_anchor:
        return None
    end = start + m_anchor.start()
    explanation = text[start:end].strip().replace("\n", " ").replace("\t", " ").replace('\"', '"').strip()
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


def try_repair_json(raw: str):
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        pass
    if not raw or not isinstance(raw, str):
        return None
    cleaned = re.sub(r"^```(?:json)?\s*\n?", "", raw.strip())
    cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    for candidate in (cleaned, raw):
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            pass
    match = re.search(r"\{[^{}]*\}", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except (json.JSONDecodeError, TypeError):
            pass
    fixed = re.sub(r",\s*([}\]])", r"\1", cleaned)
    for candidate in (fixed, cleaned, raw):
        repaired = _fieldwise_repair(candidate)
        if repaired is not None:
            return repaired
    return None


def _coerce_float(val, lo: float, hi: float):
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

def append_jsonl(path, obj):
    with _write_lock:
        with open(path, "a") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def make_client(api_key: str, base_url: str):
    """Create per-thread OpenAI client."""
    import openai
    return openai.OpenAI(api_key=api_key, base_url=base_url, timeout=60.0)


def call_llm(client, model_name: str, system, user, temperature=0.3, max_tokens=512):
    resp = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""


def process_one(sample, system_prompt, user_template, bin_func,
                split_name, out_path, raw_path, rej_path,
                failure_policy, api_key, base_url, model_name,
                temperature, max_tokens):
    """Process a single sample with retries. Thread-safe."""
    client = make_client(api_key=api_key, base_url=base_url)
    sample_key = make_sample_key(
        sample["id"], sample["aspect_index"], sample.get("lang")
    )

    # Build user prompt (no gold hints for dev/test)
    vbin, abin = "unknown", "unknown"
    if sample.get("v") is not None and sample.get("a") is not None:
        bins = bin_func(sample["v"], sample["a"])
        vbin, abin = bins["valence_bin"], bins["arousal_bin"]
    user_prompt = user_template.format(
        text=sample["text"], aspect=sample["aspect"],
        valence_bin=vbin, arousal_bin=abin)

    raw_response = ""
    for attempt in range(3):
        try:
            raw_response = call_llm(client, model_name, system_prompt, user_prompt, temperature=temperature, max_tokens=max_tokens)
        except Exception as e:
            if attempt < 2:
                time.sleep(1.0 * (2 ** attempt))
            continue

        parsed = try_repair_json(raw_response)
        if parsed is not None:
            normalized = validate_and_normalize(parsed)
            if normalized is not None:
                bins = va_pair_to_coarse_labels(
                    normalized["teacher_v"], normalized["teacher_a"])
                record = {
                    "sample_key": sample_key,
                    **normalized,
                    "teacher_prompt_valence_bin": bins["valence_bin"],
                    "teacher_prompt_arousal_bin": bins["arousal_bin"],
                    "teacher_source_model": model_name,
                    "lang": sample.get("lang", ""),
                    "split": split_name,
                }
                append_jsonl(out_path, record)
                append_jsonl(raw_path, {
                    "sample_key": sample_key, "status": "ok",
                    "raw_response": raw_response[:500], "attempts": attempt+1})
                return "ok"
        if attempt < 2:
            time.sleep(1.0 * (2 ** attempt))

    penalty_record = build_penalty_record(sample, sample_key, split_name, failure_policy, model_name)
    if penalty_record is not None:
        append_jsonl(out_path, penalty_record)
        append_jsonl(raw_path, {
            "sample_key": sample_key,
            "status": "penalty_assigned",
            "failure_policy": failure_policy,
            "raw_response": raw_response[:500],
        })
        append_jsonl(rej_path, {
            "sample_key": sample_key,
            "status": "penalty_assigned",
            "failure_policy": failure_policy,
            "raw_response": raw_response[:200],
        })
        return "penalized"

    append_jsonl(rej_path, {
        "sample_key": sample_key,
        "status": "reject",
        "raw_response": raw_response[:200],
    })
    return "reject"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--split", required=True, choices=["dev", "test"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--output_dir", default=None)
    p.add_argument("--api_key", default=API_KEY)
    p.add_argument("--base_url", default=BASE_URL)
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--max_tokens", type=int, default=512)
    p.add_argument(
        "--failure_policy",
        choices=["reject", "neutral", "max_penalty"],
        default="neutral",
        help="When generation output is unparsable, either reject it or assign a penalty prediction.",
    )
    args = p.parse_args()

    import yaml
    cfg = yaml.safe_load(open(args.config))
    lang = cfg.get("lang", "zho")

    system_prompt, user_template, fewshot_str, bin_func = get_prompts(
        version="v2", lang=lang)
    if fewshot_str:
        system_prompt = system_prompt + "\n\n" + fewshot_str

    # Output paths
    output_dir = args.output_dir or str(PROJECT_ROOT / f"outputs/prompt_baselines/{cfg.get('lang', 'unknown')}")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_slug = args.model.replace("/", "__").replace(".", "_")
    out_path = out_dir / f"prompt_baseline_{args.split}_{model_slug}.jsonl"
    raw_path = out_dir / f"prompt_baseline_{args.split}_{model_slug}_raw.jsonl"
    rej_path = out_dir / f"prompt_baseline_{args.split}_{model_slug}_rejects.jsonl"

    # Load data
    splits = load_splits(cfg)
    data = splits[args.split]
    print(f"Loaded {len(data)} samples for split={args.split}")

    # Resume support
    existing = set()
    if args.resume and out_path.exists():
        with open(out_path) as f:
            for line in f:
                if line.strip():
                    existing.add(json.loads(line)["sample_key"])
        print(f"Resume: skipping {len(existing)} existing keys")
    else:
        for p_ in [out_path, raw_path, rej_path]:
            open(p_, "w").close()

    todo = []
    for s in data:
        keys = candidate_sample_keys(s["id"], s["aspect_index"], s.get("lang"))
        if any(k in existing for k in keys):
            continue
        todo.append(s)
    print(f"Will process {len(todo)} samples with {args.workers} workers")

    # Parallel execution
    t0 = time.time()
    ok, penalized, rej = 0, 0, 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(process_one, s, system_prompt, user_template,
                        bin_func, args.split, out_path, raw_path, rej_path,
                        args.failure_policy, args.api_key, args.base_url, args.model,
                        args.temperature, args.max_tokens): s
            for s in todo
        }
        for i, fut in enumerate(as_completed(futures), 1):
            status = fut.result()
            if status == "ok":
                ok += 1
            else:
                rej += 1
            if i % 20 == 0 or i == len(todo):
                elapsed = time.time() - t0
                rate = i / elapsed * 60
                print(f"[{i}/{len(todo)}] ok={ok} rej={rej} "
                      f"{rate:.1f} samples/min  {elapsed:.0f}s")

    print(f"\nDone: {ok} ok, {rej} rejects, {time.time()-t0:.0f}s total")


if __name__ == "__main__":
    main()
