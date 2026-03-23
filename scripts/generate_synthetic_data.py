#!/usr/bin/env python3
"""Distribution-Targeted Synthetic Data Generation.

针对稀疏VA区域生成合成训练样本，支持多次采样估计不确定性。

Usage:
    # Mock test
    python scripts/generate_synthetic_data.py \
        --config configs/methods/d9c_cal_zho_v2_tcal.yaml \
        --provider mock --output outputs/synthetic/zho_synth.jsonl \
        --limit 5

    # Real generation
    python scripts/generate_synthetic_data.py \
        --config configs/methods/d9c_cal_zho_v2_tcal.yaml \
        --provider dashscope --model qwen3-max-2026-01-23 \
        --output outputs/synthetic/zho_synth.jsonl \
        --n_samples_per_region 50 --n_repeats 3
"""
import argparse
import json
import os
import re
import sys
import time
import random
import numpy as np
from pathlib import Path
from collections import defaultdict
from typing import Optional

sys.path.insert(0, ".")

from src.data.dimabsa2026 import load_splits
from src.methods.synthetic_gen.prompts import (
    VA_REGION_DESCRIPTIONS_ZHO,
    SYNTH_SYSTEM_ZHO,
    SYNTH_USER_ZHO,
    TOPIC_POOL_ZHO,
    format_few_shot,
    format_used_aspects,
    pick_topic_hint,
    sample_va_target,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)


# ============================================================
# JSON repair (reuse from D7)
# ============================================================

def try_repair_json(raw: str) -> Optional[dict]:
    """Parse and repair LLM JSON output."""
    if not raw or not isinstance(raw, str):
        return None
    for text in [raw, re.sub(r"^```(?:json)?\s*\n?", "", raw.strip()).rstrip("`").strip()]:
        try:
            return json.loads(text)
        except (json.JSONDecodeError, TypeError):
            pass
    match = re.search(r"\{[^{}]*\}", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except (json.JSONDecodeError, TypeError):
            pass
    return None


def validate_synthetic(parsed: dict, region_cfg: dict) -> Optional[dict]:
    """Validate generated sample: text, aspect, v, a must exist and be in range."""
    if not isinstance(parsed, dict):
        return None
    text = parsed.get("text", parsed.get("Text", ""))
    aspect = parsed.get("aspect", parsed.get("Aspect", ""))
    if not isinstance(text, str) or len(text.strip()) < 10:
        return None
    if not isinstance(aspect, str) or len(aspect.strip()) < 1:
        return None
    try:
        v = float(parsed.get("v", parsed.get("V", parsed.get("valence", parsed.get("Valence", None)))))
        a = float(parsed.get("a", parsed.get("A", parsed.get("arousal", parsed.get("Arousal", None)))))
    except (KeyError, ValueError, TypeError):
        return None
    if np.isnan(v) or np.isnan(a):
        return None
    v = max(1.0, min(9.0, v))
    a = max(1.0, min(9.0, a))
    return {
        "text": text.strip(),
        "aspect": aspect.strip(),
        "v": round(v, 2),
        "a": round(a, 2),
    }


# ============================================================
# LLM Providers (reuse pattern from D7)
# ============================================================

class MockProvider:
    def __init__(self, seed=42):
        self.rng = random.Random(seed)

    def call(self, system, user, **kw):
        v = round(self.rng.uniform(3.0, 7.0), 2)
        a = round(self.rng.uniform(3.5, 7.0), 2)
        return json.dumps({
            "text": f"这是一条关于环保的模拟文本，讨论了气候变化对生态的影响，编号{self.rng.randint(1,9999)}。",
            "aspect": self.rng.choice(["气候变化", "碳排放", "绿能政策", "垃圾分类", "空气污染"]),
            "v": v, "a": a,
        })


class DashScopeProvider:
    DEFAULT_BASE_URL = "https://coding.dashscope.aliyuncs.com/v1"
    DEFAULT_API_KEY = "sk-sp-774fb3d7d4f54379ad5fbe19dadf9c90"

    def __init__(self, model="qwen3.5-plus", api_key=None,
                 base_url=None, temperature=0.85, max_tokens=512,
                 no_thinking=False):
        import openai
        self.client = openai.OpenAI(
            api_key=api_key or os.environ.get("DASHSCOPE_API_KEY") or self.DEFAULT_API_KEY,
            base_url=base_url or os.environ.get("DASHSCOPE_BASE_URL") or self.DEFAULT_BASE_URL,
            timeout=60.0,
        )
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.no_thinking = no_thinking

    def call(self, system, user, **kw):
        extra = {}
        if self.no_thinking:
            extra["extra_body"] = {"enable_thinking": False}
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            **extra,
        )
        return resp.choices[0].message.content or ""


class OpenAIProvider:
    def __init__(self, model="gpt-4o", api_key=None, base_url=None,
                 temperature=0.85, max_tokens=512):
        import openai
        self.client = openai.OpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY"),
            base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
            timeout=60.0,
        )
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def call(self, system, user, **kw):
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return resp.choices[0].message.content or ""


# ============================================================
# VA Distribution Analysis & Generation Plan
# ============================================================

def va_region(v: float, a: float) -> str:
    vr = "low" if v < 4.5 else ("high" if v > 6.5 else "mid")
    ar = "low" if a < 4.5 else ("high" if a > 6.5 else "mid")
    return f"V_{vr}_A_{ar}"


def analyze_distribution(config: dict) -> dict:
    """Analyze training data VA distribution, return region counts and samples."""
    splits = load_splits(config)
    train = splits["train"]

    region_counts = defaultdict(int)
    region_samples = defaultdict(list)

    for s in train:
        v, a = s["v"], s["a"]
        r = va_region(v, a)
        region_counts[r] += 1
        region_samples[r].append({
            "text": s["text"][:80], "aspect": s["aspect"],
            "v": v, "a": a,
        })

    return {"counts": dict(region_counts), "samples": dict(region_samples)}


def compute_generation_plan(region_counts: dict, target_per_region: int = 50) -> dict:
    """Compute how many samples to generate per sparse region."""
    plan = {}
    for region, cfg in VA_REGION_DESCRIPTIONS_ZHO.items():
        current = region_counts.get(region, 0)
        needed = max(0, target_per_region - current)
        if needed > 0:
            plan[region] = {"current": current, "needed": needed, "config": cfg}
    return plan


# ============================================================
# Generation Loop
# ============================================================

def generate_one(provider, region: str, region_cfg: dict,
                 few_shot_samples: list, max_retries: int = 3,
                 used_aspects: list = None, sample_idx: int = 0) -> Optional[dict]:
    """Generate one synthetic sample for a target VA region."""
    cfg = region_cfg
    v_target, a_target = sample_va_target(cfg["v_range"], cfg["a_range"])
    user_prompt = SYNTH_USER_ZHO.format(
        v_low=cfg["v_range"][0], v_high=cfg["v_range"][1],
        a_low=cfg["a_range"][0], a_high=cfg["a_range"][1],
        v_target=v_target, a_target=a_target,
        region_desc=cfg["desc"],
        style_hints=cfg["style_hints"],
        few_shot_examples=format_few_shot(few_shot_samples),
        topic_hint=pick_topic_hint(region, sample_idx),
        used_aspects=format_used_aspects(used_aspects or []),
    )

    for attempt in range(max_retries):
        try:
            raw = provider.call(SYNTH_SYSTEM_ZHO, user_prompt)
            parsed = try_repair_json(raw)
            if parsed is None:
                logger.warning(f"[{region}] attempt {attempt+1}: JSON parse failed")
                continue
            result = validate_synthetic(parsed, cfg)
            if result is None:
                logger.warning(f"[{region}] attempt {attempt+1}: validation failed, parsed={parsed}")
                continue
            return result
        except Exception as e:
            logger.warning(f"[{region}] attempt {attempt+1}: API error: {e}")
            time.sleep(2 ** attempt)
    return None


def generate_with_uncertainty(provider, region: str, region_cfg: dict,
                              few_shot_samples: list, n_repeats: int = 3,
                              used_aspects: list = None, sample_idx: int = 0) -> Optional[dict]:
    """Generate one sample with uncertainty via multiple LLM calls.

    Calls LLM n_repeats times, aggregates VA as mean, computes std as uncertainty.
    """
    results = []
    for _ in range(n_repeats):
        r = generate_one(provider, region, region_cfg, few_shot_samples,
                         used_aspects=used_aspects, sample_idx=sample_idx)
        if r is not None:
            results.append(r)

    if len(results) < 2:
        if results:
            r = results[0]
            r["uncertainty_v"] = 1.0
            r["uncertainty_a"] = 1.0
            r["n_samples"] = 1
            return r
        return None

    vs = [r["v"] for r in results]
    as_ = [r["a"] for r in results]
    best = results[0].copy()
    best["v"] = round(float(np.mean(vs)), 2)
    best["a"] = round(float(np.mean(as_)), 2)
    best["uncertainty_v"] = round(float(np.std(vs)), 4)
    best["uncertainty_a"] = round(float(np.std(as_)), 4)
    best["n_samples"] = len(results)
    best["all_v"] = vs
    best["all_a"] = as_
    return best


# ============================================================
# Main
# ============================================================

def make_provider(args):
    if args.provider == "mock":
        return MockProvider()
    elif args.provider == "dashscope":
        return DashScopeProvider(
            model=args.model, api_key=args.api_key,
            base_url=args.base_url, temperature=args.temperature,
            no_thinking=args.no_thinking)
    elif args.provider == "openai":
        return OpenAIProvider(
            model=args.model, api_key=args.api_key,
            base_url=args.base_url, temperature=args.temperature)
    else:
        raise ValueError(f"Unknown provider: {args.provider}")


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic VA data")
    parser.add_argument("--config", required=True, help="Method config YAML")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--provider", default="mock",
                        choices=["mock", "dashscope", "openai"])
    parser.add_argument("--model", default="qwen3-max-2026-01-23")
    parser.add_argument("--api_key", default=None, help="API key override")
    parser.add_argument("--base_url", default=None, help="Base URL override")
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--n_samples_per_region", type=int, default=50)
    parser.add_argument("--n_repeats", type=int, default=3,
                        help="Multi-sample for uncertainty estimation")
    parser.add_argument("--limit", type=int, default=0,
                        help="Max samples per region (0=use plan)")
    parser.add_argument("--no_thinking", action="store_true",
                        help="Disable thinking mode for Qwen3 models")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    import yaml
    with open(args.config) as f:
        config = yaml.safe_load(f)

    data_dir = os.environ.get("DIMABSA2026_DATA_DIR") or config.get("data_dir", "")
    logger.info(f"Analyzing VA distribution from {data_dir}")
    dist = analyze_distribution(config)
    plan = compute_generation_plan(dist["counts"], args.n_samples_per_region)

    logger.info("=== Current VA Distribution ===")
    for r, c in sorted(dist["counts"].items(), key=lambda x: -x[1]):
        logger.info(f"  {r}: {c}")

    logger.info("=== Generation Plan ===")
    total_needed = 0
    for r, info in sorted(plan.items()):
        logger.info(f"  {r}: current={info['current']}, need={info['needed']}")
        total_needed += info["needed"]
    logger.info(f"  Total to generate: {total_needed}")

    if args.dry_run:
        logger.info("Dry run — exiting.")
        return

    # Load existing results for resume
    existing = set()
    if args.resume and os.path.exists(args.output):
        with open(args.output) as f:
            for line in f:
                existing.add(line.strip())
        logger.info(f"Resume: {len(existing)} existing records")

    provider = make_provider(args)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    mode = "a" if args.resume else "w"
    generated = 0
    failed = 0

    # Track used aspects per region for diversity
    used_aspects = defaultdict(list)
    if args.resume and os.path.exists(args.output):
        with open(args.output) as f:
            for line in f:
                try:
                    d = json.loads(line.strip())
                    r = d.get("region", "")
                    asp = d.get("aspect", "")
                    if r and asp:
                        used_aspects[r].append(asp)
                except json.JSONDecodeError:
                    pass

    with open(args.output, mode) as fout:
        for region, info in sorted(plan.items()):
            needed = info["needed"]
            if args.limit > 0:
                needed = min(needed, args.limit)
            few_shots = dist["samples"].get(region, [])
            logger.info(f"Generating {needed} samples for {region}...")

            for i in range(needed):
                result = generate_with_uncertainty(
                    provider, region, info["config"],
                    few_shots, n_repeats=args.n_repeats,
                    used_aspects=used_aspects[region],
                    sample_idx=i,
                )
                if result is None:
                    failed += 1
                    continue

                result["region"] = region
                result["source"] = "synthetic"
                result["model"] = args.model
                line = json.dumps(result, ensure_ascii=False)
                fout.write(line + "\n")
                fout.flush()
                generated += 1
                used_aspects[region].append(result.get("aspect", ""))

                if (generated % 10) == 0:
                    logger.info(
                        f"  [{region}] {i+1}/{needed} "
                        f"(total: {generated}, failed: {failed})"
                    )

    logger.info(f"Done. Generated: {generated}, Failed: {failed}")
    logger.info(f"Output: {args.output}")


if __name__ == "__main__":
    main()
