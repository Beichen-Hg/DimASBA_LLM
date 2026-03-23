"""Utilities for bracketed generative VA outputs like ``[6.33#5.12]``."""
from __future__ import annotations

import re


_BRACKET_PAIR_PATTERNS = [
    re.compile(r"\[\s*(?P<v>[-+]?\d+(?:\.\d+)?)\s*#\s*(?P<a>[-+]?\d+(?:\.\d+)?)\s*\]"),
    re.compile(r"(?P<v>[-+]?\d+(?:\.\d+)?)\s*#\s*(?P<a>[-+]?\d+(?:\.\d+)?)"),
]


def format_va_bracket(v: float, a: float, decimal_places: int = 2) -> str:
    fmt = f"{{:.{max(int(decimal_places), 0)}f}}"
    return f"[{fmt.format(float(v))}#{fmt.format(float(a))}]"


def parse_generated_va(
    text: str | None,
    valid_min: float = 1.0,
    valid_max: float = 9.0,
) -> dict | None:
    if not text or not isinstance(text, str):
        return None

    for pattern in _BRACKET_PAIR_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        try:
            v = float(match.group("v"))
            a = float(match.group("a"))
        except (TypeError, ValueError):
            continue
        v = min(max(v, valid_min), valid_max)
        a = min(max(a, valid_min), valid_max)
        return {
            "v": v,
            "a": a,
            "matched_text": match.group(0),
        }
    return None
