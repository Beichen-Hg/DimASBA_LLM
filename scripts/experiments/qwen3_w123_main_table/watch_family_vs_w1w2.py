from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path


SUMMARY = Path("outputs/evals/qwen3_w123_main_table/family_split_alpha_to_cjk/summary.json")
BASE = Path("outputs/evals/qwen3_w123_main_table/w1_w2/summary.json")
OUT_MD = Path("outputs/evals/qwen3_w123_main_table/family_split_alpha_to_cjk/compare_vs_w1_w2.md")
STATUS = Path("outputs/evals/qwen3_w123_main_table/family_split_alpha_to_cjk/watch_status.log")


def timestamp() -> str:
    return datetime.now().strftime("%F %T")


def log(message: str) -> None:
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as f:
        f.write(f"[{timestamp()}] {message}\n")


def build_comparison(summary: dict, base: dict) -> str:
    base_targets = {row["target"]: row for row in base.get("targets", [])}
    lines: list[str] = []
    lines.append("# Family-aware vs +W1+W2")
    lines.append("")
    lines.append("| Target | Family-aware RMSE_VA | +W1+W2 RMSE_VA | Delta | Family-aware PCC_A | +W1+W2 PCC_A | Delta |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for row in summary.get("targets", []):
        target = row["target"]
        base_row = base_targets.get(target)
        if base_row is None:
            continue
        lines.append(
            f"| {target} | "
            f"{row['test_rmse_va']:.4f} | {base_row['test_rmse_va']:.4f} | {row['test_rmse_va'] - base_row['test_rmse_va']:+.4f} | "
            f"{row['test_pcc_a']:.4f} | {base_row['test_pcc_a']:.4f} | {row['test_pcc_a'] - base_row['test_pcc_a']:+.4f} |"
        )
    lines.append("")
    fam_macro = float(summary.get("test_macro_rmse_va", float("nan")))
    base_macro = float(base.get("test_macro_rmse_va", float("nan")))
    lines.append(f"Family-aware macro test RMSE_VA: {fam_macro:.4f}")
    lines.append(f"+W1+W2 macro test RMSE_VA: {base_macro:.4f}")
    lines.append(f"Delta: {fam_macro - base_macro:+.4f}")
    return "\n".join(lines) + "\n"


def main() -> None:
    log("watcher started")
    while not SUMMARY.exists():
        log(f"waiting for {SUMMARY}")
        time.sleep(120)

    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    base = json.loads(BASE.read_text(encoding="utf-8"))
    OUT_MD.write_text(build_comparison(summary, base), encoding="utf-8")
    log(f"comparison written to {OUT_MD}")


if __name__ == "__main__":
    main()
