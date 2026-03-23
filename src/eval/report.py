"""Report generator: scan runs, produce overall.csv and summary.md."""
import json
import csv
import numpy as np
from pathlib import Path
from collections import defaultdict
from src.utils.logging import get_logger

logger = get_logger(__name__)


def scan_runs(base: str = "outputs/runs") -> list[dict]:
    """Scan all run directories for metrics.json."""
    runs = []
    base_p = Path(base)
    if not base_p.exists():
        return runs
    for d in sorted(base_p.iterdir()):
        mf = d / "metrics.json"
        if mf.exists():
            with open(mf) as f:
                m = json.load(f)
            m["_run_dir"] = str(d)
            cf = d / "config.yaml"
            if cf.exists():
                import yaml
                with open(cf) as f:
                    m["_config"] = yaml.safe_load(f) or {}
            runs.append(m)
    return runs


def generate_overall_csv(runs: list[dict], out: str = "reports/overall.csv"):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    # Config fields to extract into CSV columns
    CFG_FIELDS = [
        "task", "track", "lang", "domain", "input_format",
        "loss", "max_len", "lr", "n_epochs",
    ]
    # Extract model name and pooling from nested encoder config
    def _cfg_val(cfg, field):
        if field == "model":
            return cfg.get("encoder", {}).get("model_name", "")
        if field == "pooling":
            return cfg.get("encoder", {}).get("pooling", "")
        return cfg.get(field, "")

    all_cfg_fields = CFG_FIELDS + ["model", "pooling"]

    if not runs:
        with open(out, "w", newline="") as f:
            csv.writer(f).writerow(["run_dir", "tag", "seed"] + all_cfg_fields)
        return

    keys = set()
    for r in runs:
        keys.update(k for k in r if not k.startswith("_"))
    keys = sorted(keys)

    # Sort: DimABSA runs by rmse_va (lower=better), prefer test_ metrics
    def _sort_key(r):
        if "rmse_va" in r or "test_rmse_va" in r:
            val = r.get("test_rmse_va", r.get("rmse_va", 999))
            return (0, val)
        return (1, -r.get("macro_f1", 0))
    runs_sorted = sorted(runs, key=_sort_key)

    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_dir", "tag", "seed"] + all_cfg_fields + keys)
        for r in runs_sorted:
            cfg = r.get("_config", {})
            row = [r.get("_run_dir", ""), cfg.get("tag", ""), cfg.get("seed", "")]
            row += [_cfg_val(cfg, f) for f in all_cfg_fields]
            row += [r.get(k, "") for k in keys]
            w.writerow(row)
    logger.info(f"Wrote {len(runs)} runs to {out}")


def _get_metric(r, name):
    """Get metric value, preferring test_ prefixed (calibrated) over dev."""
    test_key = f"test_{name}"
    if isinstance(r.get(test_key), (int, float)):
        return r[test_key]
    if isinstance(r.get(name), (int, float)):
        return r[name]
    return None


def _format_metric_table(rs, lines):
    """Append metric mean+-std table rows for a group of runs."""
    rva = [v for r in rs if (v := _get_metric(r, "rmse_va")) is not None]
    rv = [v for r in rs if (v := _get_metric(r, "rmse_v")) is not None]
    ra = [v for r in rs if (v := _get_metric(r, "rmse_a")) is not None]
    pcc_v = [v for r in rs if (v := _get_metric(r, "pcc_v")) is not None]
    pcc_a = [v for r in rs if (v := _get_metric(r, "pcc_a")) is not None]
    lines.append("| Metric | Mean | Std | N |")
    lines.append("|--------|------|-----|---|")
    for name, vals in [("RMSE_VA", rva), ("RMSE_V", rv), ("RMSE_A", ra),
                       ("PCC_V", pcc_v), ("PCC_A", pcc_a)]:
        if vals:
            lines.append(f"| {name} | {np.mean(vals):.4f} | {np.std(vals):.4f} | {len(vals)} |")
    lines.append("")


def generate_summary_md(runs: list[dict], out: str = "reports/summary.md"):
    Path(out).parent.mkdir(parents=True, exist_ok=True)

    tag_groups = defaultdict(list)
    for r in runs:
        tag = r.get("_config", {}).get("tag", "unknown")
        tag_groups[tag].append(r)

    lines = ["# Experiment Summary\n"]

    # Section 1: by tag
    for tag, rs in sorted(tag_groups.items()):
        lines.append(f"\n## {tag}\n")
        _format_metric_table(rs, lines)

    # Section 2: by (tag, track, lang, domain) for DimABSA runs
    detail_groups = defaultdict(list)
    for r in runs:
        cfg = r.get("_config", {})
        if cfg.get("task") != "dimasr":
            continue
        key = (cfg.get("tag", "?"), cfg.get("track", "?"),
               cfg.get("lang", "?"), cfg.get("domain", "?"))
        detail_groups[key].append(r)

    if detail_groups:
        lines.append("\n# By Tag / Track / Lang / Domain\n")
        for (tag, track, lang, domain), rs in sorted(detail_groups.items()):
            lines.append(f"\n## {tag} | Track {track} | {lang} | {domain}\n")
            _format_metric_table(rs, lines)

    if not tag_groups:
        lines.append("\nNo runs found yet.\n")

    with open(out, "w") as f:
        f.write("\n".join(lines))
    logger.info(f"Wrote summary to {out}")


def generate_reports(runs_dir: str = "outputs/runs", reports_dir: str = "reports"):
    runs = scan_runs(runs_dir)
    generate_overall_csv(runs, f"{reports_dir}/overall.csv")
    generate_summary_md(runs, f"{reports_dir}/summary.md")
    return len(runs)
