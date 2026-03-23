#!/usr/bin/env python3
"""Analyze all W3-related training attempts."""
import json
import os
from pathlib import Path
from collections import defaultdict

def analyze_w3_runs():
    runs_dir = Path("/home/zolihkmu/proposal/project/outputs/runs")

    # Find all W3-related runs
    w3_patterns = ["w3", "ordinal", "quantile", "lds", "fds", "anti_collapse", "contrastive"]
    w3_runs = []

    for run_dir in runs_dir.iterdir():
        if not run_dir.is_dir():
            continue
        name = run_dir.name.lower()
        if any(pattern in name for pattern in w3_patterns):
            w3_runs.append(run_dir)

    print(f"Found {len(w3_runs)} W3-related runs\n")

    # Categorize by method
    methods = defaultdict(list)

    for run_dir in w3_runs:
        name = run_dir.name
        metrics_file = run_dir / "metrics.json"

        # Determine method type
        method_type = "unknown"
        if "ordinal" in name:
            method_type = "ordinal"
        elif "quantile" in name:
            method_type = "quantile"
        elif "lds" in name:
            method_type = "lds"
        elif "fds" in name:
            method_type = "fds"
        elif "contrastive" in name or "d41" in name:
            method_type = "contrastive"
        elif "adaptive" in name or "calib" in name:
            method_type = "calibration"

        # Load metrics if available
        result = {"name": name, "has_metrics": False}
        if metrics_file.exists():
            try:
                with open(metrics_file) as f:
                    metrics = json.load(f)
                result["has_metrics"] = True
                result["test_rmse_va"] = metrics.get("test_rmse_va")
                result["test_pcc_a"] = metrics.get("test_pcc_a")
                result["test_std_gap_a"] = metrics.get("test_std_gap_a")
            except:
                pass

        methods[method_type].append(result)

    # Print summary by method
    print("=" * 80)
    print("W3 Methods Summary")
    print("=" * 80)

    for method, runs in sorted(methods.items()):
        print(f"\n{method.upper()}: {len(runs)} runs")
        completed = [r for r in runs if r["has_metrics"]]
        print(f"  Completed: {len(completed)}/{len(runs)}")

        if completed:
            valid_rmse = [r["test_rmse_va"] for r in completed if r.get("test_rmse_va") is not None]
            if valid_rmse:
                print(f"  RMSE_VA range: {min(valid_rmse):.4f} - {max(valid_rmse):.4f}")
                best = min([r for r in completed if r.get("test_rmse_va") is not None],
                          key=lambda x: x["test_rmse_va"])
                print(f"  Best run: {best['name'][:60]}")

    return methods

if __name__ == "__main__":
    methods = analyze_w3_runs()
