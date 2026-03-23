"""
Generate D41 experiment configs: Contrastive Learning for VA Regression

Experiment matrix:
- D41a: Soft Contrastive Loss (sigma sweep)
- D41b: Ranking-Enhanced Contrastive Loss
- D41c: VICReg Variance Regularization
- D41d: Multi-Scale Contrastive Loss
- D41e: Hybrid (Contrastive + VICReg)
"""

import yaml
from pathlib import Path


def load_base_config():
    """Load D18d baseline config as base."""
    base_path = Path("configs/methods/scripts/experiments/d18d_ordinal_ranking/jpn_hotel_d18d.yaml")
    with open(base_path) as f:
        return yaml.safe_load(f)


def generate_d41_configs():
    """Generate all D41 experiment configs."""

    experiments = []

    # ============================================================
    # D41a: Soft Contrastive Loss (sigma sweep)
    # ============================================================
    for sigma in [0.3, 0.5, 0.8]:
        for weight in [0.1, 0.2]:
            exp = {
                "name": f"d41a_sigma{int(sigma*10)}_w{int(weight*10)}",
                "method": "soft_contrastive",
                "config": {
                    "contrastive_loss": {
                        "enabled": True,
                        "type": "soft_contrastive",
                        "weight": weight,
                        "temperature": 0.07,
                        "sigma": sigma,
                        "use_hard_negatives": True,
                        "hard_neg_threshold": 1.0,
                    }
                },
                "description": f"Soft contrastive loss, sigma={sigma}, weight={weight}",
            }
            experiments.append(exp)

    # ============================================================
    # D41b: Ranking-Enhanced Contrastive Loss
    # ============================================================
    for ranking_weight in [0.3, 0.5]:
        for weight in [0.15, 0.25]:
            exp = {
                "name": f"d41b_rw{int(ranking_weight*10)}_w{int(weight*10)}",
                "method": "ranking_enhanced",
                "config": {
                    "contrastive_loss": {
                        "enabled": True,
                        "type": "ranking_enhanced",
                        "weight": weight,
                        "temperature": 0.07,
                        "margin": 0.2,
                        "ranking_weight": ranking_weight,
                    }
                },
                "description": f"Ranking-enhanced, ranking_weight={ranking_weight}, weight={weight}",
            }
            experiments.append(exp)

    # ============================================================
    # D41c: VICReg Variance Regularization
    # ============================================================
    for lambda_var in [1.0, 2.0]:
        for weight in [0.2, 0.3]:
            exp = {
                "name": f"d41c_lv{int(lambda_var*10)}_w{int(weight*10)}",
                "method": "vicreg",
                "config": {
                    "contrastive_loss": {
                        "enabled": True,
                        "type": "vicreg",
                        "weight": weight,
                        "lambda_var": lambda_var,
                        "lambda_cov": 0.04,
                        "lambda_inv": 1.0,
                        "sigma": 0.5,
                    }
                },
                "description": f"VICReg, lambda_var={lambda_var}, weight={weight}",
            }
            experiments.append(exp)

    # ============================================================
    # D41d: Multi-Scale Contrastive Loss
    # ============================================================
    for weight in [0.15, 0.25]:
        exp = {
            "name": f"d41d_multiscale_w{int(weight*10)}",
            "method": "multiscale",
            "config": {
                "contrastive_loss": {
                    "enabled": True,
                    "type": "multiscale",
                    "weight": weight,
                    "temperature": 0.07,
                    "sigmas": [0.3, 0.5, 0.8],
                    "scale_weights": [0.3, 0.5, 0.2],
                }
            },
            "description": f"Multi-scale contrastive, weight={weight}",
        }
        experiments.append(exp)

    # ============================================================
    # D41e: Hybrid (Contrastive + VICReg) - BEST EXPECTED
    # ============================================================
    for contrastive_w in [0.4, 0.5]:
        for vicreg_w in [0.4, 0.5]:
            for total_weight in [0.2, 0.3]:
                exp = {
                    "name": f"d41e_cw{int(contrastive_w*10)}_vw{int(vicreg_w*10)}_tw{int(total_weight*10)}",
                    "method": "hybrid",
                    "config": {
                        "contrastive_loss": {
                            "enabled": True,
                            "type": "hybrid",
                            "weight": total_weight,
                            "temperature": 0.07,
                            "sigma": 0.5,
                            "lambda_var": 1.0,
                            "lambda_cov": 0.04,
                            "lambda_inv": 1.0,
                            "contrastive_weight": contrastive_w,
                            "vicreg_weight": vicreg_w,
                        }
                    },
                    "description": f"Hybrid, c_w={contrastive_w}, v_w={vicreg_w}, total_w={total_weight}",
                }
                experiments.append(exp)

    return experiments


def create_config_files():
    """Create YAML config files for all experiments."""

    base_config = load_base_config()
    experiments = generate_d41_configs()

    output_dir = Path("scripts/experiments/d41_contrastive")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate for both datasets
    datasets = [
        ("jpn_hotel", "jpn", "hotel", "data/DimABSA2026/task-dataset/track_a/subtask_1/jpn"),
        ("eng_env", "eng", "environmental_protection", "data/DimABSA2026/task-dataset/track_b/subtask_1/eng"),
    ]

    summary = []

    for dataset_name, lang, domain, data_dir in datasets:
        for exp in experiments:
            # Create config
            config = base_config.copy()

            # Update basic info
            config["lang"] = lang
            config["domain"] = domain
            config["data_dir"] = data_dir
            config["train_file"] = f"{lang}_{domain}_train_{'alltasks' if 'track_a' in data_dir else 'task1'}.jsonl"
            config["dev_file"] = f"{lang}_{domain}_dev_task1.jsonl"
            config["test_file"] = f"{lang}_{domain}_test_task1.jsonl"

            # Update recipe name and tag
            recipe_name = f"{dataset_name}_{exp['name']}"
            config["recipe_name"] = recipe_name
            config["tag"] = recipe_name

            # Add contrastive loss config
            config.update(exp["config"])

            # Save config file
            config_path = output_dir / f"{recipe_name}.yaml"
            with open(config_path, "w") as f:
                yaml.dump(config, f, default_flow_style=False, sort_keys=False)

            summary.append({
                "dataset": dataset_name,
                "experiment": exp["name"],
                "method": exp["method"],
                "description": exp["description"],
                "config_file": str(config_path),
            })

    # Save summary
    summary_path = output_dir / "experiment_summary.yaml"
    with open(summary_path, "w") as f:
        yaml.dump(summary, f, default_flow_style=False)

    print(f"Generated {len(summary)} experiment configs in {output_dir}")
    print(f"Summary saved to {summary_path}")

    # Print experiment matrix
    print("\n" + "="*80)
    print("D41 Experiment Matrix")
    print("="*80)

    methods = {}
    for s in summary:
        method = s["method"]
        if method not in methods:
            methods[method] = []
        methods[method].append(s)

    for method, exps in methods.items():
        print(f"\n{method.upper()}:")
        jpn_exps = [e for e in exps if e["dataset"] == "jpn_hotel"]
        eng_exps = [e for e in exps if e["dataset"] == "eng_env"]
        print(f"  - {len(jpn_exps)} jpn_hotel experiments")
        print(f"  - {len(eng_exps)} eng_env experiments")
        print(f"  - Total: {len(exps)} experiments")

    print(f"\nGrand Total: {len(summary)} experiments")
    print("="*80)

    return summary


if __name__ == "__main__":
    create_config_files()
