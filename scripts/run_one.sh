#!/usr/bin/env bash
# run_one.sh — Run a single DimABSA2026 experiment
set -euo pipefail
cd "$(dirname "$0")/.."

SEED=${1:-42}
TAG=${2:-"dimabsa_asr"}

echo "=== run_one.sh: tag=$TAG seed=$SEED ==="

PYTHONUNBUFFERED=1 python -u -c "
import sys, yaml
sys.path.insert(0, '.')

from src.utils.configs import list_method_tags, resolve_method_config

cfg = yaml.safe_load(open('configs/train.yaml'))
model_cfg = yaml.safe_load(open('configs/model.yaml'))
cfg.update(model_cfg)

try:
    method_path = resolve_method_config('$TAG', methods_dir='configs/methods')
except KeyError:
    print(f'ERROR: tag/path \'$TAG\' not found. Available tags: {list_method_tags(\"configs/methods\")[:20]}')
    sys.exit(1)
except ValueError as e:
    print(f'ERROR: {e}')
    sys.exit(1)

print(f'Using config: {method_path}')
method_cfg = yaml.safe_load(open(method_path))
cfg.update(method_cfg)
cfg['seed'] = $SEED
cfg['tag'] = method_cfg.get('tag', '$TAG')

if cfg.get('task') == 'dimaste':
    from src.train.train_dimaste import train_dimaste
    train_dimaste(cfg)
elif cfg.get('task') == 'small_llm_va_generative':
    from src.train.train_small_llm_va_generative import train_small_llm_va_generative
    train_small_llm_va_generative(cfg)
elif cfg.get('task') == 'small_llm_va':
    from src.train.train_small_llm_va import train_small_llm_va
    train_small_llm_va(cfg)
else:
    from src.train.train_dimasr import train_dimasr
    train_dimasr(cfg)

from src.eval.report import generate_reports
n = generate_reports()
print(f'Report updated: {n} runs total')
"

echo "=== run_one.sh done ==="
