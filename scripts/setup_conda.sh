#!/usr/bin/env bash
# setup_conda.sh — One-click environment setup, test, and smoke test
set -euo pipefail
cd "$(dirname "$0")/.."

ENV_NAME="brighter-bd"

echo "=== BRIGHTER-BD Environment Setup ==="

# Check conda
if ! command -v conda &> /dev/null; then
    echo "ERROR: conda not found. Please install Miniconda/Anaconda first."
    exit 1
fi

# Create or update environment
if conda env list | grep -q "^${ENV_NAME} "; then
    echo "Environment '${ENV_NAME}' exists. Updating..."
    conda env update -f environment.yml --prune
else
    echo "Creating environment '${ENV_NAME}'..."
    conda env create -f environment.yml
fi

echo "Activating environment..."
eval "$(conda shell.bash hook)"
conda activate "${ENV_NAME}"

echo "Installing project in editable mode..."
pip install -e . --quiet 2>/dev/null || pip install -e .

echo ""
echo "=== Running pytest ==="
python -m pytest tests/ -q --tb=short

echo ""
echo "=== Running smoke test ==="
bash scripts/run_one.sh 42 supervised

echo ""
echo "=== Verifying outputs ==="
if [ -d "outputs/runs" ] && [ "$(ls -A outputs/runs 2>/dev/null)" ]; then
    echo "OK: outputs/runs/ contains run directories"
    # Check for metrics.json in at least one run
    if find outputs/runs -name "metrics.json" | head -1 | grep -q .; then
        echo "OK: metrics.json found"
    else
        echo "WARN: No metrics.json found in any run"
    fi
else
    echo "FAIL: outputs/runs/ is empty"
    exit 1
fi

if [ -f "reports/overall.csv" ]; then
    echo "OK: reports/overall.csv exists"
    wc -l reports/overall.csv
else
    echo "FAIL: reports/overall.csv not found"
    exit 1
fi

echo ""
echo "=== Setup complete! ==="
echo "To activate: conda activate ${ENV_NAME}"
