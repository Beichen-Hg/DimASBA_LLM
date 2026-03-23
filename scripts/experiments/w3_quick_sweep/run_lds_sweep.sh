#!/bin/bash
# LDS sweep — 串行跑 6 个配置
set -euo pipefail
cd "$(dirname "$0")/../../.."

CONFIG_DIR="scripts/experiments/w3_quick_sweep/lds_configs"
LOG_DIR="outputs/logs/w3_quick_sweep"
mkdir -p "$LOG_DIR"

echo "========================================="
echo "LDS Sweep ($(date '+%H:%M'))"
echo "GPU: ${CUDA_VISIBLE_DEVICES:-auto}"
echo "配置数: $(ls $CONFIG_DIR/*.yaml | wc -l)"
echo "========================================="
echo ""

for config in "$CONFIG_DIR"/*.yaml; do
    name=$(basename "$config" .yaml)
    echo "[$(date '+%H:%M:%S')] 启动: $name"
    bash scripts/run_one.sh 42 "$config" 2>&1 | tail -5
    run_dir=$(ls -td outputs/runs/*w3_lds_${name}_seed42 2>/dev/null | head -1)
    if [ -n "$run_dir" ] && [ -f "$run_dir/metrics.json" ]; then
        python3 -c "
import json; m=json.load(open('$run_dir/metrics.json'))
print(f'  ✅ test_rmse_va={m.get(\"test_rmse_va\",\"N/A\"):.4f}  pcc_a={m.get(\"test_pcc_a\",\"N/A\"):.4f}  std_gap_a={m.get(\"test_std_gap_a\",\"N/A\"):.4f}')
"
    else
        echo "  ❌ 失败"
    fi
    echo ""
done

echo "========================================="
echo "汇总"
echo "========================================="

python3 << 'PYEOF'
import json, glob

print(f"{'Name':<25} {'test_rmse_va':<14} {'test_pcc_a':<12} {'test_std_gap_a':<16}")
print("-" * 67)

for run_dir in sorted(glob.glob("outputs/runs/*w3_lds_*_seed42")):
    try:
        m = json.load(open(f"{run_dir}/metrics.json"))
        name = run_dir.split("w3_lds_")[1].replace("_seed42", "")
        print(f"{name:<25} {m.get('test_rmse_va',0):<14.4f} {m.get('test_pcc_a',0):<12.4f} {m.get('test_std_gap_a',0):<16.4f}")
    except:
        pass
PYEOF
