#!/bin/bash
# W3 batch_size=4 sweep — 串行跑 7 个配置
# GPU 2 (~39GB 空闲)，每个 ~15min，总计 ~1.5h

set -euo pipefail
cd "$(dirname "$0")/../../.."

CONFIG_DIR="scripts/experiments/w3_quick_sweep/bs4_configs"
LOG_DIR="outputs/logs/w3_quick_sweep"
mkdir -p "$LOG_DIR"

echo "========================================="
echo "W3 batch_size=4 Sweep"
echo "GPU: ${CUDA_VISIBLE_DEVICES:-auto}"
echo "配置数: $(ls $CONFIG_DIR/*.yaml | wc -l)"
echo "========================================="
echo ""

for config in "$CONFIG_DIR"/*.yaml; do
    name=$(basename "$config" .yaml)
    echo "[$(date '+%H:%M:%S')] 启动: $name"

    bash scripts/run_one.sh 42 "$config" 2>&1 | tail -5

    # 查找结果
    run_dir=$(ls -td outputs/runs/*w3_bs4_${name}_seed42 2>/dev/null | head -1)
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

for run_dir in sorted(glob.glob("outputs/runs/*w3_bs4_*_seed42")):
    metrics_path = f"{run_dir}/metrics.json"
    try:
        m = json.load(open(metrics_path))
        name = run_dir.split("w3_bs4_")[1].replace("_seed42", "")
        print(f"{name:<25} {m.get('test_rmse_va',0):<14.4f} {m.get('test_pcc_a',0):<12.4f} {m.get('test_std_gap_a',0):<16.4f}")
    except:
        pass
PYEOF
