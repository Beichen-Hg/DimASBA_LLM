# DimABSA2026: Aspect-level Valence-Arousal Regression

SemEval-2026 Task 3 — Dimensional Aspect-Based Sentiment Analysis。

支持两个赛道：
- Track A (DimABSA)：aspect-level VA 回归
- Track B (DimStance)：stance target 作为 aspect 的 VA 回归

当前主线：Track B ZHO (environmental_protection)，研究方向为跨语言迁移边界与 A 维度预测坍缩。

## 快速开始

```bash
# 创建环境
conda env create -f environment.yml
conda activate brighter-bd
pip install -e .

# 或一键 setup
bash scripts/setup_conda.sh
```

GPU 支持：
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

## DimABSA2026 数据

数据为 JSONL 格式，每行一个样本：
```json
{"ID": "1", "Text": "The food was great", "Aspect": ["food", "Service"],
 "Aspect_VA": [{"Aspect": "food", "VA": "7.50#6.00"}, {"Aspect": "Service", "VA": "5.00#4.00"}]}
```

数据放置：
```
/data/dimabsa2026/
├── trackA/          # Track A: DimABSA
│   ├── train.jsonl
│   ├── dev.jsonl
│   └── test.jsonl
└── trackB/          # Track B: DimStance
    ├── train.jsonl
    ├── dev.jsonl
    └── test.jsonl
```

也可通过环境变量覆盖路径：
```bash
export DIMABSA2026_DATA_DIR=/your/path/to/data
```

## 运行实验

### DimABSA2026 (Track A / Track B)

```bash
# Track A: DimABSA
bash scripts/run_one.sh 42 dimabsa_asr

# Track B: DimStance
bash scripts/run_one.sh 42 dimstance_asr

# 多 seed sweep
bash scripts/run_sweep.sh
```

### 生成 submission

训练完成后，`predictions.jsonl` 自动写入 `outputs/runs/<run_id>/`。
无 test 标签时（test.jsonl 不含 Aspect_VA），模型仍会输出 predictions.jsonl，可直接提交。

## 输出

每次运行产出 `outputs/runs/<run_id>/`：
- `config.yaml` — 完整配置
- `metrics.json` — 评估指标（rmse_v, rmse_a, rmse_va 等）
- `predictions.jsonl` — 官方格式预测文件

汇总报告：
- `reports/overall.csv` — 所有运行，DimABSA 按 rmse_va 排序
- `reports/summary.md` — 按 tag 汇总 mean±std

## 测试

```bash
python -m pytest tests/ -q
```

## 项目结构

```
project/
├── configs/
│   ├── methods/       # d7-d14 实验配置, dimabsa/dimstance baseline
│   ├── model.yaml
│   ├── train.yaml
│   └── sweeps.yaml
├── src/
│   ├── data/          # dimabsa2026, synthetic_loader, datamodule
│   ├── models/        # encoder, heads (VA/MLP/Uncertainty), losses
│   ├── methods/       # D6_teacher, D7_expl_teacher
│   ├── train/         # train_dimasr (主入口), recipe
│   └── eval/          # metrics_va, writer_va, report
├── scripts/           # run_one.sh, run_sweep.sh
├── tests/
├── outputs/runs/
└── reports/
```
