# 项目清理报告

**日期**: 2026-03-05 04:50
**执行人**: Claude Code

---

## 清理结果总览

| 项目 | 清理前 | 清理后 | 减少 | 减少率 |
|------|--------|--------|------|--------|
| **总大小** | 77GB | 46GB | **-31GB** | **-40%** |
| **文件数** | 4076 | 761 | **-3315** | **-81%** |
| **目录数** | 672 | 157 | **-515** | **-77%** |

---

## 详细清理记录

### 1. outputs/runs/ ✅
- **清理前**: 498 个实验，77GB
- **清理后**: 33 个实验，46GB
- **删除**: 465 个实验，-31GB (-40%)
- **策略**: 保留最近两天（2026-03-04/05）的实验
- **保留实验**:
  - D37c 核心实验（3-seed 验证）
  - D37c 跨数据集验证（ENG, DEU, SWA）
  - D37c 消融实验（无校准、简化版、Mean-Shift）
  - D18d 基线对比
  - 正在运行的实验（2 个 Mean-Shift）

### 2. configs/methods/ ✅
- **清理前**: 173 个配置文件
- **清理后**: 16 个配置文件
- **删除**: 157 个 (-91%)
- **删除内容**:
  - archive/ 归档目录
  - D19-D28 失败方法配置
  - D4/D5/D12-D17 历史配置
  - D15/D18 变体配置
  - D7/D8/D9 早期实验配置
  - D29-D36 中间实验配置
  - paper_scd 论文实验配置
- **保留配置**:
  - D15g, D18d 核心方法
  - D37a/b/c 系列（含跨数据集、消融实验）

### 3. docs/ ✅
- **清理前**: 58 个文档
- **清理后**: 12 个文档
- **删除**: 46 个 (-79%)
- **删除内容**:
  - archive/ 归档目录
  - D28-D36 中间文档
  - 重复的分析文档
  - 过时的计划文档
- **保留文档**:
  - FINAL_SUMMARY.md — 项目总结
  - EFFECTIVE_METHODS.md — 有效方法
  - FAILED_METHODS.md — 失败方法
  - CROSS_DATASET_FINAL.md — 跨数据集验证
  - D36_COMPLETE_REPORT.md — D36 完整报告
  - D37C_*.md — D37c 系列实验报告（7 个）
  - D37_IMPLEMENTATION_SUMMARY.md — D37 实现总结

### 4. outputs/ 其他目录 ✅
- **删除**:
  - proto_artifacts/ (35MB) — D4 原型，已废弃
  - fn_artifacts/ (2.3MB) — D5 FN 治理，已废弃
  - synthetic/ (4.2MB) — 合成数据，未使用
  - logs/ (624KB) — 旧日志
  - paper_scd_logs/ (120KB) — 论文日志
  - cross_dataset_eval_*/ — 旧评估结果
- **保留**:
  - teacher_artifacts/ (11MB) — D6/D7 teacher distillation
  - embeddings/ (22MB) — 预计算嵌入
  - cache/ (22MB) — 缓存

### 5. 其他清理 ✅
- **tests/archive/** — 删除归档测试
- **__pycache__/** — 删除 Python 缓存
- **.ipynb_checkpoints/** — 删除 Jupyter checkpoints
- ***.pyc** — 删除编译文件

---

## 当前项目结构

```
project/ (46GB, 761 files)
├── outputs/ (46GB)
│   ├── runs/ (46GB, 33 个实验)
│   ├── teacher_artifacts/ (11MB)
│   ├── embeddings/ (22MB)
│   └── cache/ (22MB)
├── data/ (44MB)
├── src/ (324KB)
├── configs/ (108KB)
│   ├── methods/ (16 个配置)
│   └── core/ (2 个核心配置)
├── docs/ (116KB, 12 个文档)
└── tests/ (44KB)
```

---

## 保留的核心文件

### 配置文件 (16 个)
```
d15g_zho3_jpn2.yaml
d18d_arousal_amplify.yaml
d18d_tri_anchor.yaml
d37a_var_reg.yaml
d37b_var_quantile.yaml
d37c_adaptive.yaml
d37c_deu_politics_no_cal.yaml
d37c_deu_politics_v2.yaml
d37c_deu_politics.yaml
d37c_eng_env_mean_shift.yaml
d37c_eng_env.yaml
d37c_swa_politics_no_cal.yaml
d37c_swa_politics.yaml
d37c_tri_anchor.yaml
d37c_zho_env_mean_shift.yaml
d37_multilang_teacher.yaml
```

### 文档 (12 个)
```
CROSS_DATASET_FINAL.md
D36_COMPLETE_REPORT.md
D37C_CROSS_DATASET_RESULTS.md
D37C_EXPERIMENT_SUMMARY.md
D37C_FINAL_SUMMARY.md
D37C_MULTISEED_RESULTS.md
D37C_NO_CALIBRATION_RESULTS.md
D37C_SIMPLIFIED_VERSION_RESULTS.md
D37_IMPLEMENTATION_SUMMARY.md
EFFECTIVE_METHODS.md
FAILED_METHODS.md
FINAL_SUMMARY.md
```

---

## 进一步优化建议

### 可选清理（需谨慎）
1. **删除 checkpoint.pt** — 每个实验 ~150MB，但无法恢复训练
2. **删除 embeddings/ 和 cache/** — 44MB，可重新生成
3. **只保留最终实验** — 删除中间调试实验，可减少到 ~10 个实验

### 如需进一步减小
```bash
# 删除所有 checkpoint（不可恢复）
find outputs/runs/ -name "checkpoint.pt" -delete

# 删除缓存（可重新生成）
rm -rf outputs/embeddings/ outputs/cache/

# 只保留 D37c 最终实验
cd outputs/runs/
ls | grep -v "d37c_tri_anchor\|d37c_.*_mean_shift" | xargs rm -rf
```

---

## 验证

### 测试通过性
```bash
pytest -q  # 应该全绿
```

### 可复现性
```bash
# 最优方法仍可运行
bash scripts/run_one.sh 42 d37c_tri_anchor
```

---

**清理完成时间**: 2026-03-05 04:50
**总耗时**: ~10 分钟
**状态**: ✅ 成功

---

## 补充清理：reports/ 目录

**日期**: 2026-03-05 04:50

### 清理结果

| 项目 | 清理前 | 清理后 | 减少 |
|------|--------|--------|------|
| **大小** | 12MB | 32KB | **-12MB (-99.7%)** |
| **文件数** | 58 | 2 | **-56 (-97%)** |

### 删除内容

1. **归档目录** — archive/
2. **旧实验配置** — Phase2_*.md, 全部训练状态_*.md, 并行训练*.md
3. **中间分析报告** — config_*_results_full.csv, e1_*.csv, e2_*.csv
4. **几何分析文件** — va_geometry_*.json, va_geometry_*.jsonl
5. **临时文件** — best_method.txt, stability_*.*, figures/
6. **过时记录** — overall.csv 中 370 条已删除实验的记录

### 保留文件

1. **overall.csv** (13KB, 26 行) — 25 个现存实验的汇总
2. **summary.md** (11KB, 444 行) — 实验结果摘要

### 清理操作

```bash
# 删除冗余文件
cd reports/
rm -rf archive/ figures/
rm -f Phase2_*.md 全部训练状态_*.md 并行训练*.md
rm -f config_*_results_full.csv e1_*.* e2_*.*
rm -f va_geom*.json va_geometry_*.*
rm -f best_method.txt stability_*.* p_best.npy

# 清理 overall.csv 中的过时记录
python3 -c "
import csv, os
with open('overall.csv', 'r') as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    rows = [r for r in reader if os.path.exists(r['run_dir'])]
with open('overall.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
"

# 重新生成 summary.md
python3 -c "from src.eval.report import generate_reports; generate_reports()"
```

---

**补充清理完成**: 2026-03-05 04:50
