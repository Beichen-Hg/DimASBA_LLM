# Storage Cleanup Plan 2026-03-10

## Basis

The current project mainline is the unified multilingual small-LLM pipeline, not the legacy D36/D37 encoder, sidecar, teacher, or target-specific adaptation branches.

Key references:
- `project/docs/SMALL_LLM_RESEARCH_NARRATIVE_AND_MATRIX.md`
- `project/docs/SMALL_LLM_UNIFIED_PIPELINE_CONFIG_AND_RUNLIST.md`

## Cleanup Batches

### Batch 1 — Delete legacy run directories
- Target: `project/outputs/runs` legacy `d35_*`, `d36_*`, `d37_*`, `d18_*`
- Estimated gain: about `202.8G`
- Reason: no longer aligned with the new paper mainline; overwhelmingly larger than current `small_llm_*` runs.

### Batch 2 — Delete sidecar and teacher-era artifacts
- Targets:
  - `project/outputs/llm_repr`
  - `project/outputs/teacher_artifacts`
  - `project/outputs/embeddings`
- Estimated gain: about `2.8G`
- Reason: sidecar fusion and teacher artifacts are no longer the main method path.

### Batch 3 — Archive legacy docs, scripts, configs
- Targets:
  - legacy `D36*`, `D37*`, `CROSS_DATASET*`, `ZHO_*`, old summary docs
  - legacy `run_d36_*`, `run_cross_dataset_*`, `generate_d36_*`, teacher queue scripts
  - legacy `d36_*`, `d37_*`, `tmp_*`, `d18*`, `d15*` configs
- Estimated space gain: negligible
- Reason: keep project tree focused while preserving historical references.

## Safety Notes
- Keep current `small_llm_*` configs, runners, docs, and run outputs.
- Keep `project/outputs/cache` intact.
- Archive manifests are stored under `project/archive/legacy_20260310/manifests/`.
