# OMAD Phase-1 Diagnostic Experiments (ALFWorld)

Configs and end-to-end commands for the occupancy-drift diagnostic
experiments: teacher-vs-student state discriminators on a 5-level
abstraction ladder (L1 raw history -> L5 simulator symbolic state),
plus lead-time and depth-vs-drift analyses.

All offline tooling lives in `trinity/diagnostics/`.

## Requirements / caveats

- `diag_log_dir` must be an **absolute path on a filesystem shared across
  all nodes** (Ray workflow actors write one JSONL file per process).
  Do NOT place it under `/dev/shm` (the configs set `TMPDIR=/dev/shm/tmp`
  for Ray; diagnostic logs must survive the run).
- L5 gold state uses `textworld.EnvInfos(facts=True, won=True, lost=True)`.
  This is requested only when `diag_log_dir` is set and `diag_log_facts: true`.
  Smoke-test it first (below); if facts are unavailable the logs degrade
  gracefully (`facts: null`) and the offline L5 falls back to a
  description+inventory proxy flagged `l5_proxy`.
- Teacher collection runs the **teacher as the rollout model** in
  `mode: explore` (no trainer). The first run should use
  `buffer.total_steps: 1` to smoke-test the experience pipeline.
- Teacher rollout temperature must match student training temperature
  (1.0 here) so the discriminator cannot read the temperature.
- Log volume: with facts on, expect a few GB of JSONL for a full training
  run. Set `diag_log_facts: false` / `diag_log_prompts: false` to shrink.

## 1. Collection (GPU)

```bash
# Teacher occupancy d_phi (~512 episodes)
trinity run --config TCOD_examples/alfworld/diag/collect_teacher.yaml

# Optional: base student reference
trinity run --config TCOD_examples/alfworld/diag/collect_student_init.yaml

# Student logs across training (vanilla OPD and TCOD-B2F)
trinity run --config TCOD_examples/alfworld/diag/opd_diag.yaml
trinity run --config TCOD_examples/alfworld/diag/tcod_b2f_diag.yaml
```

Edit `model_path` (student/teacher), taskset `path`, and `diag_log_dir`
in each YAML before running.

## 2. Dataset construction (CPU)

```bash
DIAG=/abs/shared/path/diag_logs
python -m trinity.diagnostics.build_dataset \
  --teacher-logs $DIAG/teacher \
  --student-logs $DIAG/opd_student $DIAG/b2f_student \
  --student-init-logs $DIAG/student_init \
  --out $DIAG/dataset --history-window 8
```

## 3. Embeddings (1 GPU or CPU)

```bash
python -m trinity.diagnostics.embed \
  --dataset $DIAG/dataset/turns.parquet \
  --model Qwen/Qwen3-Embedding-0.6B \
  --out $DIAG/dataset/emb --device cuda
```

## 4. Discriminator probes

```bash
python -m trinity.diagnostics.probe \
  --dataset $DIAG/dataset/turns.parquet \
  --embeddings $DIAG/dataset/emb \
  --out $DIAG/dataset
```

## 5. Analyses + report (requires matplotlib)

```bash
python -m trinity.diagnostics.analysis.exp1_separability --root $DIAG/dataset
python -m trinity.diagnostics.analysis.exp2_leadtime     --root $DIAG/dataset
python -m trinity.diagnostics.analysis.exp3_depth_drift  --root $DIAG/dataset
python -m trinity.diagnostics.analysis.report            --root $DIAG/dataset
```

Outputs land in `$DIAG/dataset/analysis/` (figures, `results.json` per
experiment, and `report.md`).

## Offline self-test (no GPU, no alfworld)

Validates the whole offline chain (logs -> dataset -> fake embeddings ->
probes -> analyses) on bundled fixtures before burning GPU time:

```bash
python -m trinity.diagnostics.build_dataset --selftest
```
