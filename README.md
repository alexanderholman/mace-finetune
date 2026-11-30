# MACE fine-tuning — naive fine-tune of MACE-MP-0 small (comparison to the Δ-model)

Sibling repo to `mace-delta-models`: same foundation (MACE-MP-0 small),
same cleaned 470/59/54 split, so the comparison is apples-to-apples.
The Δ-model is the primary route; this fine-tune is the comparison
(Pitfield et al.: fine-tuning settled only at N ≥ 500, turbulent below 50).

**Status: set up and smoke-tested only — the full fine-tune has NOT been run.**
It needs a GPU (~1–3 h on A100/H100; home RTX 3090 is the fastest path).
Data: `dataset_clean/{train,val,test}.xyz` from the `mace-delta-models`
repo (clone it alongside this one, or copy `dataset_clean/` in next to
this README). GPU options compared in `gpu-options.md`.

---

# Fine-tuned MACE model — setup for Alex (comparison to the GPR/SOAP Δ-model)

Date: 2026-11-29. Foundation: **MACE-MP-0 small**, fine-tuned (naive
protocol, MACE docs 0.3.13). This is the **comparison** to the Δ-model;
the Δ-model is the primary route (Pitfield et al., PRL 134, 056201
(2025): fine-tuning settled only at N ≥ 500, turbulent below 50, and
we have 470 train frames).

**Status: set up and smoke-tested only. The full fine-tune has NOT been
run.** A full run on this CPU-only VM would take days (see estimate
below) and a Δ-model job is already running here. The full run is
prepared for a GPU node.

## Files in this directory

| File | What it is |
|---|---|
| `finetune.yaml` | `mace_run_train --config` file for the full run (GPU) |
| `run_finetune_full.sh` | Full run + test-set evaluation, for a GPU node |
| `run_finetune_full.slurm` | Slurm template (edit partition/account, 1 GPU, 4 h) |
| `eval_finetuned.py` | Evaluates a `.model` file on the held-out test set, same fields as `foundation_eval_all.json` |
| `make_smoke_subset.py` | Builds the tiny smoke-test subsets |
| `smoke_train.xyz` / `smoke_val.xyz` | 12 / 4 smallest frames (8–48 atoms), smoke test only |
| `smoke_test.log` | Smoke-test log (exit 0, ~49 s) |
| `smoke_test/` | Smoke-test outputs (logs, checkpoints, results) |

## Data

`../dataset_clean/{train,val,test}.xyz` — train 470 / val 59 / test 54,
grouped split, all group-IV (C, Si, Ge, Sn), cells mostly 96–264 atoms.
Do NOT use the raw 1,626-frame build: 720 duplicates + 281 unphysical
frames (see `../dataset-quality-report.md`).

## Hyperparameters (finetune.yaml) and why

- `foundation_model: "small"`, `multiheads_finetuning: false` — naive
  fine-tuning of MACE-MP-0 small, same foundation as the Δ-model, so
  the comparison is apples-to-apples. Hyperparameters are taken from
  the foundation model automatically.
- `energy_weight: 10.0`, `forces_weight: 10.0` — the docs' naive
  fine-tune recipe (MACE defaults are 1.0 / 100.0; the recipe balances
  them because the foundation already predicts forces well and the
  residual is dominated by a systematic energy shift).
- `stress_weight: 1.0`, `compute_stress: true` — stress labels are used
  but kept a minor term (stresses here are ~0.01–0.1 eV/Å³). Set
  `compute_stress: false` to save time if stress is not needed.
- `E0s: "estimated"` — runs the foundation over the train set and
  solves least squares for per-element E0 corrections. This directly
  absorbs the systematic −0.161 eV/atom foundation offset. Verified in
  the smoke test: corrections +0.35 (C), +0.08 (Si), +0.17 (Ge),
  +0.19 (Sn) eV, all positive, as expected.
- `lr: 0.001`, `weight_decay: 0.0`, `scaling: rms_forces_scaling`,
  `amsgrad`, `clip_grad: 1.0`, `ema` + `ema_decay: 0.999` — docs naive
  fine-tune recipe. Low LR + no weight decay protects the foundation
  weights from catastrophic forgetting on a small set.
- `batch_size: 2` — cells are 96–264 atoms, so 2 configs/step is
  ~300 atoms and keeps GPU memory safe. 470 train frames = 235
  steps/epoch.
- `max_num_epochs: 100`, `patience: 30`, `eval_interval: 1` — the docs
  example uses 6 epochs, but that is a minimal example, not a
  prescription. 100 epochs max with early stopping on the 59-frame val
  set gives the model room to adapt from 470 frames while val guards
  against overfitting. Expect early stopping well before 100 epochs.
- `default_dtype: "float64"` — docs example; better force/stress
  accuracy. `float32` roughly halves the time if speed matters.
- `seed: 3`, `error_table: "PerAtomMAE"` — per-atom MAE matches the
  baseline metric used for the foundation.
- `config_type_weights: {"dft_relaxation": 1.0}` — the data's
  config_type is `dft_relaxation` (a misnomer: nothing was relaxed).
  MACE defaults unknown types to weight 1.0 anyway (verified in
  `mace/data/utils.py`), but this makes the weighting explicit.

## Data-key fix (found by the smoke test, config-only)

MACE 0.3.17 defaults to `REF_energy` / `REF_forces` / `REF_stress`
(`mace/tools/default_keys.py`), but the xyz files use the plain ASE
keys `energy` / `forces` / `stress`. The first smoke test failed at
data loading with `None of 'REF_energy', 'REF_forces' ... found`.
Fix: the YAML now sets `energy_key: "energy"`, `forces_key: "forces"`,
`stress_key: "stress"` explicitly. With those, MACE auto-rewrites them
to `REF_*` internally via `get_potential_energy()` / `get_forces()` /
`get_stress()` on the ASE SinglePointCalculator (`mace/data/utils.py`
`load_from_xyz`). Do NOT set `REF_*` keys — the files contain no
`REF_*` keys, so that fails the same way. No data files were changed.
The 9-component stress string in the xyz header is read by ASE into
correct 6-component Voigt stress (verified with `get_stress()`).

## Smoke test (passed, 2026-11-29)

Command (from this directory, 2 threads, niced so it did not starve
the Δ-model job running in parallel):
```
mace_run_train --config finetune.yaml --name=smoke_test \
  --train_file=smoke_train.xyz --valid_file=smoke_val.xyz \
  --test_file=smoke_val.xyz --max_num_epochs=2 --device=cpu \
  --work_dir=smoke_test
```
Result: exit 0 in ~49 s. Foundation loaded from cache, 12 train / 4
val frames loaded, E0 estimation ran (see above), 2 epochs trained,
checkpoint + `smoke_test.model` (5.2 MB) written, test error table
produced. Val MAE went 26 → 148 → 279 meV/atom across the 2 epochs —
that is fine-tuning turbulence on a 4-frame val set, not a failure;
the smoke test only proves the pipeline works end-to-end.

**`smoke_test/smoke_test.model` is NOT the fine-tuned model.** It is a
2-epoch toy trained on 12 tiny frames. Do not use it for anything but
pipeline verification.

## Full-run time estimate (honest, with assumptions)

Measured on this VM (CPU, float64): MACE-MP-0 small inference ≈ 1.8
s/frame mean (932 s / 529 frames in the foundation evaluation).
A training step costs roughly 3–5× a forward pass, so a batch of 2
frames is ~11–18 s/step on this CPU → 235 steps/epoch is ~45–70
min/epoch → 100 epochs ≈ 75–115 h on CPU. Even an early-stopped
30-epoch run would be ~1–1.5 days. **The full run must go on a GPU.**

GPU estimate (assumption, not measured here): a single A100/H100 runs
MACE-small training roughly 20–50× faster than this 1.5-shared-CPU VM
for these cell sizes. That puts a step at ~0.3–0.9 s, an epoch at
~1–3.5 min, and the 100-epoch budget at ~2–6 h; with early stopping at
~30–60 epochs, expect ~1–3 h. `float32` would roughly halve that.
Request: **1 GPU, 4 CPUs, 32 GB RAM, 4 h walltime** (Slurm template).
Measure the first epoch on the GPU node and rescale before committing.

## Evaluation afterwards

`run_finetune_full.sh` runs `eval_finetuned.py` on the held-out test
set (54 frames) and prints the comparison with the frozen-foundation
baseline: **test mean |ΔE|/atom 0.167 eV, mean ΔE/atom −0.167 eV,
mean force MAE 0.278 eV/Å**. (`mace_run_train` also evaluates the test
set itself at the end of training and writes an error table.)
Report the same three numbers for the fine-tuned model, plus the
per-chemistry split, and compare against both the foundation and the
Δ-model results in `../delta-model-results.md`.
