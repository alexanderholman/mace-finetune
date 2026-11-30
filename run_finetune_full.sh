#!/bin/bash
# Full fine-tune run — MACE-MP-0 small on the cleaned group-IV set.
# Intended for a GPU node (HPC). Do NOT run the full 100-epoch job on
# the small CPU-only VM: ~45-70 min/epoch there (see README).
#
# Usage on HPC:
#   1. Copy ~/workspace/mace-test/dataset_clean/ and this finetune/
#      directory to the GPU machine, keeping the same relative layout
#      (finetune.yaml uses absolute paths - edit train/valid/test_file
#      if the location differs, or override them on the command line).
#   2. Set MACE_VENV to a venv/conda env with mace-torch 0.3.17
#      (same major version as here) and torch with CUDA.
#   3. sbatch run_finetune_full.slurm   (or run this script directly
#      on an interactive GPU node)
#
# After training, this script evaluates the fine-tuned model on the
# held-out test set and prints the comparison with the frozen-foundation
# baseline (test: mean |dE|/atom 0.167 eV, mean dE/atom -0.167 eV,
# mean force MAE 0.278 eV/A).
set -euo pipefail
cd "$(dirname "$0")"

VENV="${MACE_VENV:-/home/hatch/workspace/mace-test/.venv}"
if [ -x "$VENV/bin/mace_run_train" ]; then
  MACE_RUN="$VENV/bin/mace_run_train"
  PY="$VENV/bin/python"
else
  MACE_RUN="mace_run_train"   # fall back to PATH (e.g. conda env)
  PY="python"
fi

echo "== fine-tune: MACE-MP-0 small, naive protocol, 470 train frames =="
"$MACE_RUN" --config finetune.yaml

# The trained model is <name>.model under run_full/ (model_dir).
MODEL=$(find run_full -name "*.model" -type f | head -n 1)
echo "== trained model: $MODEL =="
"$PY" eval_finetuned.py "$MODEL" finetuned_eval_test.json
echo "== done. Compare finetuned_eval_test.json with"
echo "   ../foundation_eval_all.json (foundation baseline) and with"
echo "   the Delta-model results in ../delta-model-results.md =="
