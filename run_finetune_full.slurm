#!/bin/bash
#SBATCH --job-name=mace_ft_groupIV
#SBATCH --partition=YOUR_PARTITION        # <-- edit: your GPU partition
#SBATCH --account=YOUR_ACCOUNT            # <-- edit: your account/project
#SBATCH --gres=gpu:1                      # 1 GPU (A100/H100 or similar)
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00                   # see README time estimate
#SBATCH --output=mace_ft_%j.out
#SBATCH --error=mace_ft_%j.err

# Template only - edit the partition/account lines, copy dataset_clean/
# and finetune/ to the GPU machine, and set MACE_VENV to an env with
# mace-torch 0.3.17 + CUDA torch before submitting.
set -euo pipefail
cd "$(dirname "$0")"
export MACE_VENV="${MACE_VENV:-$HOME/mace-venv}"
bash run_finetune_full.sh
