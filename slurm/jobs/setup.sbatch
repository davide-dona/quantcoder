#!/bin/bash
#SBATCH --job-name=setup
#SBATCH --partition=lrd_all_serial
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=30G
#SBATCH --output=slurm/logs/%x-%j.out
# Builds one venv per dependency group the Leonardo jobs use, then downloads every model, corpus and problem set they read offline.
# Usage, from the repo root: sbatch slurm/jobs/setup.sbatch
set -euo pipefail
source slurm/lib/env.sh
export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 TRANSFORMERS_OFFLINE=0
export HF_HUB_DISABLE_XET=1
for group in quantize serve livecodebench swe; do
    UV_PROJECT_ENVIRONMENT="$VENVS/$group" uv sync --frozen --no-default-groups --group "$group"
done
"$VENVS/quantize/bin/python" slurm/lib/prefetch.py weights corpus
"$VENVS/livecodebench/bin/python" slurm/lib/prefetch.py livecodebench_problems
