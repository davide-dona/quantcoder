#!/bin/bash
#SBATCH --job-name=quantize
#SBATCH --partition=boost_usr_prod
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --output=slurm/logs/%x-%j.out
# Quantizes one variant on one GPU.
# Usage, from the repo root: sbatch slurm/jobs/quantize.sbatch models=qwen3.5-4b quantization/method=awq quantization/precision=w8-g128
set -euo pipefail
source slurm/lib/env.sh
"$VENVS/quantize/bin/python" scripts/quantize.py "$@"
