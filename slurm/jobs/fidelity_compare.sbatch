#!/bin/bash
#SBATCH --job-name=fidelity_compare
#SBATCH --partition=boost_usr_prod
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --output=slurm/logs/%x-%j.out
# Compares one quantized variant with its BF16 baseline, one GPU each.
# Usage, from the repo root: sbatch slurm/jobs/fidelity_compare.sbatch models=qwen3.5-4b quantization/method=gptq quantization/precision=w3-g128
# 27B needs two GPUs per model: sbatch --gres=gpu:4 --cpus-per-task=32 --mem=480G slurm/jobs/fidelity_compare.sbatch <variant> 'baseline_gpus=[0,1]' 'variant_gpus=[2,3]'
set -euo pipefail
source slurm/lib/env.sh
"$VENVS/quantize/bin/python" scripts/fidelity_compare.py "$@"
