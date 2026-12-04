#!/bin/bash
#SBATCH --job-name=swe_bench_images_sif
#SBATCH --partition=lrd_all_serial
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=30G
#SBATCH --output=slurm/logs/%x-%j.out
# Converts the image of every SWE-bench task to a SIF file, and caches the task dataset for the offline solve jobs. Run after setup; a resubmission skips the converted images.
# Usage, from the repo root: sbatch slurm/jobs/swe_bench_images_sif.sbatch
set -euo pipefail
source slurm/lib/env.sh
export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0
"$VENVS/swe/bin/python" slurm/lib/swe_bench_images_sif.py
