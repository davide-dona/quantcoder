#!/bin/bash
#SBATCH --job-name=upload
#SBATCH --partition=lrd_all_serial
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=slurm/logs/%x-%j.out
# Uploads one quantized variant to its branch of the variants repo, with the HF_TOKEN of the submitting shell.
# Usage, from the repo root: set -a; source slurm/.env; set +a; sbatch slurm/jobs/upload.sbatch models=qwen3.5-4b quantization/method=awq quantization/precision=w8-g128
set -euo pipefail
source slurm/lib/env.sh
export HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1
"$VENVS/quantize/bin/python" scripts/upload.py "$@"
