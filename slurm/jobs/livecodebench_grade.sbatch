#!/bin/bash
#SBATCH --job-name=livecodebench_grade
#SBATCH --partition=lrd_all_serial
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=30G
#SBATCH --output=slurm/logs/%x-%j.out
# Grades one variant's sampled and then its greedy LiveCodeBench responses, with the same cores and workers for every variant.
# Usage, from the repo root: sbatch slurm/jobs/livecodebench_grade.sbatch models=qwen3.5-4b quantization/method=gptq quantization/precision=w3-g128
set -euo pipefail
source slurm/lib/env.sh
for run_kind in sampled greedy; do
    "$VENVS/livecodebench/bin/python" scripts/livecodebench_grade.py "livecodebench_run=$run_kind" "$@"
done
