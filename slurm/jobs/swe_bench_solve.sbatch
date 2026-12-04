#!/bin/bash
#SBATCH --job-name=swe_bench_solve
#SBATCH --partition=boost_usr_prod
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --output=slurm/logs/%x-%j.out
# Serves one variant and runs mini-swe-agent on every SWE-bench task, each in a Singularity sandbox in /dev/shm.
# Usage, from the repo root: sbatch slurm/jobs/swe_bench_solve.sbatch models=qwen3.5-4b quantization/method=gptq quantization/precision=w3-g128
# 27B BF16 runs on two GPUs: sbatch --gres=gpu:2 --cpus-per-task=16 --mem=240G slurm/jobs/swe_bench_solve.sbatch <variant>
set -euo pipefail
source slurm/lib/env.sh
source slurm/lib/vllm_server.sh
export TMPDIR=/dev/shm/quantcoder-$SLURM_JOB_ID
trap 'stop_vllm_server; rm -rf "$TMPDIR"' EXIT
start_vllm_server "$@"
mkdir -p "$TMPDIR"
"$VENVS/swe/bin/python" scripts/swe_bench_solve.py "endpoint.port=$PORT" "$@"
