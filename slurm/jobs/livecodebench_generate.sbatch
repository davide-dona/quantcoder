#!/bin/bash
#SBATCH --job-name=livecodebench_generate
#SBATCH --partition=boost_usr_prod
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --output=slurm/logs/%x-%j.out
# Serves one variant and generates its sampled and then its greedy LiveCodeBench responses.
# Usage, from the repo root: sbatch slurm/jobs/livecodebench_generate.sbatch models=qwen3.5-4b quantization/method=gptq quantization/precision=w3-g128
# 27B BF16 runs on two GPUs: sbatch --gres=gpu:2 --cpus-per-task=16 --mem=240G slurm/jobs/livecodebench_generate.sbatch <variant>
set -euo pipefail
source slurm/lib/env.sh
source slurm/lib/vllm_server.sh
trap stop_vllm_server EXIT
start_vllm_server "$@"
for run_kind in sampled greedy; do
    "$VENVS/livecodebench/bin/python" scripts/livecodebench_generate.py "endpoint.port=$PORT" "livecodebench_run=$run_kind" "$@"
done
