#!/usr/bin/env bash
# Run the precision sweep: every model as bf16 and quantized by every method at every bit width,
# scored on every benchmark. Finished runs are skipped, so the script can be restarted after a crash.
#
# Usage, from the repository root: ./scripts/precision_sweep.sh <sweep name>
set -euo pipefail

sweep=${1:?usage: ./scripts/precision_sweep.sh <sweep name>}
models=(qwen25_coder_7b qwen25_coder_1p5b)
benchmarks=(humaneval_plus mbpp_plus)
# "<method> <bits>". 8 bits is close to lossless, so only the data-free method runs there.
variants=("rtn 8" "rtn 4" "rtn 3" "rtn 2" "gptq 4" "gptq 3" "gptq 2" "awq 4" "awq 3" "awq 2")

for model in "${models[@]}"; do
  for variant in "${variants[@]}"; do
    read -r method bits <<< "$variant"
    uv run python scripts/quantization.py model="$model" method="$method" num_bits="$bits" run_id="$sweep"
  done

  for quantization_run in outputs/quantization/"$model"/*/"$sweep"; do
    uv run python scripts/fidelity.py model="$model" quantization_run="$quantization_run" run_id="$sweep"
  done

  for benchmark in "${benchmarks[@]}"; do
    uv run python scripts/inference.py model="$model" benchmark="$benchmark" run_id="$sweep"
    for quantization_run in outputs/quantization/"$model"/*/"$sweep"; do
      uv run python scripts/inference.py model="$model" benchmark="$benchmark" \
        quantization_run="$quantization_run" run_id="$sweep"
    done
  done
done

for inference_run in outputs/inference/*/*/*/"$sweep"; do
  uv run python scripts/evaluation.py inference_run="$inference_run" run_id="$sweep"
done

uv run python scripts/reporting.py sweep="$sweep"
