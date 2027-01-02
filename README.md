# Towards Local Coding Agents: How Much Precision Does a Small Code LLM Really Need?

Code of a study on how much coding and agentic ability Qwen3.5 (4B, 9B and 27B) loses when its 16-bit weights (BF16) are quantized to 8, 4 and 3 bits with GPTQ and AWQ. Each model is evaluated on LiveCodeBench and SWE-bench Verified Mini.

The report is in [quantcoder-report](https://github.com/davide-dona/quantcoder-report), and the quantized models are on [Hugging Face](https://huggingface.co/446f6e6e79/quantcoder), one branch per model.

## Setup

The project needs [uv](https://docs.astral.sh/uv/), which installs the dependencies of each command when it runs. LiveCodeBench is a git submodule, so clone with it:

```bash
git clone --recurse-submodules https://github.com/davide-dona/quantcoder
cd quantcoder
```

## Reproducing the results

The commands use the 9B model quantized to 4 bits with GPTQ. Change `model` to `qwen3.5-4b` or `qwen3.5-27b`, `quantization` to `awq`, and `quantization.bits` to 8 or 3 for the others. For the BF16 model, run steps 3 and 4 without the two quantization settings. Results are written to `outputs/`.

### 1. Quantize (optional)

The next steps download our quantized models from Hugging Face. To quantize a model yourself, run this command and add `local_weights=true` to steps 2 and 3:

```bash
uv run --frozen --group quantize scripts/quantize.py model=qwen3.5-9b quantization=gptq quantization.bits=4
```

### 2. Compare with BF16

Measure how far the next-token predictions of the quantized model move from those of BF16. For the 27B model, which needs two GPUs in BF16, add `baseline_gpus=[0,1]`, quoted in zsh.

```bash
uv run --frozen --group quantize scripts/fidelity_compare.py model=qwen3.5-9b quantization=gptq quantization.bits=4
```

### 3. Serve

Start the vLLM server and keep it running during step 4. For the 27B model in BF16, add `vllm.tensor_parallel_size=2`.

```bash
uv run --frozen --group serve scripts/serve.py model=qwen3.5-9b quantization=gptq quantization.bits=4
```

### 4. Run the benchmarks

For LiveCodeBench, run both commands a second time with `livecodebench_generation=greedy`:

```bash
uv run --frozen --group livecodebench scripts/livecodebench_generate.py model=qwen3.5-9b quantization=gptq quantization.bits=4
uv run --frozen --group livecodebench scripts/livecodebench_grade.py model=qwen3.5-9b quantization=gptq quantization.bits=4
```

SWE-bench needs Singularity to solve the tasks and Docker to grade them. Grading counts tokens from the server logs in `outputs/serve/`: copy them over if the server ran on another machine, and move a model's old logs away before solving its tasks again.

```bash
uv run --frozen --group swe scripts/swe_bench_solve.py model=qwen3.5-9b quantization=gptq quantization.bits=4
uv run --frozen --group swe scripts/swe_bench_grade.py model=qwen3.5-9b quantization=gptq quantization.bits=4
```

### 5. Build the tables and figures

Once every model is evaluated, write the tables and figures of the report to `outputs/report/`:

```bash
uv run --frozen scripts/report.py
```

## License

The code is released under the [Apache License 2.0](LICENSE).
