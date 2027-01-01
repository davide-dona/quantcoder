# Towards Local Coding Agents: How Much Precision Does a Small Code LLM Really Need?

This repository holds the code of a study on quantization, which stores the weights of a model in fewer bits so that it fits in less GPU memory. The study quantizes Qwen3.5 at 4B, 9B and 27B parameters to 8, 4 and 3 bits with two methods, GPTQ and AWQ. It then measures how much coding and agentic ability each quantized model loses against its original 16-bit weights (BF16).

The report is in [quantcoder-report](https://github.com/davide-dona/quantcoder-report), and the quantized models are on Hugging Face at `446f6e6e79/quantcoder`, one branch per model.

## Setup

The code needs [uv](https://docs.astral.sh/uv/) and Python 3.12. Clone the repository with its submodule, which holds LiveCodeBench:

```bash
git clone --recurse-submodules https://github.com/davide-dona/quantcoder
cd quantcoder
```

The tools behind the stages pin incompatible versions of PyTorch and Transformers, so each stage names the dependency group it runs in. `uv run --frozen` installs that group with the locked versions before it starts the script.

## Running the study

Every command runs from the repository root and handles one model. `model` picks the base model (`qwen3.5-4b`, `qwen3.5-9b` or `qwen3.5-27b`), and `quantization=gptq` or `quantization=awq` with `quantization.bits` picks how it is quantized. The serving and benchmark stages use the BF16 model when no quantization is given.

### 1. Quantize

These stages quantize a model on a GPU, publish it to Hugging Face, and compare its next-token predictions with the BF16 model's on code text that was not used for quantization:

```bash
uv run --frozen --group quantize scripts/quantize.py model=qwen3.5-9b quantization=gptq quantization.bits=4
uv run --frozen scripts/upload.py model=qwen3.5-9b quantization=gptq quantization.bits=4
uv run --frozen --group quantize scripts/fidelity_compare.py model=qwen3.5-9b quantization=gptq quantization.bits=4
```

The serving and comparison stages download the quantized model from the Hugging Face repository named in `quantcoder/hub/checkpoints.py`. To publish your own models, change that name first.

### 2. Serve

The benchmarks send their requests to a vLLM server, which runs until it is stopped:

```bash
uv run --frozen --group serve scripts/serve.py model=qwen3.5-9b quantization=gptq quantization.bits=4
```

The 27B model in BF16 needs two GPUs, set with `vllm.tensor_parallel_size=2`.

### 3. Run the benchmarks

LiveCodeBench asks for the solution of a programming problem in a single generation. It runs twice per model: `sampled` draws ten generations per problem and gives the accuracy, and `greedy` draws one and shows which problems change verdict against BF16.

```bash
uv run --frozen --group livecodebench scripts/livecodebench_generate.py model=qwen3.5-9b quantization=gptq quantization.bits=4 livecodebench_generation=sampled
uv run --frozen --group livecodebench scripts/livecodebench_grade.py model=qwen3.5-9b quantization=gptq quantization.bits=4 livecodebench_generation=sampled
```

SWE-bench Verified Mini gives an agent 50 real GitHub issues to fix. The agent runs each task in a Singularity container, and the grading harness needs Docker:

```bash
uv run --frozen --group swe scripts/swe_bench_solve.py model=qwen3.5-9b quantization=gptq quantization.bits=4
uv run --frozen --group swe scripts/swe_bench_grade.py model=qwen3.5-9b quantization=gptq quantization.bits=4
```

The grading stage reads token counts from the server's log in `outputs/serve/`, so copy that folder over when the server ran on another machine.

### 4. Write the report

This stage writes every table and figure of the report from the results of all models:

```bash
uv run --frozen scripts/report.py
```

## Outputs

Each stage writes to `outputs/<stage>/<model>/`, and the report to `outputs/report/`. Next to its results, a run keeps the full config it used in `config.yaml`, and the command, code revision and tool versions in `run.json`. A stage skips a model it already finished, and a run that crashed starts over. If the finished run used other settings, the stage stops and lists the differences instead. Settings that only change how a run executes, such as `num_workers`, are not compared.

The settings are in `configs/`, with one file per stage in `configs/stages/`. Every other file or folder there has the name of the setting it fills: `model=qwen3.5-9b` picks `configs/model/qwen3.5-9b.yaml`, and the code reads it as `config.model`. Any setting can be changed on the command line, as `quantization.bits` is above.

## Limits on reproducibility

- The token counts of a SWE-bench task add up all requests logged for that model and task. Before solving the tasks again with the same model, move its folder out of `outputs/serve/`, or the old requests are counted too.

## License

The code is released under the [Apache License 2.0](LICENSE).
