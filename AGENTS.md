# quantcoder

Research code for "Towards Local Coding Agents: How Much Precision Does a Small Code LLM Really Need?". It quantizes small code LLMs to several bit widths with several methods and measures what each loses in coding ability. The questions and the experiment are defined in `docs/`. Read `docs/experiment_design.md` before changing anything that affects results.

The experiment is a chain of stages, each a script in `scripts/` that runs on its own. The scripts call one Python package, `quantcoder`, which holds the computations. `uv sync` links the package into the environment, so edits take effect without reinstalling. It is not published and has no public API. Every command runs from the repository root through the locked environment.

## Layout

| Path | Holds |
|---|---|
| `configs/` | Hydra configuration: one root file per stage and groups of interchangeable choices |
| `scripts/` | one script per stage, and `precision_sweep.sh`, which runs the whole experiment by calling them |
| `src/quantcoder/` | the package the scripts call: one module per job |
| `docs/` | research questions, experiment design, related papers |
| `outputs/` | run directories, not tracked by git |

The stages:

| Stage | Reads | Writes |
|---|---|---|
| `quantization` | a Hub model, calibration rows | a quantized checkpoint |
| `inference` | a Hub model or a quantization run, a benchmark | generated solutions |
| `evaluation` | an inference run | per-task test outcomes |
| `fidelity` | a Hub model and a quantization run of it, held-out rows | per-sequence divergence from the unquantized model |
| `reporting` | all evaluation and fidelity runs of a sweep | tables and figures |

A stage is the script `scripts/<stage>.py`, configured by `configs/<stage>.yaml`. `configs/`, `docs/`, `scripts/`, and `src/` each have their own `AGENTS.md`. Read the one next to the file you are editing.

## Commands

```sh
uv sync --locked

uv run python scripts/quantization.py model=qwen25_coder_7b method=gptq num_bits=4
uv run python scripts/inference.py model=qwen25_coder_7b benchmark=humaneval_plus quantization_run=outputs/quantization/qwen25_coder_7b/gptq-w4/<run_id>
uv run python scripts/evaluation.py inference_run=outputs/inference/humaneval_plus/qwen25_coder_7b/gptq-w4/<run_id>
uv run python scripts/fidelity.py model=qwen25_coder_7b quantization_run=outputs/quantization/qwen25_coder_7b/gptq-w4/<run_id>
uv run python scripts/reporting.py sweep=<run_id>

./scripts/precision_sweep.sh <sweep name>
```

Omitting `quantization_run` in the inference stage generates with the unquantized model, which is the `bf16` variant.

## Rules for every stage

- **Stages connect only through run directories.** A stage takes the path of an earlier run as a config value and never recomputes another stage's output.
- **Only a stage script reads config, prints, and decides where files go.** It unpacks the config and passes plain typed values to the functions of `quantcoder`, which return values.
- **Every value that changes a result is in a config file.** Values without a safe default are `???`, so a run without them fails at start.
- **A run directory that exists is a finished run.** Stages write through `quantcoder.runs.open_run` and skip when their run directory exists. Never write into, edit, or overwrite a finished run. To redo one, use a new `run_id`.
- **A sweep is the set of runs that share a `run_id`.** The default `run_id` is a timestamp. The experiment script passes the sweep name instead, and later stages find earlier runs by it.
- **One root seed per run.** The stage script derives a separate generator for each random purpose and passes it to the code that uses it.
- **Metrics are saved per example, aggregated later.** A stage writes one record per task or sequence. Intervals and comparisons are computed only in the reporting stage.
- **Pin every external input.** Models and datasets are loaded by revision hash. Python dependencies change only through `uv add` or `uv lock`, and `uv.lock` is committed.

## The experiment script

`scripts/precision_sweep.sh` defines the experiment through the grid it loops over: models, methods, bit widths, and benchmarks.

- Each stage call is a separate process, so GPU memory is released between runs.
- It passes the sweep name as `run_id` to every stage and finds earlier runs by globbing for it. Since stages skip finished runs, it can be restarted after a crash and continues where it stopped.
- It holds no result-changing values other than the grid, and it computes nothing itself. Everything else stays in `configs/` or in a stage.

## Working on the code

- There is no test suite. Check a change by running the affected stage on the debug model: `model=qwen25_coder_0p5b device=cpu torch_dtype=float32`, with `limit=4` for inference and small `calibration.num_samples` and `num_sequences`. Use a throwaway `run_id` and delete those runs afterwards.
- The evaluation stage executes model-generated code. Run it on the GPU machine, not on a laptop.
- Real runs need a CUDA GPU. The stages are sized for one 48 GB GPU.
- Keep each module to one job. Do not add a wrapper whose only content is a call to something else.
- Functions take keyword-only arguments after the main subject, with type hints. Strings use single quotes. Lines are at most 120 characters.
- A comment states something non-obvious about the code as it is. It never describes a change or its history.
- When a change alters what a stage computes, earlier outputs of that stage and of every stage after it are stale. Rerun them under a new `run_id` instead of mixing old and new runs in one sweep.
