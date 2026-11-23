# Towards Local Coding Agents: How Much Precision Does a Small Code LLM Really Need?

Open-source agent harnesses are freely available, so what keeps a coding agent off consumer hardware is the model. Quantization shrinks a model by storing each weight in fewer bits. This project measures how far that can go for small code LLMs before they stop writing correct code.

We quantize Qwen2.5-Coder-7B-Instruct, Qwen2.5-Coder-3B-Instruct, and Qwen2.5-Coder-1.5B-Instruct to 8, 4, 3, and 2 bits with three methods (RTN, GPTQ, AWQ) and compare each result with the unquantized model on HumanEval+ and MBPP+, and on how closely its next-token predictions match the original's.

- [Research questions](docs/research_questions.md)
- [Experiment design](docs/experiment_design.md)
- [Related papers](docs/papers/README.md)

## Stages

Five stages, each a script in `scripts/` with its own config in `configs/`. The scripts call the `quantcoder` package in `src/`, which holds the computations. `scripts/precision_sweep.sh` chains the stages into the experiment. A stage reads the run directory of the stage before it and writes its own under `outputs/`.

```text
quantization ──> inference ──> evaluation ──┐
      │                                     ├──> reporting
      └────────> fidelity ──────────────────┘
```

| Stage | What it does | GPU |
|---|---|---|
| `quantization` | quantizes a model with one method at one bit width | yes |
| `inference` | generates one solution per benchmark task | yes |
| `evaluation` | runs the benchmark tests on the generated solutions | no |
| `fidelity` | compares next-token predictions with the unquantized model on held-out code | yes |
| `reporting` | builds tables with confidence intervals and figures for a sweep | no |

## Running

Install the locked environment, then run the whole sweep under a name of your choice:

```sh
uv sync --locked
./scripts/precision_sweep.sh <sweep name>
```

The script skips runs that already finished, so it can be restarted. Results appear in `outputs/reporting/<sweep name>/`.

Stages can also be run one at a time:

```sh
uv run python scripts/quantization.py model=qwen25_coder_7b method=gptq num_bits=4
uv run python scripts/inference.py model=qwen25_coder_7b benchmark=humaneval_plus \
    quantization_run=outputs/quantization/qwen25_coder_7b/gptq-w4/<run_id>
uv run python scripts/evaluation.py inference_run=outputs/inference/humaneval_plus/qwen25_coder_7b/gptq-w4/<run_id>
uv run python scripts/fidelity.py model=qwen25_coder_7b \
    quantization_run=outputs/quantization/qwen25_coder_7b/gptq-w4/<run_id>
uv run python scripts/reporting.py sweep=<run_id>
```

Running the inference stage without `quantization_run` evaluates the unquantized model.

The evaluation stage executes model-generated code. Run it on a machine where that is acceptable.

## Reproducibility

- Models and datasets are loaded by pinned revision, and Python dependencies come from `uv.lock`.
- Every run directory contains the resolved config, the command line, and the git revision that produced it.
- Every stage saves one record per task or sequence, so each reported number can be recomputed from the files in `outputs/`.

Conventions for changing the code are in [AGENTS.md](AGENTS.md).
