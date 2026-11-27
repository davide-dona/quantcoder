# Towards Local Coding Agents: How Much Precision Does a Small Code LLM Really Need?

Open-source agent harnesses are freely available, so what keeps a coding agent off consumer hardware is the model. Quantization shrinks a model by storing each weight in fewer bits. This project measures how far that can go for small code LLMs before they stop writing correct code.

- [Plan](docs/plan.md)
- [Future works](docs/future_works.md)

## Running the study

Each stage is one script in `scripts/` with its own Hydra config in `configs/stages/`. The config groups it composes are organized by concern: `models`, `quantization/` (method, precision and the layers left in BF16), `corpus` (the calibration corpus and the rows it holds out), `serving/` (vLLM and decoding), `livecodebench` (the benchmark release and its date window) and `hf_repo` (the repo that holds the quantized variants). A variant is chosen by `models` (`qwen3.5-4b`, `qwen3.5-9b`, `qwen3.5-27b`), `quantization/method` (`bf16`, `gptq`, `awq`) and `quantization/precision` (`w8-g128`, `w4-g128`, `w3-g128`, or `none` for BF16). Every stage writes to `outputs/<stage>/<variant>/`, and a directory there is always a finished run.

The tools pin incompatible libraries, so each runs in its own environment, one per dependency group in `pyproject.toml`:

```bash
for group in quantize serve livecodebench swe; do
  UV_PROJECT_ENVIRONMENT=.venv-$group uv sync --frozen --no-default-groups --group $group
done
```

| Stage | Script | Environment | Machine |
|---|---|---|---|
| Quantize | `quantize.py` | `quantize` | quantization GPU |
| Upload to the variants repo | `upload.py` | `quantize` | the machine holding the checkpoint |
| Serve with vLLM | `serve.py` | `serve` | A100 64GB |
| LiveCodeBench | `run_livecodebench.py` | `livecodebench` | same node as the server |
| SWE-agent | `run_swe_agent.py` | `swe` | Docker machine, tunnel to the server |
| SWE-bench harness | `evaluate_swe.py` | `swe` | Docker machine |
| KL divergence | `fidelity.py` | `quantize` | A100 64GB, 2 or 4 GPUs |
| Paper tables and figure | `report.py` | any | anywhere |

For example, to serve a variant and run both LiveCodeBench runs against it:

```bash
UV_PROJECT_ENVIRONMENT=.venv-serve uv run --no-default-groups --group serve \
  python scripts/serve.py session=livecodebench models=qwen3.5-9b quantization/method=gptq quantization/precision=w4-g128 &
UV_PROJECT_ENVIRONMENT=.venv-livecodebench uv run --no-default-groups --group livecodebench \
  python scripts/run_livecodebench.py models=qwen3.5-9b quantization/method=gptq quantization/precision=w4-g128
UV_PROJECT_ENVIRONMENT=.venv-livecodebench uv run --no-default-groups --group livecodebench \
  python scripts/run_livecodebench.py models=qwen3.5-9b quantization/method=gptq quantization/precision=w4-g128 \
  serving/decoding=greedy num_samples=1
```

SWE-agent runs from a checkout at the commit pinned in `pyproject.toml`, given as `agent.checkout`. Running `run_swe_agent.py` again resumes an interrupted batch.

## Linting

Ruff lints and formats the code. It lives in the default `dev` group, which the stage environments leave out.

```bash
uv run ruff check .
uv run ruff format .
```
