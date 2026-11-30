# Towards Local Coding Agents: How Much Precision Does a Small Code LLM Really Need?

Open-source agent harnesses are freely available, so what keeps a coding agent off consumer hardware is the model. Quantization shrinks a model by storing each weight in fewer bits. This project measures how far that can go for small code LLMs before they stop writing correct code.

- [Plan](docs/plan.md)
- [Future works](docs/future_works.md)

## Running the study

Each stage is one script in `scripts/` with its own Hydra config in `configs/stages/`. The config groups it composes are organized by concern: `models`, `quantization/` (method with its settings and the layers it leaves in BF16, and precision), `corpus` (the calibration corpus and the rows it holds out), `serving/` (vLLM, the endpoint clients reach, the context length and decoding), `chat_template` (the thinking mode every stage renders prompts with), `livecodebench_problems` (the benchmark release and its date window), `livecodebench_run` (the sampled pass@k run or the greedy flips run, each with its decoding and samples per problem), `swe_bench` (the dataset the agent and the harness share) and `hf_repo` (the repo that holds the quantized variants). Every value a run uses is set in these YAML files: the schemas in the scripts hold only types, and a stage stops before any work if a value is missing. A variant is chosen by `models` (`qwen3.5-4b`, `qwen3.5-9b`, `qwen3.5-27b`), `quantization/method` (`bf16`, `gptq`, `awq`) and `quantization/precision` (`w8-g128`, `w4-g128`, `w3-g128`, or `none` for BF16). Every stage writes to `outputs/<stage>/<variant>/` (LiveCodeBench adds the run kind, serve a timestamp per server start), and a directory there is always a finished run. `quantcoder/runs/pipeline.py` declares this layout.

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
| LiveCodeBench | `livecodebench.py` | `livecodebench` | same node as the server |
| SWE-agent | `swe_agent.py` | `swe` | Docker machine, tunnel to the server |
| SWE-bench harness | `swe_harness.py` | `swe` | Docker machine |
| Fidelity to BF16 | `fidelity.py` | `quantize` | A100 64GB, 2 or 4 GPUs |
| Results of every variant | `results.py` | any | anywhere |
| Paper tables and figure | `report.py` | any | anywhere |

A LiveCodeBench run that crashes while testing keeps its answers, and running it again tests them without sampling again. For example, to serve a variant and run both LiveCodeBench runs against it at once:

```bash
UV_PROJECT_ENVIRONMENT=.venv-serve uv run --no-default-groups --group serve \
  python scripts/serve.py models=qwen3.5-9b quantization/method=gptq quantization/precision=w4-g128 &
UV_PROJECT_ENVIRONMENT=.venv-livecodebench uv run --no-default-groups --group livecodebench \
  python scripts/livecodebench.py models=qwen3.5-9b quantization/method=gptq quantization/precision=w4-g128 &
sampled=$!
UV_PROJECT_ENVIRONMENT=.venv-livecodebench uv run --no-default-groups --group livecodebench \
  python scripts/livecodebench.py models=qwen3.5-9b quantization/method=gptq quantization/precision=w4-g128 \
  livecodebench_run=greedy
wait $sampled
```

SWE-agent runs from a checkout at the commit pinned in `pyproject.toml`, given as `agent.checkout`, and reaches the server at `endpoint`, by default `127.0.0.1:8000`, the local end of a tunnel to the server. The checkout is machine-specific, so it is given on the command line. A variant whose weights and context do not fit on one GPU, such as 27B in BF16, is served with `vllm.tensor_parallel_size=2`, and its fidelity run gets two GPUs per model through `reference_gpus` and `candidate_gpus`. Running `swe_agent.py` again resumes an interrupted batch.

## Linting

Ruff lints and formats the code. It lives in the default `dev` group, which the stage environments leave out.

```bash
uv run ruff check .
uv run ruff format .
```
