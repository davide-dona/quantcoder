# scripts

The runnable files: one script per stage, and `precision_sweep.sh`, which chains the stages into the experiment.

A stage script is started with `uv run python scripts/<stage>.py` from the repository root and configured by `configs/<stage>.yaml`. It wires the stage together and holds no computation of its own. Computations live in `src/quantcoder/`.

## What every stage script does

1. Build the run directory path from the stage name, the identity, and `run_id`. If it exists, print that the run is complete and return.
2. Open it with `open_run` and call `write_run_record` first, so a crashed run still shows what it was.
3. Do the work by calling functions, passing config values as keyword arguments. Never pass the config object itself.
4. Write one `.jsonl` file with a record per example and a `summary.json` with the aggregates.

| Stage | Run directory under `outputs/` | Main files |
|---|---|---|
| `quantization` | `quantization/<model>/<method>-w<bits>/<run_id>/` | `checkpoint/`, `summary.json` |
| `inference` | `inference/<benchmark>/<model>/<variant>/<run_id>/` | `samples.jsonl`, `summary.json` |
| `evaluation` | `evaluation/<benchmark>/<model>/<variant>/<run_id>/` | `results.jsonl`, `summary.json` |
| `fidelity` | `fidelity/<model>/<variant>/<run_id>/` | `sequences.jsonl`, `summary.json` |
| `reporting` | `reporting/<sweep>/<run_id>/` | `benchmarks.csv`, `fidelity.csv`, figures |

## Rules

- Only a stage script reads the config, prints, and decides where files go.
- A stage script calls llm-compressor, EvalPlus, Transformers, and Hydra directly where one call does the job. Logic that needs more than that goes into a function in `src/quantcoder/`.
- A stage script never imports another script.
- A later stage reads the identity of the run it consumes with `read_identity` and copies it into its own. It never rebuilds an identity by parsing a path.
- The tokenizer always comes from the Hub revision of the model, since quantization does not change it.

## Per stage

`quantization.py`:

- It instantiates the recipe from `configs/method/` and hands it to llm-compressor's `oneshot`. The method is data, so a new method needs only a recipe file, unless llm-compressor does not provide it.
- The corpus is loaded only when a modifier of the recipe sets `requires_calibration_data`.
- The model is loaded on the CPU, and llm-compressor moves one layer at a time to the GPU.
- The unquantized reference is not a quantization run.

`inference.py`:

- It names the variant `bf16` when `quantization_run` is null. Otherwise the identity comes from the quantization run, and the stage refuses a run that quantized a different model than `model`.
- `limit` exists for debugging. A run with a limit must never share a `run_id` with a sweep.

`evaluation.py`:

- It takes the benchmark from the identity of the inference run, never from its own config.
- Before testing, it runs one reference solution through the EvalPlus sandbox and stops if it does not pass, because a sandbox that fails to start reports every solution as a timeout. On macOS the EvalPlus memory limit cannot be set, so the probe fails unless `EVALPLUS_MAX_MEMORY_BYTES=-1` is exported.
- It executes model-generated code under the EvalPlus guard, which is not a security sandbox.

`fidelity.py`:

- It stops if its corpus config differs from the one saved in the quantization run, because the held-out rows could then overlap the calibration rows.

`reporting.py`:

- It collects every run whose `run_id` equals `sweep`. It can be rerun while a sweep is in progress, and each run gets a new timestamped directory.

`precision_sweep.sh` is described in the `AGENTS.md` at the repository root.
