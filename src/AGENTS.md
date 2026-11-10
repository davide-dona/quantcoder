# src

The computations of every stage, in one package named `quantcoder`. `uv sync` links it into the environment, so imports read `from quantcoder.models import load_model` and edits take effect without reinstalling. Nothing here is runnable. The stage scripts in `scripts/` call it.

The package is flat, with one module per job:

| Module | Job | Used by |
|---|---|---|
| `runs.py` | run directories, run records, JSON files | every stage |
| `models.py` | downloading and loading model weights | quantization, inference, fidelity |
| `corpus.py` | the text for calibration and fidelity, and its split | quantization, fidelity |
| `benchmarks.py` | EvalPlus tasks, reference outputs, and running tests | inference, evaluation |
| `generation.py` | building prompts and generating completions | inference |
| `outcomes.py` | classifying a tested completion | evaluation, reporting |
| `fidelity.py` | comparing next-token distributions | fidelity |
| `sweep.py` | reading the per-example records of a sweep | reporting |
| `statistics.py` | bootstrap intervals and the McNemar test | reporting |
| `tables.py` | aggregating records into tables | reporting |
| `figures.py` | drawing the figures | reporting |

## Rules

- A function receives plain typed values and returns values. It never receives a config object, never prints, and writes only to a path it was handed.
- Progress is reported through a callback argument, as in `generate_completions`.
- Anything random takes its generator as an argument.
- Do not add a function that only forwards a call to a library. The stage script makes that call itself.
- Add a module only for a new job. A function that extends an existing job goes into that job's module.

## Per module

`runs.py`:

- `open_run` yields a `<run_id>.partial` working directory and renames it to `<run_id>` when the stage finishes. A crash leaves only the partial directory, which the next attempt deletes.
- `write_run_record` writes `config.yaml` (the resolved config) and `run.json` (identity, command line, git revision and dirty flag, start time).
- The `identity` in `run.json` holds the choices that name a run: model, variant, method, bit width, and benchmark where it applies.
- Keep this module free of anything specific to one stage.

`models.py`:

- `load_model` takes a directory of weights, which is either a Hub snapshot from `download_weights` or the `checkpoint/` folder of a quantization run. Both go through the same call, so the reference and the quantized models run under identical code.
- A quantized checkpoint stores packed integers. Transformers expands them to dense weights of the requested dtype on the first forward pass. Inference speed and memory in use therefore say nothing about a real low-bit runtime, and no stage reports them.
- `weight_bytes` is the size reported for a variant. It counts the weight files on disk.

`corpus.py`:

- `load_corpus_split` shuffles the pinned corpus with `split_seed` and reserves the last `heldout_size` rows. Calibration draws only from the rest, and fidelity reads only the reserved rows. This separation is the guarantee that no model is scored on its own calibration text, so both stages must obtain their rows through this function.
- `draw_calibration_rows` samples from the calibration pool with the generator it is given. Two runs with the same seed and corpus config calibrate on the same rows, which is what makes methods and bit widths comparable.
- `encode_rows` renders a row as a chat exchange and tokenizes it. Calibration and fidelity both use it, so the two see text in the same format.
- Every row carries `row_id`, its position in the source file. Stages record the row ids they used.

`benchmarks.py`:

- A benchmark is known by one name, `humaneval_plus` or `mbpp_plus`, which is the config value, the directory name, and the identity in reports. This module alone translates it to the name EvalPlus uses.
- `load_problems` returns the tasks in benchmark order. `load_expected_outputs` returns the reference outputs that solutions are checked against, which EvalPlus computes once and caches in the user cache directory.
- `run_tests` runs the EvalPlus tests in parallel processes and returns a base and a plus verdict per task.
- The benchmark versions are fixed by the pinned `evalplus` package. Upgrading that package can change the tasks and invalidates every inference and evaluation run.
- A new benchmark needs a way to load its tasks and a way to test its solutions, both in this module.

`generation.py`:

- `build_prompt` builds the EvalPlus chat prompt, with the assistant turn prefilled up to an open Python code block. The wording and the stop strings come from `configs/inference.yaml` and must be the same for every variant in a comparison.
- `generate_completions` decodes greedily in batches, longest prompts first, with left padding. There is no sampling, so nothing here takes a seed.
- It returns the raw completion cut at the first stop string. Extracting the function and judging it belong to the evaluation stage.

`outcomes.py`:

- `classify_outcome` is a pure function from a completion and its verdicts to one outcome: `passed`, `failed_tests`, `timeout`, `syntax_error`, or `empty`. A task counts as passed only if it passes both the base and the plus tests.
- `OUTCOMES` is the complete list. Adding an outcome changes the columns of the report.

`fidelity.py`:

- `compare_on_sequence` takes one token sequence and returns sums over its positions: negative log-likelihood under each model in nats, KL divergence from the reference to the candidate, and the count of positions where both rank the same token first.
- It returns sums, not means, so that the caller can weigh every token equally by dividing summed values by summed positions.
- Sequences are processed one at a time, so there is no padding and no attention mask.

`sweep.py`, `statistics.py`, `tables.py`, `figures.py`:

- `sweep.py` reads every evaluation and fidelity run with a given `run_id`. `tables.py` aggregates, `statistics.py` holds the bootstrap and McNemar functions, and `figures.py` draws.
- All uncertainty is computed in `tables.py` from per-example records. Never copy an aggregate from a stage's `summary.json` into a table.
- Each variant is compared with the `bf16` variant of the same model and benchmark, paired on task id. A sweep without that reference run is an error.
- `statistics.py` functions are pure and take their random generator as an argument.
- A method keeps one color and one marker in every figure. Check any change to `figures.py` by rendering the figures and looking at them.
