# Simplification review of quantcoder

This review covers the whole repository from four angles: reuse, simplification, efficiency, and altitude, which asks whether each piece of logic lives at the right depth. Correctness bugs are out of scope, and no code has been changed. When several reviewers raised the same finding, it appears once, tagged with the angles that raised it and the reviewers' confidence.

The review does not flag conventions that Davide's skills prescribe: one schema per script, `check_complete` in each script, the `@hydra.main` boilerplate, `is_baseline` on `ModelVariant`, and the package at the repository root.

## Summary

The structural changes in section 1 give the most value. The table lists the main changes in the order the report recommends them; sections 3 to 6 hold smaller items.

| # | Change | What it touches | Confidence |
|---|---|---|---|
| [1.1](#11-one-stagerun-type-owns-the-run-layout) | One `StageRun` type owns run directories, skip checks, run records and cross-stage paths | All seven scripts, `runs.py`, `report.py` | High |
| [1.2](#12-tables-own-how-they-are-collected) | `collect_runs` takes a `Table` type; `MemoryFootprint` becomes a table | `report.py`, `tables.py`, `memory_footprint.py` | High |
| [1.3](#13-pass-config-groups-whole) | Library functions take whole config groups instead of loose fields | `corpus.py`, `problems.py`, `harness.py`, `report/baseline.py` | High |
| [1.4](#14-swe-library-functions-run-their-tool-end-to-end) | One library function per SWE tool; scripts shrink to about 30 lines | `swe/agent.py`, `swe/harness.py`, both SWE scripts | Medium-high |
| [1.5](#15-the-report-computes-measures-it-then-discards) | Summaries emit final column names; save or stop computing unread measures; settle `pass_at_ks` | `report/results.py`, `report.py`, `latex.py`, `figures.py` | High |
| [2.1](#21-quantization-groups-forced-on-stages-that-only-need-an-identity) | Downstream stages stop composing the full quantization recipe | `configs/quantization/`, seven stage configs | High |
| [2.3](#23-session-makes-the-server-know-its-client) | Drop the `session` knob from `serve` | `serve.yaml`, `serve.py`, `report.py` | High |
| [5.1](#5-efficiency) | Fidelity: stop building about six full-vocabulary fp32 tensors per sequence | `sequence_comparisons.py` | High |
| [5.2](#5-efficiency) | LiveCodeBench: filter problems by date before building them | `livecodebench/problems.py` | High |
| [5.3](#5-efficiency) | LiveCodeBench: overlap phases and save answers before testing | `scripts/livecodebench.py` | Medium-high |

## 1. Structural changes

### 1.1 One `StageRun` type owns the run layout

*Raised by: reuse, simplification, altitude. Confidence: high.*

**Problem.** Every stage script builds its run directory by hand and repeats the same setup:

- Each script joins `Path(config.output_root) / "<stage>" / variant.name [/ extra]`: `scripts/quantize.py:53`, `upload.py:34-35`, `livecodebench.py:58-66`, `swe_agent.py:49-52`, `swe_harness.py:41-51`, `fidelity.py:61-64`, `serve.py:56-62`.
- Six scripts repeat the skip block `if run_dir.exists(): print(...); return` and the closing `print(f"Run directory: ...")`.
- All seven call `write_run_record(stage="<stage>", resolved_config=OmegaConf.to_yaml(config, resolve=True), ...)`: fidelity:92, livecodebench:95, quantize:91, serve:67, swe_agent:58, swe_harness:57, upload:44.
- Consumers rebuild the layouts of the stages that produce their inputs. `swe_harness.py:41-47` builds `swe_agent/<v>/trajectories/preds.json`, `upload.py:34,52` builds `quantize/<v>/checkpoint`, and `report.py:61-86` lists every stage directory again.
- Scripts declare the extra identity fields `decoding` and `session` as ad-hoc dicts (`livecodebench.py:96-99`, `serve.py:68`), and `report.py:64,91` declares their dtypes again.
- In `runs.py`, `open_run` and `resume_run` (lines 65-101) differ in one line, which decides whether `.partial` is wiped. Three places know the `.partial` convention (lines 78, 98 and 29).

**Cost.** Each stage name is written about three times and each cross-stage path twice. Renaming a stage or the `trajectories` folder silently breaks the next stage. The copies have already drifted: `livecodebench.py:57` says "avoid re-running the same comparison".

**Proposal.**

- **Heavier.** Add a `StageRun` type to `runs.py`, built by `StageRun.of(output_root=..., stage=..., variant=..., **extra_identity)`. It exposes `.dir`, `.is_finished`, and the context managers `.open()` and `.resume()`, which write the run record themselves and take the `DictConfig` rather than YAML. The extra identity fields and their dtypes are declared once on `StageRun`, and `finished_runs` and `collect_runs` read them from there. One private helper owns the `.partial` suffix.
- **Either way.** Producers expose the paths they write. For example, `swe/agent` exposes `TRAJECTORIES_DIR` and `predictions_path(run_dir)`, and the quantize checkpoint directory name lives in a module that `upload.py` imports.
- **Lighter.** Add a function `runs.run_dir(*, output_root, stage, variant, parts=())`, make `write_run_record` take `config: DictConfig`, and replace the `open_run` / `resume_run` pair with `open_run(keep_partial: bool)`.

### 1.2 Tables own how they are collected

*Raised by: reuse, simplification, altitude. Confidence: high.*

**Problem.** `scripts/report.py:60-101` makes six `collect_runs` calls. Each passes `read=lambda run: X.load(run / X.FILE_NAME).frame` and `columns=X.COLUMNS`. Two of them also pre-filter with `[run for run in serve_runs if (run / X.FILE_NAME).exists()]` (lines 88 and 95). `MemoryFootprint` is not a `Table`, so the report wraps it by hand with `asdict` (lines 96-98). Its `save` and `load` (`serving/memory_footprint.py:34,46`) re-implement `runs.write_json` and `runs.read_json`, and its `COLUMNS` (lines 18-22) restate the dataclass fields.

Two related repetitions:

- `T(pd.DataFrame(rows, columns=list(T.COLUMNS)))` appears four times: `tables.py:95`, `sequence_comparisons.py:68`, `outcomes.py:48`, `workflows.py:55`.
- `outcomes.py:38`, `workflows.py:44` and `serve.py:96` call `json.loads(path.read_text())` where `read_json` exists.

**Proposal.**

- Change the signature to `collect_runs(stage_dir, *, table: type[Table], identity_columns)`. It lists finished runs, skips runs that lack `table.FILE_NAME`, and calls `table.load`.
- `MemoryFootprint` implements the same interface as a one-row JSON table, using `write_json` and `read_json`, and derives `COLUMNS` from `dataclasses.fields`.
- A `Table.from_rows(rows)` classmethod replaces the four `T(pd.DataFrame(...))` calls.
- The three `json.loads(path.read_text())` calls use `read_json`.

**Caveat.** The JSON helpers live in `runs.py`, which is about run directories. If they become shared, they belong in a module named for JSON files.

### 1.3 Pass config groups whole

*Raised by: reuse, simplification, altitude. Confidence: high (hydra-config rule 1).*

**Problem.** Several library functions take loose fields that the scripts unpack from a config group:

- `corpus.py:6-42`: `calibration_pool` and `heldout_rows` take four loose fields, which `quantize.py:65-70` and `fidelity.py:75-80` unpack from `config.corpus`.
- `livecodebench/problems.py:8` takes a directory and dates, while `livecodebench.py:69-82` runs `snapshot_download` and `date.fromisoformat`. The download also bypasses `hub.py`, which owns Hub downloads.
- `swe/harness.py:5`: `run_evaluation_command(dataset_name, split, ...)` takes the `swe_bench` fields loose, while `agent_overrides` takes the whole group.
- `report.py:106-110` rebuilds `config.bootstrap` as a dict and splats it into `report/baseline.py:10`.

**Proposal.** Pass the groups whole:

- `calibration_pool(corpus=config.corpus)` and `heldout_rows(corpus=config.corpus)`.
- `load_problems(problems=config.problems)`, which downloads and parses the dates itself.
- `run_evaluation(swe_bench=config.swe_bench, ...)`.
- `differences_to_baseline(..., bootstrap=config.bootstrap)`, with `BootstrapConfig` moved to `quantcoder/config.py`.

### 1.4 SWE library functions run their tool end to end

*Raised by: simplification, altitude. Confidence: medium-high (ml-project rule 2).*

**Problem.** `swe/agent.py` exposes the pieces `agent_overrides`, `run_batch_command` and `checkout_environment`, and `scripts/swe_agent.py:65-87` assembles them: it dumps the YAML, builds the command, merges the environment and runs the subprocess. The script resolves `agent.checkout` twice (lines 79 and 96). In the harness, `report_path` (`swe/harness.py:48`) works only because `swe_harness.py:72` runs the subprocess with `cwd=work_dir`, and the script passes `run_id` to two functions.

**Proposal.** Write one function per tool:

- `agent.run_batch(agent=..., swe_bench=..., decoding=..., served_model_name=..., api_base=..., tokenizer_id=..., work_dir=...) -> Workflows`
- `harness.evaluate_patches(swe_bench=..., predictions_path=..., max_workers=..., timeout_s=..., run_id=..., work_dir=...) -> Outcomes`

These are functions rather than classes, since they share no state. Each script shrinks to about 30 lines.

### 1.5 The report computes measures it then discards

*Raised by: simplification, altitude. Confidence: high.*

**Problem.** In `quantcoder/report/results.py:7-37,65-106`, measures are computed, renamed and dropped in several places:

- The summaries compute `mean_output_chars`, `share_*`, `mean_api_calls`, `mean_input_tokens`, `mean_wall_clock_s`, `mean_environment_s`, `num_tasks` and `flip_rate`. The filter `if column in VARIANT_RESULTS_COLUMNS` silently drops them.
- `VARIANT_RESULTS_COLUMNS` carries `loaded_weights_gib`, `top1_agreement`, `lcb_pass@5`, `lcb_output_tokens`, `swe_output_tokens` and `swe_model_s`, which no table or figure reads. The results frame is never saved.
- Each measure has two names, such as `pass@1_difference` renamed to `lcb_delta` and `mean_steps` renamed to `swe_steps`, and `_flip_measures` renames again.
- `report.yaml:9` sets `pass_at_ks: [1, 5]`, but `results.py:15-16,73-74`, `report.py:115`, `latex.py:57` and `figures.py:29` hard-code pass@1 and pass@5.

**Cost.** Changing `pass_at_ks` silently drops columns. The measures that answer RQ3, tokens and wall-clock time, are computed but unreachable.

**Proposal.**

- The summary and baseline functions emit the final column names, and the rename maps are deleted.
- Then either save the results frame, for example as `report/results.parquet`, so the RQ3 measures are reachable, or stop computing the unread measures.
- For `pass_at_ks`, either derive the columns from it, or delete the knob and fix pass@1 and pass@5 in the results schema. Deleting is simpler, since the paper's tables are fixed.

## 2. Configuration

### 2.1 Quantization groups forced on stages that only need an identity

*Raised by: simplification, altitude. Confidence: high (hydra-config rule 2).*

**Problem.** `configs/quantization/method/{gptq,awq}.yaml:4,13,17` interpolate `${quantization.layers.ignore}` and `${quantization.precision.*}`. As a result, serve, livecodebench, both SWE stages, upload and fidelity compose `/quantization/layers` and the full recipe with its llm-compressor `_target_`s, although they need only the method name and precision to name the variant.

**Cost.** The same four defaults lines appear in seven stage files, and `output_root: str = MISSING` appears in eight schemas.

**Proposal.**

- **Heavier.** `quantize.py` builds the recipe in code through a package function `recipe_of(method, precision, layers)`. `quantization/method` holds only the name and settings, and downstream stages compose only `method` and `precision`. This bends the layout in plan.md, where a method config holds the method with its settings.
- **Lighter.** Fold `ignore` into `quantization/method/_defaults.yaml`, so the `layers` group disappears.
- **Optional.** Add a `configs/stages/_variant.yaml` that composes the shared groups. One reviewer considered a `StageConfig` base dataclass for `output_root`; another rejected it as against the one-schema-per-script rule.

### 2.2 `max_input_tokens` is derived but stored as a knob

*Raised by: altitude. Confidence: high.*

**Problem.** `swe_agent.yaml:22` sets `max_input_tokens: 57344`, which equals `vllm.max_model_len` (65536, `serving/vllm.yaml:4`) minus `max_output_tokens` (8192). `swe_agent` does not compose the vLLM config, so nothing ties the three values together. The two clients also address the server differently: `livecodebench.yaml:9` composes all of `/serving/vllm` to read the host and port, while `swe_agent` takes a raw `api_base`.

**Proposal.**

- Move `max_model_len` into a small group, for example `serving/context`, composed by `serve` and `swe_agent`, and compute `max_input_tokens` in `agent_overrides`.
- Give both clients one way to address the server: either an endpoint group, or `api_base` in both.

### 2.3 `session` makes the server know its client

*Raised by: altitude. Confidence: high.*

**Problem.** `serve.yaml:15` declares `session: ???`. `serve.py:60,68` nest the run under the session, and `report.py:91,124` filter on `session == "swe_agent"`.

**Cost.** A typo in the session name silently empties the SWE token and model-time columns, through the left join in `swe/summary.py:52`. The request log of the LiveCodeBench session is never read, and `MemoryFootprint` is written once per session and then deduplicated (`report.py:93-101`).

**Proposal.** Drop `session`. The join on `(variant, prompt_key)` in `swe/summary.py` already separates the requests of the two clients.

### 2.4 The LiveCodeBench run kind is spread over three knobs

*Raised by: altitude. Confidence: medium-high.*

**Problem.** `livecodebench.yaml:14` sets `num_samples: 10`. The greedy run needs `serving/decoding=greedy num_samples=1` on the command line, and `report.yaml:11-12` selects runs by decoding name.

**Cost.** A greedy run with 10 samples, or a renamed decoding file, is accepted and then mixed into or dropped from the report.

**Proposal.** Add a `livecodebench/run/{sampled,greedy}.yaml` group that sets the decoding and `num_samples` together and puts the run kind in the run identity. The report selects runs by kind.

### 2.5 GPU placement is entered by hand per variant

*Raised by: altitude. Confidence: medium.*

**Problem.** `serving/vllm.yaml:6` sets `tensor_parallel_size: 1`, and `fidelity.yaml:17-18` sets `reference_gpus` and `candidate_gpus` by hand. Meanwhile plan.md says that 27B BF16, and any variant that does not fit on one GPU, uses two GPUs.

**Proposal.**

- **Heavier.** Derive the GPU count from the safetensors size plus the cache estimate, next to `MemoryFootprint`.
- **Lighter.** Put the GPU count on the model config.

## 3. Smaller duplications

Confidence is in parentheses after each item.

- **The base `WeightSource` is rebuilt in three scripts** (high). `WeightSource(repo_id=config.model.hf_id, revision=config.model.revision)` appears at `fidelity.py:67`, `quantize.py:61` and `serve.py:51`. Either let `ModelVariant.from_config` keep it as `variant.base_weights`, or add `WeightSource.from_config(model)`.
- **Scripts hold checkpoint knowledge** (medium). `serve.py:94-100` parses `config.json["text_config"]` to build a `MemoryFootprint`; make this `MemoryFootprint.of(weights_dir=..., loaded_weights_gib=..., max_model_len=...)`. Two loading recipes exist, `_load(..., decompress=...)` in `fidelity.py:132-147` and another in `quantize.py:101-104`. A package module, for example `checkpoints.py`, could load a checkpoint and decompress it when it has a `quantization_config`.
- **Baseline pairing is duplicated** (medium). `differences_to_baseline` and `flips_against_baseline` (`report/baseline.py:10-119`) both filter the quantized rows, find `_baseline_of`, and inner-align on the task, but group by different keys. One private generator yielding `(variant, variant_values, baseline_values)` serves both.
- **`_IDENTITY_COLUMNS = list(ModelVariant.IDENTITY_COLUMNS)` is repeated in four modules** (high, small). It appears in `fidelity/summary.py:6`, `livecodebench/summary.py:6`, `swe/summary.py:5` and `report/baseline.py:7`, and inline at `results.py:64`. Use the class constant directly. Also, `model_variants.py:20-27` and `:83-90` spell the same six keys twice; build `identity()` from `IDENTITY_COLUMNS`.
- **`livecodebench_table` and `swe_bench_table` are one function** (medium, low value). The two in `report/latex.py:46-79` differ only in the headline column and the prefix.
- **Model display names are hard-coded** (medium). `report/display.py:6-10` holds `MODEL_NAMES`, and `figures.py:10` holds the colors. Put `display_name` on the model config.
- **The server URL is rebuilt** (medium). `server.py:116` rebuilds `http://{host}:{port}` instead of sharing a helper with `base_url` (line 17).

## 4. Library reuse

- **`_pass_at_k`** (`livecodebench/summary.py:9-29`) re-implements `lcb_runner.evaluation.pass_k_utils.estimate_pass_at_k`, which is the same estimator at the pinned revision 28fef95. **Caveat:** reusing it ties the report stage more tightly to the LiveCodeBench environment, which the report already imports through `answers.py`. Decide how to split the environments first.
- **`paired_bootstrap_interval`** (`report/baseline.py:122-148`) is a hand-written percentile bootstrap, which `scipy.stats.bootstrap(..., method="percentile")` provides. **Caveat:** the intervals will change slightly, because the resampling differs.

## 5. Efficiency

1. **Fidelity builds about six full-vocabulary fp32 tensors per sequence** (high).
   - *Problem.* In `benchmarks/fidelity/sequence_comparisons.py:78-89,107-108`, each sequence produces two fp32 `log_softmax` outputs of size P×V, about 1.2-2 GB each, an fp32 copy across GPUs, and three more P×V temporaries for the KL divergence. The peak is about 6-10 GB per sequence, close to the 60 GiB limit.
   - *Proposal.* Compute the candidate's argmax and NLL on its own device. Move the logits across in bf16 and upcast afterward. Use `F.kl_div(..., log_target=True, reduction="sum")`. Optionally chunk P by about 256. Read the scalars with one `torch.stack(...).tolist()`.
2. **LiveCodeBench builds every problem before the date filter** (high, verified against lcb_runner).
   - *Problem.* In `livecodebench/problems.py:27-38`, `CodeGenerationProblem.__post_init__` decodes and unpickles the private tests for all ~1000 problems to keep 131, and does so on each of the 42 invocations.
   - *Proposal.* Filter the raw JSON on `contest_date` first, then build only the kept rows.
3. **LiveCodeBench phases run strictly in sequence** (medium-high).
   - *Problem.* In `scripts/livecodebench.py:109-127`, the GPU sits idle while 1310 answers are tested, and the greedy run starts only after the sampled one. Since `open_run` wipes `.partial`, a crash in `evaluate_answers` discards hours of generation.
   - *Proposal.* Run the sampled and greedy runs concurrently against one server, and save the raw answers before testing them, or make testing its own stage.
4. **The BF16 reference is reloaded for each of the six quantized variants** (high cost, medium value).
   - *Problem.* `scripts/fidelity.py:101-112` performs six loads, 6 × 54 GB for 27B, and six identical reference passes.
   - *Proposal.* Heavier: run one invocation per base model that keeps the reference loaded, which breaks the one-run-per-variant layout. Lighter: accept the cost. Caching the reference logits is not viable, since they take hundreds of GB.
5. **`agent.num_workers: 8` likely leaves the GPU idle** (medium).
   - *Problem.* `configs/stages/swe_agent.yaml` sets 8 workers.
   - *Proposal.* Raise the count as far as Docker allows, and hold it fixed across all 21 variants, because concurrency affects `model_s`. Optionally, run `swe_harness` for variant N while `swe_agent` runs variant N+1; this inflates `environment_s`.
6. **Trajectory parsing is serial** (medium).
   - *Problem.* `swe/workflows.py:43-53,85-89` parses several GB of `.traj` files per variant on one core, and regex-scans whole `.info.log` files to find two timestamps.
   - *Proposal.* Parse with a `ProcessPoolExecutor`, and read only the first and last lines of each log.

Low value at this scale:

- `report.py:111-114` computes `problem_scores` twice.
- `tables.py:94` could use `pd.read_json(lines=True)`.
- `request_log.py:111-114` opens the log file once per request on vLLM's event loop.
- `server.py:133` polls the health endpoint every 5 s.

No long-lived closure captures a large scope.

## 6. Saved values nobody reads

- `run_facts.json` and `upload.json` are never read. `run_facts.json` is written by `quantize.py:125` and `livecodebench.py:129` and holds `answering_seconds`, `quantization_seconds`, `checkpoint_bytes` and the calibration indices; `upload.json` is written by `upload.py:56`. Fold them into the run record's `environment` or drop them, unless the paper reports quantization time or checkpoint size.
- `serve.py:70,77` record `weights_repo` and `tensor_parallel_size` in `environment`, which duplicates the resolved `config.yaml`.
- Comments that narrate steps in scripts, such as "# Build the model variant from the config", add nothing.

## Considered and not proposed

- A decorator folding `check_complete` and `ModelVariant.from_config`: it hides the script's choices (ml-project rule 2).
- A generic per-variant groupby helper for the summary modules: each aggregation differs.
- Recording the GPU inside `write_run_record`: the SWE stages run without torch.
- Deriving `swe_agent.num_tasks: 500` from the dataset: the value doubles as an explicit completeness bar.
- Moving `prompt_key` out of serving: it is a generic conversation key.
