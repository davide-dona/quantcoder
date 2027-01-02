import dataclasses

import pandas as pd

from quantcoder import runs, tables, variants
from quantcoder.benchmarks.fidelity import metrics as fidelity_metrics
from quantcoder.benchmarks.livecodebench import problem_results
from quantcoder.benchmarks.swe_bench import task_results
from quantcoder.serving import memory_metrics


@dataclasses.dataclass(frozen=True, slots=True)
class VariantResults:
    """What the evaluation stages saved for one variant.

    Attributes:
        variant: The variant evaluated.
        memory_gib: The GPU memory it needs to serve one request at its full context, in GiB.
        fidelity: Its row of `FidelityMetrics`, or None for the BF16 baseline.
        sampled_problems: The `ProblemResults` of the sampled run, indexed by question.
        greedy_problems: The `ProblemResults` of the greedy run, indexed by question.
        tasks: The `TaskResults`, indexed by instance.
    """

    variant: variants.ModelVariant
    memory_gib: float
    fidelity: pd.Series | None
    sampled_problems: pd.DataFrame
    greedy_problems: pd.DataFrame
    tasks: pd.DataFrame


def load_results() -> dict[str, VariantResults]:
    """Load the results of every evaluated variant.

    Returns:
        dict[str, VariantResults]: The results, keyed by the variant's name.

    Raises:
        ValueError: If a variant that has some results lacks others, or a base model lacks its
            BF16 baseline or any quantized variant.
    """
    memory_runs = _find_runs(stage=runs.Stage.SERVE, table=memory_metrics.MemoryMetrics)
    fidelity_runs = _find_runs(
        stage=runs.Stage.FIDELITY_COMPARE, table=fidelity_metrics.FidelityMetrics
    )
    sampled_runs = _find_runs(
        stage=runs.Stage.LIVECODEBENCH_GRADE,
        table=problem_results.ProblemResults,
        run_name="sampled",
    )
    greedy_runs = _find_runs(
        stage=runs.Stage.LIVECODEBENCH_GRADE,
        table=problem_results.ProblemResults,
        run_name="greedy",
    )
    task_runs = _find_runs(
        stage=runs.Stage.SWE_BENCH_GRADE, table=task_results.TaskResults
    )
    runs_by_result = {
        "memory metrics": memory_runs,
        "fidelity metrics": fidelity_runs,
        "sampled LiveCodeBench results": sampled_runs,
        "greedy LiveCodeBench results": greedy_runs,
        "SWE-bench results": task_runs,
    }
    evaluated_variants = {
        name: run.variant
        for found_runs in runs_by_result.values()
        for name, run in found_runs.items()
    }
    _check_complete(evaluated_variants, runs_by_result=runs_by_result)
    return {
        name: VariantResults(
            variant=variant,
            memory_gib=_load_row(memory_runs[name], table=memory_metrics.MemoryMetrics)[
                "full_context_request_gib"
            ],
            fidelity=None
            if variant.is_baseline
            else _load_row(fidelity_runs[name], table=fidelity_metrics.FidelityMetrics),
            sampled_problems=problem_results.ProblemResults.load(
                sampled_runs[name].dir
            ).frame.set_index("question_id"),
            greedy_problems=problem_results.ProblemResults.load(
                greedy_runs[name].dir
            ).frame.set_index("question_id"),
            tasks=task_results.TaskResults.load(task_runs[name].dir).frame.set_index(
                "instance_id"
            ),
        )
        for name, variant in evaluated_variants.items()
    }


def _find_runs(
    *, stage: runs.Stage, table: type[tables.Table], run_name: str | None = None
) -> dict[str, runs.StageRun]:
    """Return the run of each variant that saved a table, keyed by the variant's name.

    A variant served more than once has one run per server. They measure the same memory, so
    the first is returned.
    """
    found_runs: dict[str, runs.StageRun] = {}
    for run in runs.StageRun.find(
        stage=stage, containing=table.FILE_NAME, run_name=run_name
    ):
        found_runs.setdefault(run.variant.name, run)
    return found_runs


def _check_complete(
    evaluated_variants: dict[str, variants.ModelVariant],
    *,
    runs_by_result: dict[str, dict[str, runs.StageRun]],
) -> None:
    """Raise an error that lists every missing result."""
    if not evaluated_variants:
        raise ValueError(f"No results in {runs.OUTPUT_ROOT}")
    gaps = [
        f"{name} has no {result}"
        for name, variant in sorted(evaluated_variants.items())
        for result, found_runs in runs_by_result.items()
        if name not in found_runs
        # The baseline is what fidelity is measured against
        and not (variant.is_baseline and result == "fidelity metrics")
    ]
    for base_model in sorted(
        {variant.base_model.name for variant in evaluated_variants.values()}
    ):
        has_baseline = {
            variant.is_baseline
            for variant in evaluated_variants.values()
            if variant.base_model.name == base_model
        }
        if True not in has_baseline:
            gaps.append(f"{base_model} has no results for its BF16 baseline")
        if False not in has_baseline:
            gaps.append(f"{base_model} has no results for any quantized variant")
    if gaps:
        raise ValueError("\n  ".join(["The results are incomplete:", *gaps]))


def _load_row(run: runs.StageRun, *, table: type[tables.Table]) -> pd.Series:
    """Return the only row of a table that holds one row per run."""
    return table.load(run.dir).frame.iloc[0]
