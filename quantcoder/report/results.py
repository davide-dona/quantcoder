import dataclasses

import pandas as pd

from quantcoder import outputs, tables, variants
from quantcoder.benchmarks.fidelity import metrics as fidelity_metrics
from quantcoder.benchmarks.livecodebench import problem_results
from quantcoder.benchmarks.swe_bench import task_results
from quantcoder.serving import memory


@dataclasses.dataclass(frozen=True, slots=True)
class VariantResults:
    """What the evaluation stages saved for one variant.

    Attributes:
        variant: The variant evaluated.
        memory_gib: The GPU memory it needs to serve one request at its full context, in GiB.
        fidelity: Its row of `FidelityMetrics`, or None for the BF16 baseline.
        sampled_problems: The `ProblemResults` of the sampled setup, indexed by question.
        greedy_problems: The `ProblemResults` of the greedy setup, indexed by question.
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
    memory_outputs = _find_outputs(
        stage=outputs.Stage.SERVE, table=memory.MemoryMetrics
    )
    fidelity_outputs = _find_outputs(
        stage=outputs.Stage.FIDELITY_COMPARE, table=fidelity_metrics.FidelityMetrics
    )
    sampled_outputs = _find_outputs(
        stage=outputs.Stage.LIVECODEBENCH_GRADE,
        table=problem_results.ProblemResults,
        output_name="sampled",
    )
    greedy_outputs = _find_outputs(
        stage=outputs.Stage.LIVECODEBENCH_GRADE,
        table=problem_results.ProblemResults,
        output_name="greedy",
    )
    task_outputs = _find_outputs(
        stage=outputs.Stage.SWE_BENCH_GRADE, table=task_results.TaskResults
    )
    outputs_by_result = {
        "memory metrics": memory_outputs,
        "fidelity metrics": fidelity_outputs,
        "sampled LiveCodeBench results": sampled_outputs,
        "greedy LiveCodeBench results": greedy_outputs,
        "SWE-bench results": task_outputs,
    }
    evaluated_variants = {
        name: output.variant
        for found_outputs in outputs_by_result.values()
        for name, output in found_outputs.items()
    }
    _check_complete(evaluated_variants, outputs_by_result=outputs_by_result)
    return {
        name: VariantResults(
            variant=variant,
            memory_gib=_load_row(memory_outputs[name], table=memory.MemoryMetrics)[
                "full_context_request_gib"
            ],
            fidelity=None
            if variant.is_baseline
            else _load_row(
                fidelity_outputs[name], table=fidelity_metrics.FidelityMetrics
            ),
            sampled_problems=problem_results.ProblemResults.load(
                sampled_outputs[name].dir
            ).frame.set_index("question_id"),
            greedy_problems=problem_results.ProblemResults.load(
                greedy_outputs[name].dir
            ).frame.set_index("question_id"),
            tasks=task_results.TaskResults.load(task_outputs[name].dir).frame.set_index(
                "instance_id"
            ),
        )
        for name, variant in evaluated_variants.items()
    }


def _find_outputs(
    *, stage: outputs.Stage, table: type[tables.Table], output_name: str | None = None
) -> dict[str, outputs.SavedOutput]:
    """Return the output of each variant that holds a table, keyed by the variant's name.

    A variant served more than once has one output per server. They measure the same memory, so
    the first is returned.
    """
    found_outputs: dict[str, outputs.SavedOutput] = {}
    for output in outputs.SavedOutput.find(
        stage=stage, containing=table.FILE_NAME, output_name=output_name
    ):
        found_outputs.setdefault(output.variant.name, output)
    return found_outputs


def _check_complete(
    evaluated_variants: dict[str, variants.ModelVariant],
    *,
    outputs_by_result: dict[str, dict[str, outputs.SavedOutput]],
) -> None:
    """Raise an error that lists every missing result."""
    if not evaluated_variants:
        raise ValueError(f"No results in {outputs.OUTPUT_ROOT}")
    gaps = [
        f"{name} has no {result}"
        for name, variant in sorted(evaluated_variants.items())
        for result, found_outputs in outputs_by_result.items()
        if name not in found_outputs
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


def _load_row(output: outputs.SavedOutput, *, table: type[tables.Table]) -> pd.Series:
    """Return the only row of a table that holds one row per output."""
    return table.load(output.dir).frame.iloc[0]
