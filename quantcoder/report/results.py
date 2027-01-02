import dataclasses
import math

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
        baseline: The results of its base model's BF16 baseline, or None for the baseline itself.
        memory: Its `MemoryMetrics`, the GPU memory it needs to serve one request at its full
            context.
        fidelity: Its `perplexity`, `kl_divergence` and `token_flip_rate`. The last two compare
            it with its baseline, so they are NaN for the baseline itself.
        sampled_problems: The `ProblemResults` of the sampled setup, indexed by question.
        greedy_problems: The `ProblemResults` of the greedy setup, indexed by question.
        tasks: The `TaskResults`, indexed by instance.
    """

    variant: variants.ModelVariant
    baseline: "VariantResults | None"
    memory: pd.Series
    fidelity: pd.Series
    sampled_problems: pd.DataFrame
    greedy_problems: pd.DataFrame
    tasks: pd.DataFrame

    @property
    def memory_gib(self) -> float:
        """The GPU memory the variant needs to serve one request at its full context, in GiB."""
        return self.memory["full_context_request_gib"]

    @property
    def accuracy(self) -> dict[str, pd.Series]:
        """The accuracy on each problem or task, keyed by benchmark."""
        return {
            "livecodebench": self.sampled_problems["pass@1"],
            "swe_bench": self.tasks["resolved"],
        }


@dataclasses.dataclass(frozen=True, slots=True)
class _Source:
    """Where the stages save one kind of result.

    Attributes:
        description: What the result is called in an error.
        stage: The stage that saves it.
        table: The table that holds it.
        output_name: The output of the stage that holds it, or None when a variant has one output.
        for_baseline: Whether the BF16 baseline has this result too.
    """

    description: str
    stage: outputs.Stage
    table: type[tables.Table]
    output_name: str | None = None
    for_baseline: bool = True


_SOURCES = {
    "memory": _Source(
        description="memory metrics",
        stage=outputs.Stage.SERVE,
        table=memory.MemoryMetrics,
    ),
    "fidelity": _Source(
        description="fidelity metrics",
        stage=outputs.Stage.FIDELITY_COMPARE,
        table=fidelity_metrics.FidelityMetrics,
        for_baseline=False,
    ),
    "sampled_problems": _Source(
        description="sampled LiveCodeBench results",
        stage=outputs.Stage.LIVECODEBENCH_GRADE,
        table=problem_results.ProblemResults,
        output_name="sampled",
    ),
    "greedy_problems": _Source(
        description="greedy LiveCodeBench results",
        stage=outputs.Stage.LIVECODEBENCH_GRADE,
        table=problem_results.ProblemResults,
        output_name="greedy",
    ),
    "tasks": _Source(
        description="SWE-bench results",
        stage=outputs.Stage.SWE_BENCH_GRADE,
        table=task_results.TaskResults,
    ),
}


def load_results() -> list[VariantResults]:
    """Load the results of every evaluated variant.

    Returns:
        list[VariantResults]: The results, each base model's baseline before its quantized variants.

    Raises:
        ValueError: If a variant that has some results lacks others or has unfinished SWE-bench
            tasks, or a base model lacks its BF16 baseline or any quantized variant.
    """
    evaluated_variants: dict[str, variants.ModelVariant] = {}
    # The frame of each source, keyed by variant name and then by source
    frames: dict[str, dict[str, pd.DataFrame]] = {}
    for source_name, source in _SOURCES.items():
        for output in outputs.SavedOutput.find(
            stage=source.stage,
            containing=source.table.FILE_NAME,
            output_name=source.output_name,
        ):
            name = output.variant.name
            evaluated_variants[name] = output.variant
            variant_frames = frames.setdefault(name, {})
            # A variant served more than once has one output per server, which all measure the
            # same memory, so the first is kept
            if source_name not in variant_frames:
                variant_frames[source_name] = source.table.load(output.dir).frame
    _check_complete(evaluated_variants, frames=frames)

    baselines: dict[str, VariantResults] = {}
    quantized_results = []
    for name, variant in sorted(
        evaluated_variants.items(), key=lambda item: not item[1].is_baseline
    ):
        base_model = variant.base_model.name
        result = VariantResults(
            variant=variant,
            baseline=baselines.get(base_model),
            memory=frames[name]["memory"].iloc[0],
            fidelity=_baseline_fidelity(
                base_model, evaluated_variants=evaluated_variants, frames=frames
            )
            if variant.is_baseline
            else frames[name]["fidelity"].iloc[0],
            sampled_problems=frames[name]["sampled_problems"].set_index("question_id"),
            greedy_problems=frames[name]["greedy_problems"].set_index("question_id"),
            tasks=frames[name]["tasks"].set_index("instance_id"),
        )
        if variant.is_baseline:
            baselines[base_model] = result
        else:
            quantized_results.append(result)
    return [*baselines.values(), *quantized_results]


def _baseline_fidelity(
    base_model: str,
    *,
    evaluated_variants: dict[str, variants.ModelVariant],
    frames: dict[str, dict[str, pd.DataFrame]],
) -> pd.Series:
    """Return the fidelity of a base model's baseline, whose perplexity is saved with its quantized variants."""
    # Every quantized variant is compared on the same text, so any of them gives the perplexity
    quantized_name = next(
        name
        for name, variant in evaluated_variants.items()
        if variant.base_model.name == base_model and not variant.is_baseline
    )
    return pd.Series(
        {
            "perplexity": frames[quantized_name]["fidelity"].iloc[0][
                "baseline_perplexity"
            ],
            "kl_divergence": math.nan,
            "token_flip_rate": math.nan,
        }
    )


def _check_complete(
    evaluated_variants: dict[str, variants.ModelVariant],
    *,
    frames: dict[str, dict[str, pd.DataFrame]],
) -> None:
    """Raise an error that lists every missing result."""
    if not evaluated_variants:
        raise ValueError(f"No results in {outputs.OUTPUT_ROOT}")
    gaps = [
        f"{name} has no {source.description}"
        for name, variant in sorted(evaluated_variants.items())
        for source_name, source in _SOURCES.items()
        if source_name not in frames[name]
        and (source.for_baseline or not variant.is_baseline)
    ]
    for name in sorted(evaluated_variants):
        if "tasks" not in frames[name]:
            continue
        tasks = frames[name]["tasks"]
        # A table counts every task, so each needs a grade, a finished trajectory and its requests
        is_unfinished = (tasks["outcome"] == "incomplete") | tasks[
            ["exit_reason", "input_tokens", "output_tokens"]
        ].isna().any(axis=1)
        if is_unfinished.any():
            gaps.append(f"{name} has {is_unfinished.sum()} unfinished SWE-bench tasks")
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
