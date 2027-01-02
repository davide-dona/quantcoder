import dataclasses

import pandas as pd

from quantcoder import variants
from quantcoder.benchmarks.livecodebench import outcomes, problem_results
from quantcoder.benchmarks.swe_bench import trajectories
from quantcoder.report import names, results, statistics


@dataclasses.dataclass(frozen=True, slots=True)
class FidelitySummary:
    """How closely a variant follows its BF16 on the held-out text.

    Attributes:
        perplexity: The perplexity of the text under the variant.
        kl_divergence: The KL divergence from BF16, in nats, or None for BF16 itself.
        token_flip_rate: The share of predictions whose first-ranked token differs from
            BF16's, or None for BF16 itself.
    """

    perplexity: float
    kl_divergence: float | None
    token_flip_rate: float | None


@dataclasses.dataclass(frozen=True, slots=True)
class LiveCodeBenchSummary:
    """How a variant does on LiveCodeBench.

    Attributes:
        accuracy_difference: The paired difference of `accuracy` to BF16, or None for BF16 itself.
        pass_at_k: The mean pass@k of the sampled setup, keyed by k.
        flips: The greedy verdicts that flip from BF16's, or None for BF16 itself.
        outcome_shares: The share of the sampled generations with each of `OUTCOMES`.
    """

    accuracy_difference: statistics.Estimate | None
    pass_at_k: dict[int, statistics.Estimate]
    flips: statistics.Flips | None
    outcome_shares: dict[str, float]

    @property
    def accuracy(self) -> statistics.Estimate:
        """The mean pass@1 of the sampled setup."""
        return self.pass_at_k[1]


@dataclasses.dataclass(frozen=True, slots=True)
class Effort:
    """What the agent spends on the tasks that both the variant and its BF16 submitted.

    Attributes:
        mean: The mean over those tasks, or None when there are none.
        difference: Its paired difference to BF16, or None for BF16 itself or without such tasks.
    """

    mean: float | None
    difference: statistics.Estimate | None


@dataclasses.dataclass(frozen=True, slots=True)
class SweBenchSummary:
    """How a variant does on SWE-bench Verified Mini.

    Attributes:
        accuracy: The share of all tasks resolved.
        accuracy_difference: Its paired difference to BF16, or None for BF16 itself.
        flips: The verdicts that flip from BF16's, or None for BF16 itself.
        exit_reason_counts: The number of trajectories with each of `EXIT_REASONS`.
        num_with_loop: The number of tasks whose trajectory loops.
        num_with_malformed_tool_call: The number of tasks with at least one malformed tool call.
        num_resolved: The number of tasks resolved.
        empty_submission_rate: The share of all tasks submitted with an empty patch.
        num_shared_submissions: The number of tasks both the variant and its BF16 submitted.
        model_requests: The requests to the model per shared submission.
        output_tokens: The tokens generated per shared submission.
    """

    accuracy: statistics.Estimate
    accuracy_difference: statistics.Estimate | None
    flips: statistics.Flips | None
    exit_reason_counts: dict[str, int]
    num_with_loop: int
    num_with_malformed_tool_call: int
    num_resolved: int
    empty_submission_rate: float
    num_shared_submissions: int
    model_requests: Effort
    output_tokens: Effort

    @property
    def exit_reason_shares(self) -> dict[str, float]:
        """The share of the finished trajectories with each of `EXIT_REASONS`."""
        num_finished = sum(self.exit_reason_counts.values())
        return {
            reason: count / num_finished
            for reason, count in self.exit_reason_counts.items()
        }


@dataclasses.dataclass(frozen=True, slots=True)
class VariantSummary:
    """Everything the report says about one variant.

    Attributes:
        variant: The variant.
        memory_gib: The GPU memory it needs to serve one request at its full context, in GiB.
        fidelity: How closely it follows its BF16.
        livecodebench: How it does on LiveCodeBench.
        swe_bench: How it does on SWE-bench Verified Mini.
    """

    variant: variants.ModelVariant
    memory_gib: float
    fidelity: FidelitySummary
    livecodebench: LiveCodeBenchSummary
    swe_bench: SweBenchSummary


@dataclasses.dataclass
class VariantPair:
    """Two variants compared with each other, by name."""

    larger: str
    smaller: str


@dataclasses.dataclass(frozen=True, slots=True)
class PairComparison:
    """Two variants with their paired accuracy differences, the larger model minus the smaller."""

    larger: results.VariantResults
    smaller: results.VariantResults
    livecodebench_difference: statistics.Estimate
    swe_bench_difference: statistics.Estimate


def summarize_variants(
    variant_results: dict[str, results.VariantResults],
    *,
    loop_min_repeated_tool_calls: int,
    bootstrap: statistics.Bootstrap,
) -> list[VariantSummary]:
    """Summarize the results of every variant, each quantized one compared with its BF16.

    Args:
        variant_results: The results of every variant, keyed by its name.
        loop_min_repeated_tool_calls: The fewest repeated tool calls in a trajectory that count
            as a loop.
        bootstrap: The settings of the intervals.

    Returns:
        list[VariantSummary]: The summaries, in the order of the rows of every table.
    """
    baselines = {
        result.variant.base_model.name: result
        for result in variant_results.values()
        if result.variant.is_baseline
    }
    # Every variant of a base model reads the same text under the same baseline, so any of
    # them gives the baseline's own perplexity: take the first
    baseline_perplexities: dict[str, float] = {}
    for result in variant_results.values():
        if result.fidelity is not None:
            baseline_perplexities.setdefault(
                result.variant.base_model.name, result.fidelity["baseline_perplexity"]
            )
    summaries = []
    for result in variant_results.values():
        base_model = result.variant.base_model.name
        baseline = baselines[base_model]
        summaries.append(
            VariantSummary(
                variant=result.variant,
                memory_gib=result.memory_gib,
                fidelity=_summarize_fidelity(
                    result, baseline_perplexity=baseline_perplexities[base_model]
                ),
                livecodebench=_summarize_livecodebench(
                    result, baseline=baseline, bootstrap=bootstrap
                ),
                swe_bench=_summarize_swe_bench(
                    result,
                    baseline=baseline,
                    loop_min_repeated_tool_calls=loop_min_repeated_tool_calls,
                    bootstrap=bootstrap,
                ),
            )
        )
    return sorted(summaries, key=lambda summary: names.variant_rank(summary.variant))


def compare_pairs(
    variant_results: dict[str, results.VariantResults],
    *,
    pairs: list[VariantPair],
    bootstrap: statistics.Bootstrap,
) -> list[PairComparison]:
    """Compare the accuracy of the two variants of each pair, problem by problem and task by task.

    Args:
        variant_results: The results of every variant, keyed by its name.
        pairs: The variants compared.
        bootstrap: The settings of the intervals.

    Returns:
        list[PairComparison]: One comparison per pair, in order.

    Raises:
        ValueError: If a pair names a variant without results.
    """
    unknown_names = {
        name for pair in pairs for name in (pair.larger, pair.smaller)
    } - variant_results.keys()
    if unknown_names:
        raise ValueError(
            f"No results for these variants of the pairs: {', '.join(sorted(unknown_names))}"
        )
    comparisons = []
    for pair in pairs:
        larger, smaller = variant_results[pair.larger], variant_results[pair.smaller]
        comparisons.append(
            PairComparison(
                larger=larger,
                smaller=smaller,
                livecodebench_difference=statistics.Estimate.of_mean_difference(
                    larger.sampled_problems["pass@1"],
                    reference=smaller.sampled_problems["pass@1"],
                    bootstrap=bootstrap,
                ),
                swe_bench_difference=statistics.Estimate.of_mean_difference(
                    larger.tasks["resolved"],
                    reference=smaller.tasks["resolved"],
                    bootstrap=bootstrap,
                ),
            )
        )
    return comparisons


def _summarize_fidelity(
    result: results.VariantResults, *, baseline_perplexity: float
) -> FidelitySummary:
    """Return a variant's fidelity metrics, of which the baseline only has its perplexity."""
    if result.fidelity is None:
        return FidelitySummary(
            perplexity=baseline_perplexity, kl_divergence=None, token_flip_rate=None
        )
    return FidelitySummary(
        perplexity=result.fidelity["perplexity"],
        kl_divergence=result.fidelity["kl_divergence"],
        token_flip_rate=result.fidelity["token_flip_rate"],
    )


def _summarize_livecodebench(
    result: results.VariantResults,
    *,
    baseline: results.VariantResults,
    bootstrap: statistics.Bootstrap,
) -> LiveCodeBenchSummary:
    """Summarize a variant's LiveCodeBench results."""
    sampled = result.sampled_problems
    is_baseline = result.variant.is_baseline
    pass_at_k = {
        k: statistics.Estimate.of_mean(sampled[f"pass@{k}"], bootstrap=bootstrap)
        for k in problem_results.PASS_AT_KS
    }
    return LiveCodeBenchSummary(
        accuracy_difference=None
        if is_baseline
        else statistics.Estimate.of_mean_difference(
            sampled["pass@1"],
            reference=baseline.sampled_problems["pass@1"],
            bootstrap=bootstrap,
        ),
        pass_at_k=pass_at_k,
        # With one generation per problem, pass@1 is the problem's pass or fail verdict
        flips=None
        if is_baseline
        else statistics.Flips.of_verdicts(
            result.greedy_problems["pass@1"],
            reference=baseline.greedy_problems["pass@1"],
        ),
        outcome_shares={
            outcome: sampled[f"share_outcome_{outcome}"].mean()
            for outcome in outcomes.OUTCOMES
        },
    )


def _summarize_swe_bench(
    result: results.VariantResults,
    *,
    baseline: results.VariantResults,
    loop_min_repeated_tool_calls: int,
    bootstrap: statistics.Bootstrap,
) -> SweBenchSummary:
    """Summarize a variant's SWE-bench results."""
    tasks = result.tasks
    is_baseline = result.variant.is_baseline
    submitted = _is_submitted(tasks)
    shared_tasks = tasks[
        submitted & _is_submitted(baseline.tasks).reindex(tasks.index, fill_value=False)
    ]
    # A task without a finished trajectory has no exit reason
    exit_reasons = tasks["exit_reason"].dropna()

    def effort(column: str) -> Effort:
        """Measure one kind of effort over the shared submissions."""
        return Effort(
            mean=None if shared_tasks.empty else shared_tasks[column].mean(),
            difference=None
            if is_baseline
            else statistics.Estimate.of_mean_difference(
                shared_tasks[column],
                reference=baseline.tasks[column],
                bootstrap=bootstrap,
            ),
        )

    return SweBenchSummary(
        accuracy=statistics.Estimate.of_mean(tasks["resolved"], bootstrap=bootstrap),
        accuracy_difference=None
        if is_baseline
        else statistics.Estimate.of_mean_difference(
            tasks["resolved"], reference=baseline.tasks["resolved"], bootstrap=bootstrap
        ),
        flips=None
        if is_baseline
        else statistics.Flips.of_verdicts(
            tasks["resolved"], reference=baseline.tasks["resolved"]
        ),
        exit_reason_counts={
            reason: (exit_reasons == reason).sum()
            for reason in trajectories.EXIT_REASONS
        },
        num_with_loop=(
            tasks["num_repeated_tool_calls"] >= loop_min_repeated_tool_calls
        ).sum(),
        num_with_malformed_tool_call=(tasks["num_malformed_tool_calls"] > 0).sum(),
        num_resolved=tasks["resolved"].sum(),
        empty_submission_rate=(submitted & (tasks["outcome"] == "empty_patch")).mean(),
        num_shared_submissions=len(shared_tasks),
        model_requests=effort("num_model_requests"),
        output_tokens=effort("output_tokens"),
    )


def _is_submitted(tasks: pd.DataFrame) -> pd.Series:
    """Return whether the agent submitted each task, false for one without a finished trajectory."""
    return tasks["exit_reason"].eq("submit").fillna(False).astype(bool)
