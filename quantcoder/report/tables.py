import itertools
import pathlib
from collections.abc import Callable

from quantcoder.benchmarks.livecodebench import problem_results
from quantcoder.benchmarks.swe_bench import trajectories
from quantcoder.report import latex, names, statistics, summaries


def write_fidelity_table(
    variant_summaries: list[summaries.VariantSummary], *, path: pathlib.Path
) -> None:
    """Write the fidelity to BF16 on the held-out text, with the KL divergence in thousandths of a nat.

    Args:
        variant_summaries: The variants, in the order of the rows.
        path: The `.tex` file written.
    """
    _write_variants_table(
        variant_summaries,
        columns=[
            latex.Column(
                header=names.METRIC_NAMES["perplexity"],
                cell=lambda summary: latex.number(
                    summary.fidelity.perplexity, digits=3
                ),
            ),
            latex.Column(
                header=names.METRIC_NAMES["kl_divergence"],
                cell=lambda summary: latex.number(
                    summary.fidelity.kl_divergence, digits=1, factor=1e3
                ),
            ),
            latex.Column(
                header=names.METRIC_NAMES["token_flip_rate"],
                cell=lambda summary: latex.percent(summary.fidelity.token_flip_rate),
            ),
        ],
        path=path,
    )


def write_livecodebench_table(
    variant_summaries: list[summaries.VariantSummary], *, path: pathlib.Path
) -> None:
    """Write the LiveCodeBench accuracy and pass@k, and the problems whose greedy verdict flips from BF16's.

    Args:
        variant_summaries: The variants, in the order of the rows.
        path: The `.tex` file written.
    """
    _write_variants_table(
        variant_summaries,
        columns=[
            latex.Column(
                header=names.METRIC_NAMES["accuracy"],
                cell=lambda summary: latex.percent(summary.livecodebench.accuracy),
            ),
            *(
                latex.Column(
                    header=f"pass@{k}",
                    cell=lambda summary, k=k: latex.percent(
                        summary.livecodebench.pass_at_k[k]
                    ),
                )
                for k in problem_results.PASS_AT_KS
                if k != 1
            ),
            _flips_group(lambda summary: summary.livecodebench.flips),
        ],
        path=path,
    )


def write_livecodebench_errors_table(
    variant_summaries: list[summaries.VariantSummary], *, path: pathlib.Path
) -> None:
    """Write the share of the sampled LiveCodeBench generations that are correct, and of each error.

    Args:
        variant_summaries: The variants, in the order of the rows.
        path: The `.tex` file written.
    """
    _write_variants_table(
        variant_summaries,
        columns=[
            latex.Column(
                header=names.METRIC_NAMES["accuracy"],
                cell=lambda summary: latex.percent(
                    summary.livecodebench.accuracy.value
                ),
            ),
            latex.ColumnGroup(
                header="Errors",
                columns=[
                    latex.Column(
                        header=name,
                        cell=lambda summary, outcome=outcome: latex.percent(
                            summary.livecodebench.outcome_shares[outcome]
                        ),
                    )
                    for outcome, name in names.ERROR_NAMES.items()
                ],
            ),
        ],
        path=path,
    )


def write_swe_bench_table(
    variant_summaries: list[summaries.VariantSummary], *, path: pathlib.Path
) -> None:
    """Write the SWE-bench accuracy, the verdicts that flip from BF16's, why the agent stopped, and its empty submissions.

    Args:
        variant_summaries: The variants, in the order of the rows.
        path: The `.tex` file written.
    """
    _write_variants_table(
        variant_summaries,
        columns=[
            latex.Column(
                header=names.METRIC_NAMES["accuracy"],
                cell=lambda summary: latex.percent(summary.swe_bench.accuracy),
            ),
            _flips_group(lambda summary: summary.swe_bench.flips),
            latex.ColumnGroup(
                header="Exit reason (\\%)",
                columns=[
                    latex.Column(
                        header=names.EXIT_REASON_NAMES[reason],
                        cell=lambda summary, reason=reason: latex.percent(
                            summary.swe_bench.exit_reason_shares[reason]
                        ),
                    )
                    for reason in trajectories.EXIT_REASONS
                ],
            ),
            latex.Column(
                header="Empty submission (\\%)",
                cell=lambda summary: latex.percent(
                    summary.swe_bench.empty_submission_rate
                ),
            ),
        ],
        path=path,
    )


def write_workflow_table(
    variant_summaries: list[summaries.VariantSummary],
    *,
    path: pathlib.Path,
    with_model: bool = True,
) -> None:
    """Write how the agent's trajectories fail on SWE-bench: why they stop, what goes wrong on the way, and how many resolve their task.

    Every cell is a number of tasks, out of the same 50 for every variant.

    Args:
        variant_summaries: The variants, in the order of the rows.
        path: The `.tex` file written.
        with_model: Whether the table names each row's base model. A table of a single base
            model can leave it to its caption.
    """
    _write_variants_table(
        variant_summaries,
        columns=[
            latex.ColumnGroup(
                header="Exit reason",
                columns=[
                    _count_column(
                        header=names.EXIT_REASON_NAMES[reason],
                        count=lambda summary, reason=reason: (
                            summary.swe_bench.exit_reason_counts[reason]
                        ),
                    )
                    for reason in ("submit", "format_errors", "response_timeout")
                ],
            ),
            latex.ColumnGroup(
                header="Tasks with",
                columns=[
                    _count_column(
                        header="Loop",
                        count=lambda summary: summary.swe_bench.num_with_loop,
                    ),
                    _count_column(
                        header="Malformed call",
                        count=lambda summary: (
                            summary.swe_bench.num_with_malformed_tool_call
                        ),
                    ),
                ],
            ),
            _count_column(
                header="Resolved", count=lambda summary: summary.swe_bench.num_resolved
            ),
        ],
        path=path,
        with_model=with_model,
    )


def write_effort_table(
    variant_summaries: list[summaries.VariantSummary], *, path: pathlib.Path
) -> None:
    """Write the effort of the agent on the SWE-bench tasks that both the variant and its BF16 submitted.

    Args:
        variant_summaries: The variants, in the order of the rows.
        path: The `.tex` file written.
    """
    _write_variants_table(
        variant_summaries,
        columns=[
            _count_column(
                header="Shared tasks",
                count=lambda summary: summary.swe_bench.num_shared_submissions,
            ),
            _effort_group(
                header="Model requests",
                effort=lambda summary: summary.swe_bench.model_requests,
            ),
            _effort_group(
                header="Output tokens (k)",
                effort=lambda summary: summary.swe_bench.output_tokens,
                factor=1e-3,
            ),
        ],
        path=path,
    )


def write_pairs_table(
    comparisons: list[summaries.PairComparison], *, path: pathlib.Path
) -> None:
    """Write the memory and the paired accuracy differences of each pair of variants.

    Args:
        comparisons: The pairs, in the order of the rows.
        path: The `.tex` file written.
    """
    latex.write_table(
        path=path,
        label_headers=["Larger", "Smaller"],
        columns=[
            latex.ColumnGroup(
                header="Memory (GiB)",
                columns=[
                    latex.Column(
                        header="Larger",
                        cell=lambda pair: latex.number(
                            pair.larger.memory_gib, digits=1
                        ),
                    ),
                    latex.Column(
                        header="Smaller",
                        cell=lambda pair: latex.number(
                            pair.smaller.memory_gib, digits=1
                        ),
                    ),
                ],
            ),
            latex.ColumnGroup(
                header="$\\Delta$ accuracy (pp)",
                columns=[
                    latex.Column(
                        header=names.BENCHMARK_NAMES["livecodebench"],
                        cell=lambda pair: latex.percent(pair.livecodebench_difference),
                    ),
                    latex.Column(
                        header=names.BENCHMARK_NAMES["swe_bench"],
                        cell=lambda pair: latex.percent(pair.swe_bench_difference),
                    ),
                ],
            ),
        ],
        blocks=[
            [
                latex.Row(
                    labels=[
                        names.variant_name(pair.larger.variant),
                        names.variant_name(pair.smaller.variant),
                    ],
                    item=pair,
                )
                for pair in comparisons
            ]
        ],
    )


def _write_variants_table(
    variant_summaries: list[summaries.VariantSummary],
    *,
    columns: list[latex.Column | latex.ColumnGroup],
    path: pathlib.Path,
    with_model: bool = True,
) -> None:
    """Write a table with one row per variant and one block of rows per base model."""
    blocks = []
    for base_model, group in itertools.groupby(
        variant_summaries, key=lambda summary: summary.variant.base_model.name
    ):
        block_summaries = list(group)
        # `\multirow` needs the `multirow` package, and centers the name on its block.
        model_cell = rf"\multirow{{{len(block_summaries)}}}{{*}}{{{names.MODEL_NAMES[base_model]}}}"
        blocks.append(
            [
                latex.Row(
                    labels=[
                        *([model_cell if index == 0 else ""] if with_model else []),
                        *_precision_labels(summary),
                    ],
                    item=summary,
                )
                for index, summary in enumerate(block_summaries)
            ]
        )
    latex.write_table(
        path=path,
        label_headers=[*(["Model"] if with_model else []), "Precision", "Method"],
        columns=columns,
        blocks=blocks,
    )


def _precision_labels(summary: summaries.VariantSummary) -> list[str]:
    """Return the precision and method of a variant, such as `W4` and `GPTQ`."""
    quantization = summary.variant.quantization
    method = names.METHOD_NAMES[quantization.method]
    if summary.variant.is_baseline:
        return [method, latex.EMPTY]
    return [names.precision_name(quantization.bits), method]


def _count_column(
    *, header: str, count: Callable[[summaries.VariantSummary], int]
) -> latex.Column:
    """Return a column that writes a whole number."""
    return latex.Column(
        header=header, cell=lambda summary: latex.number(count(summary), digits=0)
    )


def _flips_group(
    flips: Callable[[summaries.VariantSummary], statistics.Flips | None],
) -> latex.ColumnGroup:
    """Return the columns of the verdicts that flip from BF16's, in each direction."""
    return latex.ColumnGroup(
        header="Flips (\\%)",
        columns=[
            latex.Column(
                header="To fail",
                cell=lambda summary: latex.percent(
                    flips(summary).to_fail if flips(summary) else None
                ),
            ),
            latex.Column(
                header="To pass",
                cell=lambda summary: latex.percent(
                    flips(summary).to_pass if flips(summary) else None
                ),
            ),
        ],
    )


def _effort_group(
    *,
    header: str,
    effort: Callable[[summaries.VariantSummary], summaries.Effort],
    factor: float = 1.0,
) -> latex.ColumnGroup:
    """Return the columns of an effort's mean and of its difference to BF16, written in `factor`."""
    return latex.ColumnGroup(
        header=header,
        columns=[
            latex.Column(
                header="Mean",
                cell=lambda summary: latex.number(
                    effort(summary).mean, digits=1, factor=factor
                ),
            ),
            latex.Column(
                header="$\\Delta$ BF16",
                cell=lambda summary: latex.estimate(
                    effort(summary).difference, digits=1, factor=factor
                ),
            ),
        ],
    )
