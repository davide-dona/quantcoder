import functools
import pathlib
from collections.abc import Sequence

from quantcoder.benchmarks.swe_bench import trajectories
from quantcoder.report import names, results, statistics
from quantcoder.report.tables import latex, variants_table


def write_scores_table(
    variant_results: list[results.VariantResults],
    *,
    bootstrap: statistics.Bootstrap,
    path: pathlib.Path,
) -> None:
    """Write the SWE-bench accuracy, the verdicts that flip from BF16's, and the number of patches with each outcome.

    Args:
        variant_results: The variants of the rows.
        bootstrap: Estimates the intervals.
        path: The `.tex` file written.
    """
    variants_table.write_variants_table(
        variant_results,
        cells=functools.partial(_score_cells, bootstrap=bootstrap),
        path=path,
    )


def write_workflow_table(
    variant_results: list[results.VariantResults],
    *,
    loop_min_repeated_tool_calls: int,
    path: pathlib.Path,
) -> None:
    """Write how the agent's trajectories end and fail on SWE-bench, for every variant.

    Every cell is a number of tasks, out of the same tasks for every variant.

    Args:
        variant_results: The variants of the rows.
        loop_min_repeated_tool_calls: The fewest repeated tool calls in a trajectory that count
            as a loop.
        path: The `.tex` file written.
    """

    def cells(result: results.VariantResults) -> dict[latex.Header, str]:
        tasks = result.tasks
        is_empty_submission = (tasks["exit_reason"] == "submit") & (
            tasks["outcome"] == "empty_patch"
        )
        return {
            **_workflow_cells(
                result,
                exit_reasons=trajectories.EXIT_REASONS,
                loop_min_repeated_tool_calls=loop_min_repeated_tool_calls,
            ),
            latex.Header(name="Empty\nsubmission", group="Tasks with"): latex.number(
                is_empty_submission.sum(), digits=0
            ),
        }

    variants_table.write_variants_table(variant_results, cells=cells, path=path)


def write_base_model_workflow_table(
    variant_results: list[results.VariantResults],
    *,
    loop_min_repeated_tool_calls: int,
    path: pathlib.Path,
) -> None:
    """Write how the agent's trajectories end and fail on SWE-bench, and how many resolve their task, for the variants of one base model.

    Every cell is a number of tasks, out of the same tasks for every variant.

    Args:
        variant_results: The variants of the rows, all of one base model, which the table does
            not name.
        loop_min_repeated_tool_calls: The fewest repeated tool calls in a trajectory that count
            as a loop.
        path: The `.tex` file written.

    Raises:
        ValueError: If a task ended for the reason `other`, which has no column.
    """
    for result in variant_results:
        if (result.tasks["exit_reason"] == "other").any():
            raise ValueError(
                f"{path.name} has no column for the tasks of {result.variant.name} that ended for another reason"
            )

    def cells(result: results.VariantResults) -> dict[latex.Header, str]:
        return {
            **_workflow_cells(
                result,
                exit_reasons=[
                    reason for reason in trajectories.EXIT_REASONS if reason != "other"
                ],
                loop_min_repeated_tool_calls=loop_min_repeated_tool_calls,
            ),
            latex.Header("Resolved"): latex.number(
                result.tasks["resolved"].sum(), digits=0
            ),
        }

    variants_table.write_variants_table(
        variant_results, cells=cells, path=path, with_model=False
    )


def write_effort_table(
    variant_results: list[results.VariantResults], *, path: pathlib.Path
) -> None:
    """Write the mean effort of the agent per SWE-bench task, over every task.

    Args:
        variant_results: The variants of the rows.
        path: The `.tex` file written.
    """
    variants_table.write_variants_table(variant_results, cells=_effort_cells, path=path)


def _score_cells(
    result: results.VariantResults, *, bootstrap: statistics.Bootstrap
) -> dict[latex.Header, str]:
    """Write the accuracy, flips and patch outcomes of one variant."""
    return {
        latex.Header(f"{names.METRIC_NAMES['accuracy']}\n(\\%)"): latex.percent(
            bootstrap.mean(result.accuracy["swe_bench"])
        ),
        **variants_table.flip_cells(
            result,
            verdicts=lambda result: result.accuracy["swe_bench"],
            group="Flips (\\%)",
        ),
        **{
            latex.Header(name=name, group="Patch outcome (tasks)"): latex.number(
                (result.tasks["outcome"] == outcome).sum(), digits=0
            )
            for outcome, name in names.PATCH_OUTCOME_NAMES.items()
        },
    }


def _workflow_cells(
    result: results.VariantResults,
    *,
    exit_reasons: Sequence[str],
    loop_min_repeated_tool_calls: int,
) -> dict[latex.Header, str]:
    """Write the number of tasks of one variant that end for each reason, that loop, and that have a malformed call."""
    tasks = result.tasks
    has_loop = tasks["num_repeated_tool_calls"] >= loop_min_repeated_tool_calls
    has_malformed_call = tasks["num_malformed_tool_calls"] > 0
    return {
        **{
            latex.Header(
                name=names.EXIT_REASON_NAMES[reason].replace(" ", "\n"),
                group="Exit reason",
            ): latex.number((tasks["exit_reason"] == reason).sum(), digits=0)
            for reason in exit_reasons
        },
        latex.Header(name="Loop", group="Tasks with"): latex.number(
            has_loop.sum(), digits=0
        ),
        latex.Header(name="Malformed\ncall", group="Tasks with"): latex.number(
            has_malformed_call.sum(), digits=0
        ),
    }


def _effort_cells(result: results.VariantResults) -> dict[latex.Header, str]:
    """Write the mean requests, tool calls and tokens per task of one variant."""
    tasks = result.tasks
    return {
        latex.Header("Model\nrequests"): latex.number(
            tasks["num_model_requests"].mean(), digits=1
        ),
        latex.Header("Tool\ncalls"): latex.number(
            tasks["num_tool_calls"].mean(), digits=1
        ),
        latex.Header("Input\ntokens (M)"): latex.number(
            tasks["input_tokens"].mean(), digits=2, factor=1e-6
        ),
        latex.Header("Output\ntokens (k)"): latex.number(
            tasks["output_tokens"].mean(), digits=1, factor=1e-3
        ),
    }
