import pandas as pd

from quantcoder.benchmarks import summaries
from quantcoder.benchmarks.swe_bench import trajectories


def summarize_tasks(
    tasks: pd.DataFrame,
    *,
    loop_min_repeated_tool_calls: int,
    bootstrap: summaries.Bootstrap,
) -> pd.DataFrame:
    """Return each variant's SWE-bench Verified Mini metrics: how often it solves a task, how its trajectories fail and the effort of those it submits.

    Args:
        tasks: One row per variant and task, with the identity columns and the task results.
        loop_min_repeated_tool_calls: The fewest repeated tool calls in a trajectory that count as a loop.
        bootstrap: The settings of the intervals.

    Returns:
        pd.DataFrame: One row per variant, with the identity columns, the accuracy,
            which is the share of all tasks resolved, the share of tasks that flip from
            BF16's verdict in each direction, the share and the number of tasks with each exit
            reason, the number of tasks with a loop, with a malformed tool call and resolved,
            the share of empty submissions, and the number of shared submissions, which are
            the tasks both the variant and its BF16 submitted, with the mean model requests
            and output tokens over them. The accuracy and the two means have their interval
            and difference to BF16.
    """
    return summaries.summarize(
        _with_task_conditions(
            tasks, loop_min_repeated_tool_calls=loop_min_repeated_tool_calls
        ),
        unit_column="instance_id",
        metrics=[
            summaries.Mean(column="resolved", name="accuracy", compared=True),
            summaries.Flips("resolved"),
            *(
                summaries.Mean(
                    column=f"stopped_by_{reason}", name=f"share_exit_reason_{reason}"
                )
                for reason in trajectories.EXIT_REASONS
            ),
            *(
                summaries.Count(
                    column=f"stopped_by_{reason}", name=f"num_exit_reason_{reason}"
                )
                for reason in trajectories.EXIT_REASONS
            ),
            summaries.Count(column="has_loop", name="num_tasks_with_loop"),
            summaries.Count(
                column="has_malformed_tool_call",
                name="num_tasks_with_malformed_tool_call",
            ),
            summaries.Count(column="resolved", name="num_resolved"),
            summaries.Mean(column="empty_submission", name="empty_submission_rate"),
            summaries.Count(column="shared_submission", name="num_shared_submissions"),
            summaries.Mean(column="shared_num_model_requests", compared=True),
            summaries.Mean(column="shared_output_tokens", compared=True),
        ],
        bootstrap=bootstrap,
    )


def _with_task_conditions(
    tasks: pd.DataFrame, *, loop_min_repeated_tool_calls: int
) -> pd.DataFrame:
    """Add to each task what happened in its trajectory, and its effort when the trajectory compares with BF16's.

    Args:
        tasks: One row per variant and task, with the identity columns and the task results.
        loop_min_repeated_tool_calls: The fewest repeated tool calls in a trajectory that count as a loop.

    Returns:
        pd.DataFrame: The same rows with one condition `stopped_by_<reason>` per exit reason,
            null when the task has none, with the conditions `has_loop`,
            `has_malformed_tool_call`, `empty_submission` and `shared_submission`, and with
            `shared_num_model_requests` and `shared_output_tokens`, null unless the submission
            is shared. BF16 shares every submission with itself.
    """
    submitted = tasks["exit_reason"].eq("submit").fillna(False).astype(bool)
    baseline_submissions = tasks.loc[
        submitted & tasks["is_baseline"], ["base_model", "instance_id"]
    ]
    task_keys = pd.MultiIndex.from_frame(tasks[["base_model", "instance_id"]])
    shared = submitted & task_keys.isin(pd.MultiIndex.from_frame(baseline_submissions))
    return tasks.assign(
        **{
            f"stopped_by_{reason}": tasks["exit_reason"] == reason
            for reason in trajectories.EXIT_REASONS
        },
        has_loop=tasks["num_repeated_tool_calls"] >= loop_min_repeated_tool_calls,
        has_malformed_tool_call=tasks["num_malformed_tool_calls"] > 0,
        empty_submission=submitted & (tasks["outcome"] == "empty_patch"),
        shared_submission=shared,
        shared_num_model_requests=tasks["num_model_requests"].where(shared),
        shared_output_tokens=tasks["output_tokens"].where(shared),
    )
