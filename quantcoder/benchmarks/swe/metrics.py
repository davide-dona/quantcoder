import re
from typing import Self

from quantcoder import tables
from quantcoder.benchmarks.swe.grading import resolutions as swe_resolutions
from quantcoder.benchmarks.swe.solving import trajectory_stats as swe_trajectory_stats
from quantcoder.serving import request_log

# The per-task measures of how the agent worked, which the metrics average over tasks.
_WORKFLOW_COLUMNS = {
    "steps": "Int64",
    "malformed_tool_calls": "Int64",
    "repeated_actions": "Int64",
    "api_calls": "Int64",
    "input_tokens": "Int64",
    "output_tokens": "Int64",
    "wall_clock_s": "Float64",
    "environment_s": "Float64",
    "model_s": "Float64",
}
# Why the agent stopped on a task: it called `submit`, it hit the per-task call limit or the
# context window, its responses failed too many times in a row on a format, blocked-command or
# bash-syntax error, or an error stopped it.
EXIT_REASONS = (
    "submit",
    "call_limit",
    "context_limit",
    "format_errors",
    "error",
    "other",
)


class SweTasks(tables.ParquetTable):
    """One row per SWE-bench task of one variant: the harness's verdict and how the agent worked.

    A task the agent has no finished trajectory for has null workflow measures. Tokens and
    model time are summed over the task's requests as the server logged them.
    """

    FILE_NAME = "tasks.parquet"
    COLUMNS = {
        "instance_id": "string",
        "status": "string",
        "resolved": "bool",
        "exit_status": "string",
        "submitted": "boolean",
        **_WORKFLOW_COLUMNS,
    }

    @classmethod
    def of(
        cls,
        *,
        resolutions: swe_resolutions.Resolutions,
        trajectory_stats: swe_trajectory_stats.TrajectoryStats,
        requests: request_log.RequestLog,
    ) -> Self:
        """Join the verdict, the trajectory and the server's requests of every task.

        Args:
            resolutions: The harness's verdict on every task of the dataset.
            trajectory_stats: The agent's finished trajectories.
            requests: The requests of every server of the variant. Each request is tied to its
                task through `prompt_key`, so requests of other clients match no task.

        Returns:
            Self: One row per task of `resolutions`.
        """
        per_task_requests = (
            requests.frame.groupby("prompt_key")
            .agg(
                input_tokens=("prompt_tokens", "sum"),
                output_tokens=("completion_tokens", "sum"),
                model_s=("latency_s", "sum"),
            )
            .reset_index()
        )
        tasks = resolutions.frame.merge(
            trajectory_stats.frame, on="instance_id", how="left"
        ).merge(per_task_requests, on="prompt_key", how="left")
        return cls(tasks)


class SweMetrics(tables.JsonRowTable):
    """The metrics of one variant on SWE-bench: the resolved and submitted rates, the share of each exit reason and the mean of each workflow measure per task."""

    FILE_NAME = "metrics.json"
    COLUMNS = {
        "resolved_rate": "float64",
        "submitted_rate": "float64",  # tasks the agent left a non-empty patch on
        **{f"share_exit_{reason}": "float64" for reason in EXIT_REASONS},
        **dict.fromkeys(_WORKFLOW_COLUMNS, "float64"),
    }

    @classmethod
    def of(cls, tasks: SweTasks) -> Self:
        """Summarize the tasks of one variant.

        Args:
            tasks: Every task of the variant.

        Returns:
            Self: The resolved and submitted rates over all tasks, a task with no finished
                trajectory counting as not submitted, and the share of each exit reason and
                each workflow mean over the tasks that have the measure.
        """
        frame = tasks.frame
        exit_reasons = frame["exit_status"].dropna().map(_exit_reason)
        return cls.from_rows(
            [
                {
                    "resolved_rate": frame["resolved"].mean(),
                    "submitted_rate": frame["submitted"].fillna(False).mean(),
                    **{
                        f"share_exit_{reason}": (exit_reasons == reason).mean()
                        for reason in EXIT_REASONS
                    },
                    **{
                        column: frame[column].astype("float64").mean()
                        for column in _WORKFLOW_COLUMNS
                    },
                }
            ]
        )


def _exit_reason(exit_status: str) -> str:
    """Return which of `EXIT_REASONS` a SWE-agent exit status records.

    When an error stops the agent, SWE-agent submits the patch left in the container, if any,
    and records the error's status as `submitted (<status>)`. The reason is the error either way.

    Args:
        exit_status: The exit status of one task's trajectory, such as `submitted` or `exit_cost`.

    Returns:
        str: The reason.
    """
    if match := re.fullmatch(r"submitted \((.+)\)", exit_status):
        exit_status = match.group(1)
    match exit_status:
        case "submitted":
            return "submit"
        # The per-task call limit raises a cost-limit error, and cost limits are otherwise off
        case "exit_cost":
            return "call_limit"
        case "exit_context":
            return "context_limit"
        case "exit_format":
            return "format_errors"
        case (
            "exit_api"
            | "exit_environment_error"
            | "exit_error"
            | "exit_command_timeout"
            | "exit_total_execution_time"
        ):
            return "error"
        case _:
            return "other"
