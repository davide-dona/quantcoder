import re
from typing import Self

from quantcoder import tables
from quantcoder.benchmarks.swe_bench import patch_grades, trajectory_measures
from quantcoder.serving import request_log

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


class TaskMeasures(tables.ParquetTable):
    """One row per SWE-bench task of one variant: the grade of its patch and how the agent worked.

    A task the agent has no finished trajectory for counts as not submitted, and has null
    trajectory measures, exit reason and request sums. Tokens and model time are summed over
    the task's requests as the server logged them.
    """

    FILE_NAME = "task_measures.parquet"
    COLUMNS = {
        **patch_grades.PatchGrades.COLUMNS,
        "submitted": "bool",  # whether the agent left a non-empty patch
        # Nullable, as a task with no finished trajectory has none of them
        **{
            column: {"int64": "Int64", "float64": "Float64"}.get(dtype, dtype)
            for column, dtype in trajectory_measures.TrajectoryMeasures.COLUMNS.items()
            if column not in ("instance_id", "prompt_key", "submitted")
        },
        "exit_reason": "string",  # one of `EXIT_REASONS`
        "prompt_tokens": "Int64",
        "completion_tokens": "Int64",
        "model_s": "Float64",
    }

    @classmethod
    def of(
        cls,
        *,
        grades: patch_grades.PatchGrades,
        trajectories: trajectory_measures.TrajectoryMeasures,
        requests: request_log.Requests,
    ) -> Self:
        """Join the grade, the trajectory and the server's requests of every task.

        Args:
            grades: The grade of the patch of every task of the dataset.
            trajectories: The measures of the agent's finished trajectories.
            requests: The requests of every server of the variant. Each request is tied to its
                task through `prompt_key`, so requests of other clients match no task.

        Returns:
            Self: One row per task of `grades`.
        """
        per_task_requests = (
            requests.frame.groupby("prompt_key")
            .agg(
                prompt_tokens=("prompt_tokens", "sum"),
                completion_tokens=("completion_tokens", "sum"),
                model_s=("latency_s", "sum"),
            )
            .reset_index()
        )
        tasks = grades.frame.merge(
            trajectories.frame, on="instance_id", how="left"
        ).merge(per_task_requests, on="prompt_key", how="left")
        tasks["submitted"] = tasks["submitted"].astype("boolean").fillna(False)
        tasks["exit_reason"] = tasks["exit_status"].map(exit_reason, na_action="ignore")
        return cls(tasks)


def exit_reason(exit_status: str) -> str:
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
