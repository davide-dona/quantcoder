from typing import Self

from quantcoder import tables
from quantcoder.benchmarks.swe_bench import patch_grades, trajectory_measures
from quantcoder.serving import request_log

# Why the agent stopped on a task: it submitted, it hit the per-task call limit or the
# context window, its responses failed too many times in a row to make a valid tool call,
# or an error stopped it.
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
    trajectory measures, exit reason and request measures. Tokens and model time are summed over
    the task's requests as the server logged them, and wall-clock time runs from the start of
    the first request to the end of the last.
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
        "wall_clock_s": "Float64",
        "environment_s": "Float64",  # wall-clock time outside the requests, spent running actions in the task's container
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
            requests.frame.assign(
                end_time=requests.frame["start_time"] + requests.frame["latency_s"]
            )
            .groupby("prompt_key")
            .agg(
                prompt_tokens=("prompt_tokens", "sum"),
                completion_tokens=("completion_tokens", "sum"),
                model_s=("latency_s", "sum"),
                start_time=("start_time", "min"),
                end_time=("end_time", "max"),
            )
            .reset_index()
        )
        per_task_requests["wall_clock_s"] = (
            per_task_requests["end_time"] - per_task_requests["start_time"]
        )
        per_task_requests["environment_s"] = (
            per_task_requests["wall_clock_s"] - per_task_requests["model_s"]
        )
        tasks = grades.frame.merge(
            trajectories.frame, on="instance_id", how="left"
        ).merge(per_task_requests, on="prompt_key", how="left")
        tasks["submitted"] = tasks["submitted"].astype("boolean").fillna(False)
        tasks["exit_reason"] = tasks["exit_status"].map(exit_reason, na_action="ignore")
        return cls(tasks)


def exit_reason(exit_status: str) -> str:
    """Return which of `EXIT_REASONS` a mini-swe-agent exit status records.

    When an exception stops the agent, mini-swe-agent submits no patch and records the
    exception's class name as the status.

    Args:
        exit_status: The exit status of one task's trajectory, such as `Submitted` or `LimitsExceeded`.

    Returns:
        str: The reason.
    """
    match exit_status:
        case "Submitted":
            return "submit"
        # The per-task call limit, as the cost limit never triggers on a local model
        case "LimitsExceeded":
            return "call_limit"
        case "ContextWindowExceededError":
            return "context_limit"
        case "RepeatedFormatError":
            return "format_errors"
        # LiteLLM's errors on a model call, and the container's on starting or running a command
        case (
            "APIConnectionError"
            | "APIError"
            | "BadRequestError"
            | "InternalServerError"
            | "ServiceUnavailableError"
            | "Timeout"
            | "CalledProcessError"
            | "TimeoutExpired"
            | "RuntimeError"
            | "TimeExceeded"
        ):
            return "error"
        case _:
            return "other"
