from typing import Self

from quantcoder.benchmarks.swe.grading.resolutions import Resolutions
from quantcoder.benchmarks.swe.solving.trajectory_stats import TrajectoryStats
from quantcoder.serving.request_log import RequestLog
from quantcoder.tables import JsonRowTable, ParquetTable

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


class SweTasks(ParquetTable):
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
        resolutions: Resolutions,
        trajectory_stats: TrajectoryStats,
        requests: RequestLog,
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


class SweMetrics(JsonRowTable):
    """The metrics of one variant on SWE-bench: the resolved and submitted rates and the mean of each workflow measure per task."""

    FILE_NAME = "metrics.json"
    COLUMNS = {
        "resolved_rate": "float64",
        "submitted_rate": "float64",  # tasks the agent left a non-empty patch on
        **dict.fromkeys(_WORKFLOW_COLUMNS, "float64"),
    }

    @classmethod
    def of(cls, tasks: SweTasks) -> Self:
        """Summarize the tasks of one variant.

        Args:
            tasks: Every task of the variant.

        Returns:
            Self: The resolved and submitted rates over all tasks, a task with no finished
                trajectory counting as not submitted, and each workflow mean over the tasks
                that have the measure.
        """
        frame = tasks.frame
        return cls.from_rows(
            [
                {
                    "resolved_rate": frame["resolved"].mean(),
                    "submitted_rate": frame["submitted"].fillna(False).mean(),
                    **{
                        column: frame[column].astype("float64").mean()
                        for column in _WORKFLOW_COLUMNS
                    },
                }
            ]
        )
