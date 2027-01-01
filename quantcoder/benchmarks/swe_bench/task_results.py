from typing import Self

import pandas as pd

from quantcoder import tables
from quantcoder.serving import request_log


class TaskResults(tables.Table):
    """One row per SWE-bench task of one variant: the grade of its patch and how the agent worked.

    A task the agent has no finished trajectory for has null trajectory counts, exit reason
    and request totals. Tokens and model time are summed over the task's requests as the
    server logged them, and wall-clock time runs from the start of the first request to the
    end of the last.
    """

    FILE_NAME = "task_results.jsonl"
    COLUMNS = {
        "instance_id": "string",
        "outcome": "string",  # of the patch, as the harness graded it
        "resolved": "bool",
        "exit_status": "string",
        "num_tool_calls": "Int64",  # bash commands the agent executed in the environment
        # model responses mini-swe-agent could not parse into at least one valid tool call
        "num_malformed_tool_calls": "Int64",
        # executed tool calls identical to the tool call just before
        "num_repeated_tool_calls": "Int64",
        # requests to the model, those answered with a malformed tool call included
        "num_model_requests": "Int64",
        "exit_reason": "string",  # one of `trajectories.EXIT_REASONS`
        "input_tokens": "Int64",
        "output_tokens": "Int64",
        "model_s": "Float64",
        "wall_clock_s": "Float64",
    }

    @classmethod
    def of(
        cls,
        *,
        grades: pd.DataFrame,
        trajectories: pd.DataFrame,
        requests: request_log.Requests,
    ) -> Self:
        """Join the grade, the trajectory and the server's requests of every task.

        Args:
            grades: The grade of every task's patch, from `grade_patches`.
            trajectories: The results of the finished tasks, from `measure_trajectories`.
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
                input_tokens=("prompt_tokens", "sum"),
                output_tokens=("completion_tokens", "sum"),
                model_s=("latency_s", "sum"),
                start_time=("start_time", "min"),
                end_time=("end_time", "max"),
            )
            .reset_index()
        )
        per_task_requests["wall_clock_s"] = (
            per_task_requests["end_time"] - per_task_requests["start_time"]
        )
        tasks = grades.merge(trajectories, on="instance_id", how="left").merge(
            per_task_requests, on="prompt_key", how="left"
        )
        return cls(tasks)
