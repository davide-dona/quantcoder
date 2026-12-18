import json
import pathlib
from concurrent import futures
from typing import Any

from quantcoder import tables
from quantcoder.serving import request_log


class TrajectoryMeasures(tables.ParquetTable):
    """One row per SWE-bench task an agent ran, with counts measured on its trajectory."""

    FILE_NAME = "trajectory_measures.parquet"
    COLUMNS = {
        "instance_id": "string",
        "prompt_key": "string",  # ties the task to its requests in the server's request log
        "exit_status": "string",
        "num_tool_calls": "int64",  # bash commands the agent executed in the environment
        "num_malformed_tool_calls": "int64",  # model responses mini-swe-agent could not parse into at least one valid tool call
        # executed tool calls identical to the tool call just before
        "num_repeated_tool_calls": "int64",
        # requests to the model, those answered with a malformed tool call included
        "num_model_requests": "int64",
    }


def finished_trajectories(batch_dir: pathlib.Path) -> list[pathlib.Path]:
    """Return the trajectory files of the tasks that finished in a mini-swe-agent batch's output directory.

    Args:
        batch_dir: The batch's output directory, with one subdirectory per task.

    Returns:
        list[Path]: The `.traj.json` file of each task whose trajectory has an exit status, sorted.
    """
    return [
        path
        for path in sorted(batch_dir.glob("*/*.traj.json"))
        if json.loads(path.read_text())["info"].get("exit_status") is not None
    ]


def read_trajectory_measures(batch_dir: pathlib.Path) -> TrajectoryMeasures:
    """Measure the trajectory of every finished task from a mini-swe-agent batch's output directory.

    Args:
        batch_dir: The batch's output directory, with one subdirectory per task.

    Returns:
        TrajectoryMeasures: One row per task whose trajectory has an exit status.
    """
    with futures.ProcessPoolExecutor() as executor:
        rows = executor.map(
            _read_trajectory, finished_trajectories(batch_dir), chunksize=8
        )
        return TrajectoryMeasures.from_rows(list(rows))


def _read_trajectory(trajectory_path: pathlib.Path) -> dict[str, Any]:
    """Read one finished task's row of `TrajectoryMeasures` from its `.traj.json` file."""
    trajectory = json.loads(trajectory_path.read_text())
    return _measure_trajectory(
        trajectory,
        instance_id=trajectory_path.name.removesuffix(".traj.json"),
    )


def _measure_trajectory(
    trajectory: dict[str, Any], *, instance_id: str
) -> dict[str, Any]:
    """Reduce one task's trajectory to a row of `TrajectoryMeasures`.

    mini-swe-agent keeps a model response only when it parses into at least one valid tool
    call. Otherwise it appends a message flagged as a format error, before asking the model
    again. Every tool call of a kept response is executed in the environment.

    Args:
        trajectory: The content of the task's `.traj.json` file.
        instance_id: The SWE-bench task.

    Returns:
        dict[str, Any]: The task's row.
    """
    info = trajectory["info"]
    messages = trajectory["messages"]
    tool_calls = [
        tool_call["command"]
        for message in messages
        if message["role"] == "assistant"
        for tool_call in message.get("extra", {}).get("actions", [])
    ]
    return {
        "instance_id": instance_id,
        "prompt_key": request_log.prompt_key(messages),
        "exit_status": info["exit_status"],
        "num_tool_calls": len(tool_calls),
        "num_malformed_tool_calls": sum(
            message.get("extra", {}).get("interrupt_type") == "FormatError"
            for message in messages
        ),
        "num_repeated_tool_calls": sum(
            previous == current
            for previous, current in zip(tool_calls, tool_calls[1:], strict=False)
        ),
        "num_model_requests": info["model_stats"]["api_calls"],
    }
