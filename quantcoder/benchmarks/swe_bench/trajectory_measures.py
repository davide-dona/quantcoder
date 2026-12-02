import datetime
import json
import pathlib
import re
from collections.abc import Iterable
from concurrent import futures
from typing import Any

from quantcoder import tables
from quantcoder.serving import request_log


class TrajectoryMeasures(tables.ParquetTable):
    """One row per SWE-bench task an agent ran, with counts and times measured on its trajectory."""

    FILE_NAME = "trajectory_measures.parquet"
    COLUMNS = {
        "instance_id": "string",
        "prompt_key": "string",  # ties the task to its requests in the server's request log
        "exit_status": "string",
        "submitted": "bool",  # whether the agent left a non-empty patch
        "num_actions": "int64",  # actions the agent executed in the environment
        "num_malformed_tool_calls": "int64",  # model responses SWE-agent could not parse into one valid tool call
        # executed actions identical to the action just before, apart from `submit`, which the
        # default config has the agent call twice: once for a review of its diff, once to confirm
        "num_repeated_actions": "int64",
        "num_api_calls": "int64",
        "wall_clock_s": "float64",
        "environment_s": "float64",  # time spent running actions in the task's container
    }


def finished_trajectories(batch_dir: pathlib.Path) -> list[pathlib.Path]:
    """Return the trajectory files of the tasks that finished in a `sweagent run-batch` output directory.

    Args:
        batch_dir: The batch's output directory, with one subdirectory per task.

    Returns:
        list[Path]: The `.traj` file of each task whose trajectory has an exit status, sorted.
    """
    return [
        path
        for path in sorted(batch_dir.glob("*/*.traj"))
        if json.loads(path.read_text())["info"].get("exit_status") is not None
    ]


def read_trajectory_measures(batch_dir: pathlib.Path) -> TrajectoryMeasures:
    """Measure the trajectory of every finished task from a `sweagent run-batch` output directory.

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
    """Read one finished task's row of `TrajectoryMeasures` from its `.traj` file."""
    trajectory = json.loads(trajectory_path.read_text())
    log_path = trajectory_path.with_name(f"{trajectory_path.stem}.info.log")
    return _measure_trajectory(
        trajectory,
        instance_id=trajectory_path.stem,
        info_log=log_path.read_text(),
    )


def _measure_trajectory(
    trajectory: dict[str, Any], *, instance_id: str, info_log: str
) -> dict[str, Any]:
    """Reduce one task's trajectory to a row of `TrajectoryMeasures`.

    SWE-agent appends a step to the trajectory each time a model response cannot be parsed
    into one valid tool call, before asking the model again, and leaves its action empty.
    When a task ends in error, SWE-agent appends one last step with an empty action that
    only collects the patch. Every other step executed its action in the environment.

    Args:
        trajectory: The content of the task's `.traj` file.
        instance_id: The SWE-bench task.
        info_log: The content of the task's `.info.log` file, whose first and last lines
            bound the task's wall-clock time.

    Returns:
        dict[str, Any]: The task's row.
    """
    info = trajectory["info"]
    steps = trajectory["trajectory"]
    exit_status = info["exit_status"]
    if steps and not steps[-1]["action"].strip() and exit_status != "submitted":
        steps = steps[:-1]
    actions = [step["action"] for step in steps if step["action"].strip()]
    environment_s = sum(step["execution_time"] for step in steps)
    lines = info_log.splitlines()
    return {
        "instance_id": instance_id,
        "prompt_key": request_log.prompt_key(trajectory["history"]),
        "exit_status": exit_status,
        "submitted": bool(info.get("submission")),
        "num_actions": len(actions),
        "num_malformed_tool_calls": len(steps) - len(actions),
        "num_repeated_actions": sum(
            previous == current and current.strip() != "submit"
            for previous, current in zip(actions, actions[1:], strict=False)
        ),
        "num_api_calls": info["model_stats"]["api_calls"],
        "wall_clock_s": (
            _first_log_time(reversed(lines)) - _first_log_time(lines)
        ).total_seconds(),
        "environment_s": environment_s,
    }


def _first_log_time(lines: Iterable[str]) -> datetime.datetime:
    """Return the time on the first line that starts with one, in Python logging's default `asctime` format, which SWE-agent's log uses."""
    for line in lines:
        if match := re.match(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}) ", line):
            return datetime.datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S,%f")
    raise ValueError("No timestamped line in the log")
