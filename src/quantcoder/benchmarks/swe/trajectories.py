import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from quantcoder.serving.request_log import prompt_key
from quantcoder.tables import ParquetTable


class Trajectories(ParquetTable):
    """One row per SWE-bench task an agent ran, with how its workflow went."""

    FILE_NAME = "trajectories.parquet"
    COLUMNS = {
        "instance_id": "string",
        "prompt_key": "string",  # ties the task to its requests in the server's request log
        "exit_status": "string",
        "submitted": "bool",  # whether the agent left a non-empty patch
        "steps": "int64",  # actions the agent executed in the environment
        "malformed_tool_calls": "int64",  # model responses SWE-agent could not parse into one valid tool call
        # executed actions identical to the action just before, apart from `submit`, which the
        # default config has the agent call twice: once for a review of its diff, once to confirm
        "repeated_actions": "int64",
        "api_calls": "int64",
        "wall_clock_s": "float64",
        "environment_s": "float64",  # time spent running actions in the task's container
    }


def parse_trajectories(output_dir: Path) -> Trajectories:
    """Read every finished task of a `sweagent run-batch` output directory.

    Args:
        output_dir: The batch's output directory, with one subdirectory per task.

    Returns:
        Trajectories: One row per task whose trajectory has an exit status.
    """
    rows = []
    for trajectory_path in sorted(output_dir.glob("*/*.traj")):
        trajectory = json.loads(trajectory_path.read_text())
        if trajectory["info"].get("exit_status") is None:
            continue
        log_path = trajectory_path.with_name(f"{trajectory_path.stem}.info.log")
        rows.append(
            summarize_trajectory(
                trajectory,
                instance_id=trajectory_path.stem,
                info_log=log_path.read_text(),
            )
        )
    return Trajectories(pd.DataFrame(rows, columns=list(Trajectories.COLUMNS)))


def summarize_trajectory(
    trajectory: dict[str, Any], *, instance_id: str, info_log: str
) -> dict[str, Any]:
    """Reduce one task's trajectory to a row of `Trajectories`.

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
    # SWE-agent's log lines start with Python logging's default `asctime`.
    times = [
        datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S,%f")
        for line in info_log.splitlines()
        if (match := re.match(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}) ", line))
    ]
    return {
        "instance_id": instance_id,
        "prompt_key": prompt_key(trajectory["history"]),
        "exit_status": exit_status,
        "submitted": bool(info.get("submission")),
        "steps": len(actions),
        "malformed_tool_calls": len(steps) - len(actions),
        "repeated_actions": sum(
            previous == current and current.strip() != "submit"
            for previous, current in zip(actions, actions[1:], strict=False)
        ),
        "api_calls": info["model_stats"]["api_calls"],
        "wall_clock_s": (times[-1] - times[0]).total_seconds(),
        "environment_s": environment_s,
    }
