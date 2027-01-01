import json
import pathlib
from typing import Any

import pandas as pd

from quantcoder.serving import request_log


def measure_trajectories(batch_dir: pathlib.Path) -> pd.DataFrame:
    """Measure the trajectory of every finished task in a mini-swe-agent batch's output directory.

    Args:
        batch_dir: The batch's output directory, with one subdirectory per task.

    Returns:
        pd.DataFrame: One row per task whose trajectory has an exit status, with its
            `instance_id`, its `exit_status`, the `prompt_key` that ties it to its requests in
            the server's log, and the number of tool calls executed, of malformed and repeated
            ones, and of model requests.
    """
    rows = []
    for path in sorted(batch_dir.glob("*/*.traj.json")):
        trajectory = json.loads(path.read_text())
        if trajectory["info"].get("exit_status") is not None:
            rows.append(
                _measure_trajectory(
                    trajectory, instance_id=path.name.removesuffix(".traj.json")
                )
            )
    return pd.DataFrame(rows)


def _measure_trajectory(
    trajectory: dict[str, Any], *, instance_id: str
) -> dict[str, Any]:
    """Reduce one task's trajectory to its measures.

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
