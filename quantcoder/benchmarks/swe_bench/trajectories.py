import json
import pathlib
from collections.abc import Iterator
from typing import Any

import pandas as pd

from quantcoder.serving import request_log

# Why the agent stopped on a task: it submitted, it hit the per-task request limit or the
# context window, its responses failed too many times in a row to make a valid tool call,
# the model took too long to finish one response, or anything else.
EXIT_REASONS = (
    "submit",
    "request_limit",
    "context_limit",
    "format_errors",
    "response_timeout",
    "other",
)


def measure_trajectories(batch_dir: pathlib.Path) -> pd.DataFrame:
    """Measure the trajectory of every finished task in a mini-swe-agent batch's output directory.

    Args:
        batch_dir: The batch's output directory, with one subdirectory per task.

    Returns:
        pd.DataFrame: One row per task whose trajectory has an exit status, with its
            `instance_id`, its `exit_status`, its `exit_reason`, which is one of `EXIT_REASONS`,
            the `prompt_key` that ties it to its requests in the server's log, and the number of
            tool calls executed, of malformed and repeated ones, and of model requests.
    """
    return pd.DataFrame(
        [
            _measure_trajectory(trajectory, instance_id=instance_id)
            for instance_id, trajectory in _finished_trajectories(batch_dir)
        ]
    )


def count_finished(batch_dir: pathlib.Path) -> int:
    """Count the finished tasks in a mini-swe-agent batch's output directory.

    Args:
        batch_dir: The batch's output directory, with one subdirectory per task.

    Returns:
        int: The number of tasks whose trajectory has an exit status.
    """
    return sum(1 for _ in _finished_trajectories(batch_dir))


def _finished_trajectories(
    batch_dir: pathlib.Path,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield the instance id and the content of each trajectory with an exit status, sorted by path."""
    for path in sorted(batch_dir.glob("*/*.traj.json")):
        trajectory = json.loads(path.read_text())
        if trajectory["info"].get("exit_status") is not None:
            yield path.name.removesuffix(".traj.json"), trajectory


def _measure_trajectory(
    trajectory: dict[str, Any], *, instance_id: str
) -> dict[str, Any]:
    """Reduce one task's trajectory to its results.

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
        "exit_reason": _exit_reason(info["exit_status"]),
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


def _exit_reason(exit_status: str) -> str:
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
        # The per-task request limit, as the cost limit never triggers on a local model
        case "LimitsExceeded":
            return "request_limit"
        case "ContextWindowExceededError":
            return "context_limit"
        case "RepeatedFormatError":
            return "format_errors"
        # LiteLLM's timeout on a model request, not the container's on a command
        case "Timeout":
            return "response_timeout"
        case _:
            return "other"
