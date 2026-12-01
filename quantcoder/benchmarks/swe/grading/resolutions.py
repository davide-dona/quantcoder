import json
from pathlib import Path

from quantcoder.tables import ParquetTable

# The run report's id lists, each with the status of its tasks: a task is in exactly one.
_STATUSES = {
    "resolved_ids": "resolved",
    "unresolved_ids": "unresolved",
    "empty_patch_ids": "empty_patch",
    "error_ids": "error",
    "incomplete_ids": "incomplete",
}


class Resolutions(ParquetTable):
    """One row per SWE-bench task, with whether the harness found the agent's patch resolves it."""

    FILE_NAME = "resolutions.parquet"
    COLUMNS = {
        "instance_id": "string",
        "status": "string",  # a value of `_STATUSES`
        "resolved": "bool",
    }


def read_resolutions(path: Path) -> Resolutions:
    """Read the status of every task from the run report the SWE-bench harness writes as `results.json`.

    Args:
        path: The report file.

    Returns:
        Resolutions: One row per task of the dataset.
    """
    report = json.loads(path.read_text())
    rows = [
        {
            "instance_id": instance_id,
            "status": status,
            "resolved": status == "resolved",
        }
        for key, status in _STATUSES.items()
        for instance_id in report[key]
    ]
    return Resolutions.from_rows(rows)
