from pathlib import Path

from quantcoder.json_files import read_json
from quantcoder.tables import ParquetTable

# The run report's id lists, in the order a task is looked up: a task is in exactly one.
_OUTCOMES = {
    "resolved_ids": "resolved",
    "unresolved_ids": "unresolved",
    "empty_patch_ids": "empty_patch",
    "error_ids": "error",
    "incomplete_ids": "incomplete",
}


class Outcomes(ParquetTable):
    """One row per SWE-bench task, with the harness's outcome for the agent's patch."""

    FILE_NAME = "outcomes.parquet"
    COLUMNS = {
        "instance_id": "string",
        "outcome": "string",  # a value of `_OUTCOMES`
        "resolved": "bool",
    }


def read_outcomes(path: Path) -> Outcomes:
    """Read the outcome of every task from the run report the SWE-bench harness writes as `results.json`.

    Args:
        path: The report file.

    Returns:
        Outcomes: One row per task of the dataset.
    """
    report = read_json(path)
    rows = [
        {
            "instance_id": instance_id,
            "outcome": outcome,
            "resolved": outcome == "resolved",
        }
        for key, outcome in _OUTCOMES.items()
        for instance_id in report[key]
    ]
    return Outcomes.from_rows(rows)
