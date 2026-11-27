import json
from pathlib import Path

import pandas as pd

from quantcoder.tables import ParquetTable

# The run report's id lists, in the order a task is looked up: a task is in exactly one.
_OUTCOMES = {
    "resolved_ids": "resolved",
    "unresolved_ids": "unresolved",
    "empty_patch_ids": "empty_patch",
    "error_ids": "error",
    "incomplete_ids": "incomplete",
}


class Resolutions(ParquetTable):
    """One row per SWE-bench task, with the harness's verdict on the agent's patch."""

    FILE_NAME = "resolutions.parquet"
    COLUMNS = {
        "instance_id": "string",
        "outcome": "string",  # a value of `_OUTCOMES`
        "resolved": "bool",
    }


def read_run_report(path: Path) -> Resolutions:
    """Read the run report the SWE-bench harness writes as `results.json`.

    Args:
        path: The report file.

    Returns:
        Resolutions: One row per task of the dataset.
    """
    report = json.loads(path.read_text())
    rows = [
        {
            "instance_id": instance_id,
            "outcome": outcome,
            "resolved": outcome == "resolved",
        }
        for key, outcome in _OUTCOMES.items()
        for instance_id in report[key]
    ]
    return Resolutions(pd.DataFrame(rows, columns=list(Resolutions.COLUMNS)))
