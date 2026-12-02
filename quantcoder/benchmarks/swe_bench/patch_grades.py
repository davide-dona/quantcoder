import json
import pathlib
import subprocess
import sys

from quantcoder import config_schemas, tables

# The run report's id lists, each with the outcome of its tasks: a task is in exactly one.
_OUTCOMES = {
    "resolved_ids": "resolved",
    "unresolved_ids": "unresolved",
    "empty_patch_ids": "empty_patch",
    "error_ids": "error",
    "incomplete_ids": "incomplete",
}


class PatchGrades(tables.ParquetTable):
    """The grade of the agent's patch for every SWE-bench task, one row per task."""

    FILE_NAME = "patch_grades.parquet"
    COLUMNS = {
        "instance_id": "string",
        "outcome": "string",  # a value of `_OUTCOMES`
        "resolved": "bool",
    }


def grade_patches(
    *,
    tasks: config_schemas.SweBenchTasksConfig,
    predictions_path: pathlib.Path,
    num_workers: int,
    test_timeout_s: int,
    run_id: str,
    work_dir: pathlib.Path,
) -> PatchGrades:
    """Run the SWE-bench harness on an agent's patches and read the grade of every task.

    Args:
        tasks: The dataset the patches were written for.
        predictions_path: The `preds.json` of the agent's batch, as an absolute path.
        num_workers: The number of tasks graded at once.
        test_timeout_s: The time limit of each task's tests, in seconds.
        run_id: The name of the grading run, which names its report.
        work_dir: The run's directory, under which the harness writes its logs and report.

    Returns:
        PatchGrades: One row per task of the dataset.
    """
    subprocess.run(
        [
            sys.executable,
            "-m",
            "swebench.harness.run_evaluation",
            "--dataset_name",
            tasks.hf_id,
            "--split",
            tasks.split,
            "--predictions_path",
            str(predictions_path),
            "--max_workers",
            str(num_workers),
            "--timeout",
            str(test_timeout_s),
            "--run_id",
            run_id,
        ],
        check=True,
        cwd=work_dir,
    )
    return _read_patch_grades(
        work_dir / "logs" / "evaluation" / run_id / "results.json"
    )


def _read_patch_grades(path: pathlib.Path) -> PatchGrades:
    """Read the grade of every task from the run report the SWE-bench harness writes as `results.json`.

    Args:
        path: The report file.

    Returns:
        PatchGrades: One row per task of the dataset.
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
    return PatchGrades.from_rows(rows)
