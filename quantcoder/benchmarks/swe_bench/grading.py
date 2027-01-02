import json
import pathlib
import subprocess
import sys

import pandas as pd

# The run report's id lists, each with the outcome of its tasks: a task is in exactly one.
_OUTCOMES = {
    "resolved_ids": "resolved",
    "unresolved_ids": "unresolved",
    "empty_patch_ids": "empty_patch",
    "error_ids": "error",
    "incomplete_ids": "incomplete",
}


def grade_patches(
    *,
    tasks_dir: pathlib.Path,
    split: str,
    predictions_path: pathlib.Path,
    num_workers: int,
    test_timeout_s: int,
    run_id: str,
    output_dir: pathlib.Path,
) -> pd.DataFrame:
    """Run the SWE-bench harness on an agent's patches and read the grade of every task.

    Args:
        tasks_dir: The local copy of the dataset, as an absolute path.
        split: The split the tasks are in.
        predictions_path: The `preds.json` of the agent's batch, as an absolute path.
        num_workers: The number of tasks graded at once.
        test_timeout_s: The time limit of each task's tests, in seconds.
        run_id: The name of the grading run, which names its report.
        output_dir: The output directory, under which the harness writes its logs and report.

    Returns:
        pd.DataFrame: One row per task of the dataset, with its `instance_id`, its `outcome`,
            which is a value of `_OUTCOMES`, and whether it is `resolved`.
    """
    subprocess.run(
        [
            sys.executable,
            "-m",
            "swebench.harness.run_evaluation",
            "--dataset_name",
            str(tasks_dir),
            "--split",
            split,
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
        cwd=output_dir,
    )
    return _read_patch_grades(next(output_dir.glob(f"*.{run_id}.json")))


def _read_patch_grades(path: pathlib.Path) -> pd.DataFrame:
    """Read the grade of every task from the run report the SWE-bench harness writes as `<model>.<run_id>.json`.

    Args:
        path: The report file.

    Returns:
        pd.DataFrame: One row per task of the dataset, with its `instance_id`, its `outcome`,
            which is a value of `_OUTCOMES`, and whether it is `resolved`.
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
    return pd.DataFrame(rows)
