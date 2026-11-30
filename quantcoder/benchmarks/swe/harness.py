import sys
from pathlib import Path


def run_evaluation_command(
    *,
    dataset_name: str,
    split: str,
    predictions_path: Path,
    max_workers: int,
    timeout_s: int,
    run_id: str,
) -> list[str]:
    """Build the command that runs the SWE-bench harness on an agent's patches.

    The harness writes its logs and run report under the working directory it runs in.

    Args:
        dataset_name: The Hub id of the SWE-bench dataset.
        split: The dataset split.
        predictions_path: The `preds.json` of the agent's batch.
        max_workers: The number of tasks evaluated at once.
        timeout_s: The time limit of each task's tests, in seconds.
        run_id: The name of the evaluation, which names its report.

    Returns:
        list[str]: The arguments, starting with the executable.
    """
    return [
        sys.executable,
        "-m",
        "swebench.harness.run_evaluation",
        "--dataset_name",
        dataset_name,
        "--split",
        split,
        "--predictions_path",
        str(predictions_path),
        "--max_workers",
        str(max_workers),
        "--timeout",
        str(timeout_s),
        "--run_id",
        run_id,
    ]


def report_path(*, work_dir: Path, run_id: str) -> Path:
    """Return where the harness writes the run report of an evaluation.

    Args:
        work_dir: The directory the harness ran in.
        run_id: The name of the evaluation.

    Returns:
        Path: The `results.json` the harness writes.
    """
    return work_dir / "logs" / "evaluation" / run_id / "results.json"
