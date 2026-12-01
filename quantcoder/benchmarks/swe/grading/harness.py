import subprocess
import sys
from pathlib import Path

from quantcoder.benchmarks.swe.grading.resolutions import Resolutions, read_resolutions
from quantcoder.config import SweBenchConfig


def grade_patches(
    *,
    swe_bench: SweBenchConfig,
    predictions_path: Path,
    max_workers: int,
    timeout_s: int,
    run_id: str,
    work_dir: Path,
) -> Resolutions:
    """Run the SWE-bench harness on an agent's patches and read the status of every task.

    Args:
        swe_bench: The dataset the patches were written for.
        predictions_path: The `preds.json` of the agent's batch, as an absolute path.
        max_workers: The number of tasks graded at once.
        timeout_s: The time limit of each task's tests, in seconds.
        run_id: The name of the grading run, which names its report.
        work_dir: The run's directory, under which the harness writes its logs and report.

    Returns:
        Resolutions: One row per task of the dataset.
    """
    subprocess.run(
        [
            sys.executable,
            "-m",
            "swebench.harness.run_evaluation",
            "--dataset_name",
            swe_bench.hf_id,
            "--split",
            swe_bench.split,
            "--predictions_path",
            str(predictions_path),
            "--max_workers",
            str(max_workers),
            "--timeout",
            str(timeout_s),
            "--run_id",
            run_id,
        ],
        check=True,
        cwd=work_dir,
    )
    return read_resolutions(work_dir / "logs" / "evaluation" / run_id / "results.json")
