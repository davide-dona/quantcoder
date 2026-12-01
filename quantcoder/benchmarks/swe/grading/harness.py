import pathlib
import subprocess
import sys

from quantcoder import config_schemas
from quantcoder.benchmarks.swe.grading import resolutions as swe_resolutions


def grade_patches(
    *,
    swe_bench: config_schemas.SweBenchConfig,
    predictions_path: pathlib.Path,
    max_workers: int,
    timeout_s: int,
    run_id: str,
    work_dir: pathlib.Path,
) -> swe_resolutions.Resolutions:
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
    return swe_resolutions.read_resolutions(
        work_dir / "logs" / "evaluation" / run_id / "results.json"
    )
