import pathlib

from quantcoder.runs import stage

QUANTIZE = stage.Stage(name="quantize")
UPLOAD = stage.Stage(name="upload")
SERVE = stage.Stage(name="serve", timestamped=True)
LIVECODEBENCH_GENERATE = stage.Stage(
    name="livecodebench_generate", extra_identity_columns={"run_kind": "string"}
)
LIVECODEBENCH_GRADE = stage.Stage(
    name="livecodebench_grade", extra_identity_columns={"run_kind": "string"}
)
SWE_BENCH_SOLVE = stage.Stage(name="swe_bench_solve")
SWE_BENCH_GRADE = stage.Stage(name="swe_bench_grade")
FIDELITY_COMPARE = stage.Stage(name="fidelity_compare")


def checkpoint_dir(quantize_run_dir: pathlib.Path) -> pathlib.Path:
    """Return where a quantize run saves its checkpoint.

    Args:
        quantize_run_dir: The directory of a run of `QUANTIZE`, finished or not.

    Returns:
        Path: The checkpoint directory, which the upload stage publishes.
    """
    return quantize_run_dir / "checkpoint"


def report_dir(output_root: str) -> pathlib.Path:
    """Return where the report stage writes the paper's tables and figures.

    Args:
        output_root: The directory every stage writes under.

    Returns:
        Path: The directory.
    """
    return pathlib.Path(output_root) / "report"
