from pathlib import Path

from quantcoder.runs.stage import Stage

QUANTIZE = Stage(name="quantize")
UPLOAD = Stage(name="upload")
SERVE = Stage(name="serve", timestamped=True)
LIVECODEBENCH = Stage(
    name="livecodebench", extra_identity_columns={"run_kind": "string"}
)
SWE_AGENT = Stage(name="swe_agent")
SWE_HARNESS = Stage(name="swe_harness")
FIDELITY = Stage(name="fidelity")


def checkpoint_dir(quantize_run_dir: Path) -> Path:
    """Return where a quantize run saves its checkpoint.

    Args:
        quantize_run_dir: The directory of a run of `QUANTIZE`, finished or not.

    Returns:
        Path: The checkpoint directory, which the upload stage publishes.
    """
    return quantize_run_dir / "checkpoint"


def results_dir(output_root: str) -> Path:
    """Return where the results stage saves the results of every variant.

    Args:
        output_root: The directory every stage writes under.

    Returns:
        Path: The directory, which the report stage reads.
    """
    return Path(output_root) / "results"


def report_dir(output_root: str) -> Path:
    """Return where the report stage writes the paper's tables and figure.

    Args:
        output_root: The directory every stage writes under.

    Returns:
        Path: The directory.
    """
    return Path(output_root) / "report"
