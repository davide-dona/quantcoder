import json
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

_RECORD_FILE = "run.json"


def finished_runs(stage_dir: Path) -> list[Path]:
    """List the finished run directories of one stage.

    Args:
        stage_dir: The stage's output directory, such as `outputs/livecodebench`.

    Returns:
        list[Path]: The directories below `stage_dir` that hold a run record, outside any partial run.
    """
    return sorted(
        path.parent
        for path in stage_dir.rglob(_RECORD_FILE)
        if not any(
            part.endswith(".partial") for part in path.relative_to(stage_dir).parts
        )
    )


def collect_runs(
    run_dirs: list[Path],
    *,
    read: Callable[[Path], pd.DataFrame],
    columns: dict[str, str],
    identity_columns: dict[str, str],
) -> pd.DataFrame:
    """Read one table from each run and stack them, each row tagged with its run's identity.

    Args:
        run_dirs: The run directories, each with the record of `write_run_record`.
        read: Reads a run's table from its directory.
        columns: The table's columns and dtypes.
        identity_columns: The identity fields of the run record added as columns, and their dtypes.

    Returns:
        pd.DataFrame: The rows of every run, with the identity columns first.
    """
    schema = identity_columns | columns
    frames = []
    for run in run_dirs:
        identity = read_run_record(run)["identity"]
        frame = read(run)
        for column in identity_columns:
            frame[column] = identity[column]
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=list(schema)).astype(schema)
    return pd.concat(frames, ignore_index=True)[list(schema)].astype(schema)


@contextmanager
def open_run(run_dir: Path) -> Iterator[Path]:
    """Yield a working directory that becomes `run_dir` only if the block completes.

    A run directory that exists is therefore always a finished run. Leftovers of a
    crashed attempt live under a different name and are discarded on the next attempt.

    Args:
        run_dir: The directory the finished run is moved to.

    Returns:
        Iterator[Path]: The working directory to write the run's files into.
    """
    work_dir = run_dir.with_name(f"{run_dir.name}.partial")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    yield work_dir
    work_dir.rename(run_dir)


@contextmanager
def resume_run(run_dir: Path) -> Iterator[Path]:
    """Yield a working directory that keeps what earlier attempts wrote, and becomes `run_dir` when the block completes.

    For stages whose tool resumes on its own, such as a SWE-agent batch that skips finished tasks.

    Args:
        run_dir: The directory the finished run is moved to.

    Returns:
        Iterator[Path]: The working directory, created if this is the first attempt.
    """
    work_dir = run_dir.with_name(f"{run_dir.name}.partial")
    work_dir.mkdir(parents=True, exist_ok=True)
    yield work_dir
    work_dir.rename(run_dir)


def write_run_record(
    work_dir: Path,
    *,
    stage: str,
    resolved_config: str,
    identity: dict[str, Any],
    environment: dict[str, Any],
) -> None:
    """Save what produced a run: its configuration, command line, code revision and environment.

    Args:
        work_dir: The run's directory.
        stage: The name of the stage that wrote the run.
        resolved_config: The run's Hydra configuration with every interpolation resolved, as YAML.
        identity: The choices that name the run, such as the variant. Later stages read these.
        environment: What the configuration does not hold, such as the weights commit or the GPU.
    """
    (work_dir / "config.yaml").write_text(resolved_config)
    write_json(
        work_dir / _RECORD_FILE,
        {
            "stage": stage,
            "identity": identity,
            "environment": environment,
            "command": sys.argv,
            "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_revision": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain")),
        },
    )


def read_run_record(run_dir: Path) -> dict[str, Any]:
    """Read the record a stage wrote with `write_run_record`.

    Args:
        run_dir: The run's directory.

    Returns:
        dict[str, Any]: The record, with `identity` and `environment` among its keys.
    """
    return read_json(run_dir / _RECORD_FILE)


def write_json(path: Path, value: dict[str, Any]) -> None:
    """Write a dictionary as indented JSON.

    Args:
        path: The file to write.
        value: The dictionary to write.
    """
    path.write_text(json.dumps(value, indent=2) + "\n")


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON file.

    Args:
        path: The file to read.

    Returns:
        dict[str, Any]: Its content.
    """
    return json.loads(path.read_text())


def _git(*arguments: str) -> str | None:
    """Return the output of a git command, or None when it fails, as in a repository without commits."""
    result = subprocess.run(["git", *arguments], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None
