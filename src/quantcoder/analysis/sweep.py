from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd

from quantcoder.runs import read_run_record

# The columns that say which variant a row belongs to, added to every table of a sweep.
IDENTITY_COLUMNS = {
    'variant': 'string',
    'base_model': 'string',
    'quantization_method': 'string',
    'bits': 'Int64',
    'group_size': 'Int64',
}


def collect_runs(
    run_dirs: Iterable[Path], *, read: Callable[[Path], pd.DataFrame], columns: dict[str, str]
) -> pd.DataFrame:
    """Read one table from each finished run and stack them, each row tagged with its run's variant.

    Args:
        run_dirs: The run directories, each with the `run.json` of `write_run_record`.
        read: Reads a run's table from its directory.
        columns: The table's columns and dtypes.

    Returns:
        pd.DataFrame: The rows of every run, with `IDENTITY_COLUMNS` first.
    """
    schema = IDENTITY_COLUMNS | columns
    frames = []
    for run_dir in sorted(run_dirs):
        identity = read_run_record(run_dir)['identity']
        frame = read(run_dir)
        for column in IDENTITY_COLUMNS:
            frame[column] = identity[column]
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=list(schema)).astype(schema)
    return pd.concat(frames, ignore_index=True)[list(schema)].astype(schema)


def finished_runs(stage_dir: Path, *, depth: int) -> list[Path]:
    """List the finished run directories of one stage.

    Args:
        stage_dir: The stage's output directory, such as `outputs/livecodebench`.
        depth: How many directory levels below `stage_dir` a run directory sits.

    Returns:
        list[Path]: The directories that hold a `run.json`. Partial runs never do.
    """
    pattern = '/'.join(['*'] * depth) + '/run.json'
    return sorted(path.parent for path in stage_dir.glob(pattern) if not path.parent.name.endswith('.partial'))
