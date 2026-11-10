import json
import shutil
import subprocess
import sys
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


@contextmanager
def open_run(run_dir: Path) -> Iterator[Path]:
    """Yield a working directory that becomes `run_dir` only if the block completes.

    A run directory that exists is therefore always a finished run. Leftovers of a
    crashed attempt live under a different name and are discarded on the next attempt.
    """
    work_dir = run_dir.with_name(f'{run_dir.name}.partial')
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    yield work_dir
    work_dir.rename(run_dir)


def write_run_record(work_dir: Path, *, stage: str, resolved_config: str, identity: dict) -> None:
    """Save what produced a run: its configuration, command line, and code revision.

    `identity` holds the choices that name the run, such as model and variant.
    Later stages read it instead of parsing the configuration of an earlier stage.
    """
    (work_dir / 'config.yaml').write_text(resolved_config)
    write_json(
        work_dir / 'run.json',
        {
            'stage': stage,
            'identity': identity,
            'command': sys.argv,
            'started_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'git_revision': _git('rev-parse', 'HEAD'),
            'git_dirty': bool(_git('status', '--porcelain')),
        },
    )


def read_identity(run_dir: Path) -> dict:
    return read_json(run_dir / 'run.json')['identity']


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + '\n')


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open('w') as file:
        for row in rows:
            file.write(json.dumps(row) + '\n')


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as file:
        return [json.loads(line) for line in file]


def _git(*arguments: str) -> str | None:
    """Return the output of a git command, or None when it fails, as in a repository without commits."""
    result = subprocess.run(['git', *arguments], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None
