import shutil
import subprocess
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from omegaconf import DictConfig, OmegaConf

from quantcoder.json_files import read_json, write_json
from quantcoder.model_variants import ModelVariant
from quantcoder.tables import Table

_RECORD_FILE = "run.json"
# A run directory is written under this suffix and renamed when the run finishes.
_PARTIAL_SUFFIX = ".partial"


@dataclass(frozen=True, slots=True)
class Stage:
    """A pipeline stage, which keeps its runs under `<output_root>/<name>/<variant>/`."""

    name: str
    # The identity fields a run has beyond its variant, each a level of the run directory, with their dtypes.
    extra_identity_columns: Mapping[str, str] = field(default_factory=dict)
    # Whether every start is a new run in a timestamped directory, as for a server.
    timestamped: bool = False

    def run_of(
        self, *, output_root: str, variant: ModelVariant, **extra_identity: str
    ) -> "StageRun":
        """Return the run of a variant.

        Args:
            output_root: The directory every stage writes under.
            variant: The model variant the run is for.
            **extra_identity: A value for each of the stage's `extra_identity_columns`.

        Returns:
            StageRun: The run, which may or may not exist yet.
        """
        run_dir = Path(output_root) / self.name / variant.name
        for key in self.extra_identity_columns:
            run_dir /= extra_identity[key]
        if self.timestamped:
            run_dir /= datetime.now().strftime("%Y%m%d-%H%M%S")
        return StageRun(
            stage_name=self.name,
            dir=run_dir,
            identity=variant.identity()
            | {key: extra_identity[key] for key in self.extra_identity_columns},
        )

    def collect(self, *, output_root: str, table: type[Table]) -> pd.DataFrame:
        """Stack one table from every finished run that saved it, each row tagged with its run's identity.

        Args:
            output_root: The directory every stage writes under.
            table: The table read from each run.

        Returns:
            pd.DataFrame: The rows of every run, with the identity columns first.
        """
        identity_columns = ModelVariant.IDENTITY_COLUMNS | dict(
            self.extra_identity_columns
        )
        schema = identity_columns | table.COLUMNS
        frames = []
        for run_dir in self._finished_run_dirs(output_root):
            path = run_dir / table.FILE_NAME
            if not path.exists():
                continue
            identity = read_json(run_dir / _RECORD_FILE)["identity"]
            frames.append(
                table.load(path).frame.assign(
                    **{column: identity[column] for column in identity_columns}
                )
            )
        if not frames:
            return pd.DataFrame(columns=list(schema)).astype(schema)
        return pd.concat(frames, ignore_index=True)[list(schema)].astype(schema)

    def _finished_run_dirs(self, output_root: str) -> list[Path]:
        """Return the directories that hold a run record, outside any partial run."""
        stage_dir = Path(output_root) / self.name
        return sorted(
            path.parent
            for path in stage_dir.rglob(_RECORD_FILE)
            if not any(
                part.endswith(_PARTIAL_SUFFIX)
                for part in path.relative_to(stage_dir).parts
            )
        )


@dataclass(frozen=True, slots=True)
class StageRun:
    """One run of a stage: its directory and the identity its record holds."""

    stage_name: str
    dir: Path
    identity: dict[str, Any]

    @property
    def is_finished(self) -> bool:
        """Whether the run directory exists, which happens only when the run finished."""
        return self.dir.exists()

    @contextmanager
    def open(
        self, *, config: DictConfig, environment: dict[str, Any]
    ) -> Iterator[Path]:
        """Yield a fresh working directory that becomes the run directory only if the block completes.

        Leftovers of a crashed attempt are discarded.

        Args:
            config: The stage's composed config, saved with the run.
            environment: What the config does not hold, such as the weights commit or the GPU.

        Returns:
            Iterator[Path]: The working directory to write the run's files into.
        """
        work_dir = self._work_dir()
        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True)
        self._write_record(work_dir, config=config, environment=environment)
        yield work_dir
        work_dir.rename(self.dir)

    @contextmanager
    def resume(
        self, *, config: DictConfig, environment: dict[str, Any]
    ) -> Iterator[Path]:
        """Yield a working directory that keeps what earlier attempts wrote, and becomes the run directory when the block completes.

        Args:
            config: The stage's composed config, saved with the run.
            environment: What the config does not hold, such as the tool versions.

        Returns:
            Iterator[Path]: The working directory, created on the first attempt.
        """
        work_dir = self._work_dir()
        work_dir.mkdir(parents=True, exist_ok=True)
        self._write_record(work_dir, config=config, environment=environment)
        yield work_dir
        work_dir.rename(self.dir)

    def create(self, *, config: DictConfig, environment: dict[str, Any]) -> Path:
        """Create the run directory and its record at once, for a run that never ends on its own, such as a server.

        Args:
            config: The stage's composed config, saved with the run.
            environment: What the config does not hold, such as the vLLM version.

        Returns:
            Path: The run directory.
        """
        self.dir.mkdir(parents=True)
        self._write_record(self.dir, config=config, environment=environment)
        return self.dir

    def record(self) -> dict[str, Any]:
        """Read the record of the finished run.

        Returns:
            dict[str, Any]: The record, with `identity`, `environment` and `git_revision` among its keys.
        """
        return read_json(self.dir / _RECORD_FILE)

    def _work_dir(self) -> Path:
        """Return the directory the run is written in until it finishes."""
        return self.dir.with_name(self.dir.name + _PARTIAL_SUFFIX)

    def _write_record(
        self, run_dir: Path, *, config: DictConfig, environment: dict[str, Any]
    ) -> None:
        """Save what produced the run: its config, command line, code revision and environment."""
        (run_dir / "config.yaml").write_text(OmegaConf.to_yaml(config, resolve=True))
        write_json(
            run_dir / _RECORD_FILE,
            {
                "stage": self.stage_name,
                "identity": self.identity,
                "environment": environment,
                "command": sys.argv,
                "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "git_revision": _git("rev-parse", "HEAD"),
                "git_dirty": bool(_git("status", "--porcelain")),
            },
        )


def _git(*arguments: str) -> str | None:
    """Return the output of a git command, or None when it fails, as in a repository without commits."""
    result = subprocess.run(["git", *arguments], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None
