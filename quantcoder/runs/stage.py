import contextlib
import dataclasses
import datetime
import json
import os
import pathlib
import shutil
import subprocess
import sys
from collections.abc import Iterator, Mapping
from typing import Any

import omegaconf
import pandas as pd

from quantcoder import model_variants, tables

_RECORD_FILE = "run.json"
# Records, for each table saved into a finished run, the code that computed it.
_DERIVED_RECORD_FILE = "derived.json"
# A run directory is written under this suffix and renamed when the run finishes.
_PARTIAL_SUFFIX = ".partial"


@dataclasses.dataclass(frozen=True, slots=True)
class Stage:
    """A pipeline stage, which keeps its runs under `<output_root>/<name>/<variant>/`."""

    name: str
    # The identity fields a run has beyond its variant, each a level of the run directory, with their dtypes.
    extra_identity_columns: Mapping[str, str] = dataclasses.field(default_factory=dict)
    # Whether every start is a new run in a timestamped directory, as for a server.
    timestamped: bool = False

    def run_of(
        self,
        *,
        output_root: str,
        variant: model_variants.ModelVariant,
        **extra_identity: str,
    ) -> "StageRun":
        """Return the run of a variant.

        Args:
            output_root: The directory every stage writes under.
            variant: The model variant the run is for.
            **extra_identity: A value for each of the stage's `extra_identity_columns`.

        Returns:
            StageRun: The run, which may or may not exist yet.
        """
        run_dir = pathlib.Path(output_root) / self.name / variant.name
        for key in self.extra_identity_columns:
            run_dir /= extra_identity[key]
        if self.timestamped:
            run_dir /= datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        return StageRun(
            stage_name=self.name,
            dir=run_dir,
            identity=variant.identity()
            | {key: extra_identity[key] for key in self.extra_identity_columns},
        )

    def collect(
        self,
        *,
        output_root: str,
        table: type[tables.Table],
        variant: model_variants.ModelVariant | None = None,
    ) -> pd.DataFrame:
        """Stack one table from every finished run that saved it, each row tagged with its run's identity.

        Args:
            output_root: The directory every stage writes under.
            table: The table read from each run.
            variant: The only variant whose runs are read, or None to read the runs of every variant.

        Returns:
            pd.DataFrame: The rows of every run, with the identity columns first.
        """
        identity_columns = model_variants.ModelVariant.IDENTITY_COLUMNS | dict(
            self.extra_identity_columns
        )
        schema = identity_columns | table.COLUMNS
        frames = []
        for run_dir in self._finished_run_dirs(output_root, variant=variant):
            path = run_dir / table.FILE_NAME
            if not path.exists():
                continue
            identity = json.loads((run_dir / _RECORD_FILE).read_text())["identity"]
            frames.append(
                table.load(path).frame.assign(
                    **{column: identity[column] for column in identity_columns}
                )
            )
        if not frames:
            return pd.DataFrame(columns=list(schema)).astype(schema)
        return pd.concat(frames, ignore_index=True)[list(schema)].astype(schema)

    def _finished_run_dirs(
        self, output_root: str, *, variant: model_variants.ModelVariant | None
    ) -> list[pathlib.Path]:
        """Return the directories that hold a run record, outside any partial run, of one variant or of all."""
        stage_dir = pathlib.Path(output_root) / self.name
        search_dir = stage_dir if variant is None else stage_dir / variant.name
        return sorted(
            path.parent
            for path in search_dir.rglob(_RECORD_FILE)
            if not any(
                part.endswith(_PARTIAL_SUFFIX)
                for part in path.relative_to(stage_dir).parts
            )
        )


@dataclasses.dataclass(frozen=True, slots=True)
class StageRun:
    """One run of a stage: its directory and the identity its record holds."""

    stage_name: str
    dir: pathlib.Path
    identity: dict[str, Any]

    @property
    def is_finished(self) -> bool:
        """Whether the run directory exists, which happens only when the run finished."""
        return self.dir.exists()

    @contextlib.contextmanager
    def open(
        self, *, config: omegaconf.DictConfig, environment: dict[str, Any]
    ) -> Iterator[pathlib.Path]:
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

    @contextlib.contextmanager
    def resume(
        self, *, config: omegaconf.DictConfig, environment: dict[str, Any]
    ) -> Iterator[pathlib.Path]:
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

    def create(
        self, *, config: omegaconf.DictConfig, environment: dict[str, Any]
    ) -> pathlib.Path:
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

    def save_derived(self, table: tables.Table) -> None:
        """Save into the finished run a table computed from its own files, replacing an earlier one.

        The table is written under a temporary name and renamed, so a reader never sees half
        of it. The code revision that computed it is recorded apart from the run's record,
        which keeps describing the run itself.

        Args:
            table: The table, saved under its `FILE_NAME`.
        """
        path = self.dir / table.FILE_NAME
        temporary_path = path.with_name(f".{path.name}.tmp")
        table.save(temporary_path)
        os.replace(temporary_path, path)
        record_path = self.dir / _DERIVED_RECORD_FILE
        records = json.loads(record_path.read_text()) if record_path.exists() else {}
        records[table.FILE_NAME] = {
            "computed_at": datetime.datetime.now(datetime.UTC).isoformat(
                timespec="seconds"
            ),
            "git_revision": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain")),
        }
        record_path.write_text(json.dumps(records, indent=2) + "\n")

    def record(self) -> dict[str, Any]:
        """Read the record of the finished run.

        Returns:
            dict[str, Any]: The record, with `identity`, `environment` and `git_revision` among its keys.
        """
        return json.loads((self.dir / _RECORD_FILE).read_text())

    def _work_dir(self) -> pathlib.Path:
        """Return the directory the run is written in until it finishes."""
        return self.dir.with_name(self.dir.name + _PARTIAL_SUFFIX)

    def _write_record(
        self,
        run_dir: pathlib.Path,
        *,
        config: omegaconf.DictConfig,
        environment: dict[str, Any],
    ) -> None:
        """Save what produced the run: its config, command line, code revision and environment."""
        (run_dir / "config.yaml").write_text(
            omegaconf.OmegaConf.to_yaml(config, resolve=True)
        )
        record = {
            "stage": self.stage_name,
            "identity": self.identity,
            "environment": environment,
            "command": sys.argv,
            "started_at": datetime.datetime.now(datetime.UTC).isoformat(
                timespec="seconds"
            ),
            "git_revision": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain")),
        }
        (run_dir / _RECORD_FILE).write_text(json.dumps(record, indent=2) + "\n")


def _git(*arguments: str) -> str | None:
    """Return the output of a git command, or None when it fails, as in a repository without commits."""
    result = subprocess.run(["git", *arguments], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None
