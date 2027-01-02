import contextlib
import dataclasses
import datetime
import enum
import json
import pathlib
import shutil
import subprocess
import sys
from collections.abc import Iterator
from typing import Any

import pandas as pd
import yaml

from quantcoder import model_variants, tables

# The directory every stage writes under, relative to where a script is started.
OUTPUT_ROOT = pathlib.Path("outputs")
# Where a quantize run keeps its checkpoint.
CHECKPOINT_DIR_NAME = "checkpoint"
_RECORD_FILE = "run.json"
_CONFIG_FILE = "config.yaml"
# A run directory is written under this suffix and renamed when the run finishes.
_PARTIAL_SUFFIX = ".partial"
# The metadata key that marks the config fields declared with `execution_field`.
_IS_EXECUTION = "is_execution"


class Stage(enum.StrEnum):
    """A pipeline stage that keeps its runs under `outputs/<stage>/<variant>/`."""

    QUANTIZE = "quantize"
    SERVE = "serve"
    FIDELITY_COMPARE = "fidelity_compare"
    LIVECODEBENCH_GENERATE = "livecodebench_generate"
    LIVECODEBENCH_GRADE = "livecodebench_grade"
    SWE_BENCH_SOLVE = "swe_bench_solve"
    SWE_BENCH_GRADE = "swe_bench_grade"


def execution_field() -> Any:
    """Declare a config field that changes how a run executes but not its results, such as the number of workers.

    Returns:
        Any: The dataclass field, which has no default.
    """
    return dataclasses.field(metadata={_IS_EXECUTION: True})


@dataclasses.dataclass(frozen=True, slots=True)
class StageRun:
    """One run of a stage for one model variant.

    Attributes:
        stage: The stage that is run.
        variant: The model variant the run is for.
        run_name: What tells apart the runs of one variant, such as `greedy`, or None when a
            variant has a single run. It names a subdirectory of the variant's.
    """

    stage: Stage
    variant: model_variants.ModelVariant
    run_name: str | None = None

    @property
    def dir(self) -> pathlib.Path:
        """The directory of the run, which may or may not exist yet."""
        return OUTPUT_ROOT / self.stage / self.variant.name / (self.run_name or "")

    def is_finished(self, config: Any) -> bool:
        """Return whether the run already finished with the same settings.

        The fields declared with `execution_field` are not compared.

        Args:
            config: The stage's config dataclass, as requested now.

        Returns:
            bool: Whether the run directory exists, which happens only when the run finished.

        Raises:
            ValueError: If the run finished with other settings.
        """
        if not self.dir.exists():
            return False
        execution_names = {
            field.name
            for field in dataclasses.fields(config)
            if field.metadata.get(_IS_EXECUTION)
        }
        saved, requested = (
            _flatten(
                {
                    name: value
                    for name, value in settings.items()
                    if name not in execution_names
                }
            )
            for settings in (self.read_config(), dataclasses.asdict(config))
        )
        differences = [
            f"  {name}: saved {saved.get(name, 'nothing')}, requested {requested.get(name, 'nothing')}"
            for name in sorted(saved.keys() | requested.keys())
            if name not in saved
            or name not in requested
            or saved[name] != requested[name]
        ]
        if differences:
            raise ValueError(
                "\n".join(
                    [
                        f"{self.dir} finished with other settings:",
                        *differences,
                        "Move that directory away to run the stage again with the requested ones",
                    ]
                )
            )
        return True

    @contextlib.contextmanager
    def open(
        self, *, config: Any, environment: dict[str, Any]
    ) -> Iterator[pathlib.Path]:
        """Yield a fresh working directory that becomes the run directory only if the block completes.

        Leftovers of a crashed attempt are discarded, and the run directory is printed at the end.

        Args:
            config: The stage's config dataclass, saved with the run.
            environment: What the config does not hold, such as the weights commit or the GPU.

        Yields:
            Path: The working directory to write the run's files into.
        """
        work_dir = self.dir.with_name(self.dir.name + _PARTIAL_SUFFIX)
        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True)
        self._write_record(work_dir, config=config, environment=environment)
        yield work_dir
        work_dir.rename(self.dir)
        print(f"Run directory: {self.dir}")

    def create(self, *, config: Any, environment: dict[str, Any]) -> pathlib.Path:
        """Create the run directory and its record at once, for a run that never ends on its own, such as a server.

        Args:
            config: The stage's config dataclass, saved with the run.
            environment: What the config does not hold, such as the vLLM version.

        Returns:
            Path: The run directory.
        """
        self.dir.mkdir(parents=True)
        self._write_record(self.dir, config=config, environment=environment)
        return self.dir

    def read_config(self) -> dict[str, Any]:
        """Read the config the finished run was started with.

        Returns:
            dict[str, Any]: The config, as nested dictionaries.
        """
        return yaml.safe_load((self.dir / _CONFIG_FILE).read_text())

    def read_record(self) -> dict[str, Any]:
        """Read the record of what produced the run.

        Returns:
            dict[str, Any]: The record, such as the run's `started_at` and `git_revision`.
        """
        return json.loads((self.dir / _RECORD_FILE).read_text())

    def _write_record(
        self, run_dir: pathlib.Path, *, config: Any, environment: dict[str, Any]
    ) -> None:
        """Save what produced the run: its config, command line, code revision and environment."""
        (run_dir / _CONFIG_FILE).write_text(
            yaml.safe_dump(dataclasses.asdict(config), sort_keys=False)
        )
        record = {
            "stage": self.stage,
            "run_name": self.run_name,
            "environment": environment,
            "command": sys.argv,
            "started_at": datetime.datetime.now(datetime.UTC).isoformat(
                timespec="seconds"
            ),
            "git_revision": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain")),
        }
        (run_dir / _RECORD_FILE).write_text(json.dumps(record, indent=2) + "\n")


def collect(
    *,
    stage: Stage,
    table: type[tables.Table],
    variant: model_variants.ModelVariant | None = None,
) -> pd.DataFrame:
    """Stack one table from every finished run of a stage that saved it.

    Args:
        stage: The stage whose runs are read.
        table: The table read from each run.
        variant: The only variant whose runs are read, or None to read the runs of every variant.

    Returns:
        pd.DataFrame: The rows of every run, after the identity columns of the run's variant
            and its `run_name`.
    """
    schema = {
        **model_variants.VariantIdentity.COLUMNS,
        "run_name": "string",
        **table.COLUMNS,
    }
    stage_dir = OUTPUT_ROOT / stage
    search_dir = stage_dir if variant is None else stage_dir / variant.name
    frames = []
    for record_path in sorted(search_dir.rglob(_RECORD_FILE)):
        run_dir = record_path.parent
        is_partial = any(
            part.endswith(_PARTIAL_SUFFIX)
            for part in run_dir.relative_to(stage_dir).parts
        )
        if is_partial or not (run_dir / table.FILE_NAME).exists():
            continue
        record = json.loads(record_path.read_text())
        frames.append(
            table.load(run_dir).frame.assign(
                **_read_identity(run_dir).row(), run_name=record["run_name"]
            )
        )
    if not frames:
        return pd.DataFrame(columns=list(schema)).astype(schema)
    return pd.concat(
        [frame[list(schema)].astype(schema) for frame in frames], ignore_index=True
    )


def _read_identity(run_dir: pathlib.Path) -> model_variants.VariantIdentity:
    """Return the identity of the variant a run is for, from the config saved with the run."""
    config = yaml.safe_load((run_dir / _CONFIG_FILE).read_text())
    return model_variants.VariantIdentity(
        base_model=config["model"]["name"],
        quantization_method=config["quantization"]["method"],
        bits=config["quantization"]["bits"],
        group_size=config["quantization"]["group_size"],
    )


def _flatten(settings: dict[str, Any], *, prefix: str = "") -> dict[str, Any]:
    """Return nested settings as one level, named as on the command line, such as `quantization.bits`."""
    flat = {}
    for name, value in settings.items():
        if isinstance(value, dict):
            flat |= _flatten(value, prefix=f"{prefix}{name}.")
        else:
            flat[prefix + name] = value
    return flat


def _git(*arguments: str) -> str | None:
    """Return the output of a git command, or None when it fails, as outside a repository."""
    result = subprocess.run(["git", *arguments], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None
