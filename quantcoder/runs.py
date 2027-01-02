import contextlib
import dataclasses
import enum
import pathlib
import shutil
from collections.abc import Iterator
from typing import Any, Self

import yaml

from quantcoder import variants

# The directory every stage writes under, relative to where a script is started.
OUTPUT_ROOT = pathlib.Path("outputs")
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
    variant: variants.ModelVariant
    run_name: str | None = None

    @classmethod
    def find(
        cls,
        *,
        stage: Stage,
        containing: str,
        variant: variants.ModelVariant | None = None,
        run_name: str | None = None,
    ) -> list[Self]:
        """Return the saved runs of a stage that hold a given file.

        Args:
            stage: The stage whose runs are searched.
            containing: The name of the file a run must hold. A server that stopped before it
                was ready, for example, has a run without memory metrics.
            variant: The only variant whose runs are returned, or None for every variant.
            run_name: The only run name whose runs are returned, or None for every run.

        Returns:
            list[Self]: The runs, sorted by directory, without those still being written.
        """
        found_runs = []
        for variant_dir in sorted(
            (OUTPUT_ROOT / stage).glob("*" if variant is None else variant.name)
        ):
            # A variant's directory is either its single run or holds its named runs
            has_single_run = (variant_dir / _CONFIG_FILE).exists()
            run_dirs = (
                [variant_dir] if has_single_run else sorted(variant_dir.glob("*"))
            )
            for run_dir in run_dirs:
                found_name = None if has_single_run else run_dir.name
                if run_name is not None and found_name != run_name:
                    continue
                is_partial = run_dir.name.endswith(_PARTIAL_SUFFIX)
                if is_partial or not (run_dir / containing).exists():
                    continue
                found_runs.append(
                    cls(
                        stage=stage,
                        variant=_read_variant(run_dir) if variant is None else variant,
                        run_name=found_name,
                    )
                )
        return found_runs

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
    def open(self, config: Any) -> Iterator[pathlib.Path]:
        """Yield a fresh working directory that becomes the run directory only if the block completes.

        Leftovers of a crashed attempt are discarded, and the run directory is printed at the end.

        Args:
            config: The stage's config dataclass, saved with the run.

        Yields:
            Path: The working directory to write the run's files into.
        """
        work_dir = self.dir.with_name(self.dir.name + _PARTIAL_SUFFIX)
        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True)
        _save_config(config, run_dir=work_dir)
        yield work_dir
        work_dir.rename(self.dir)
        print(f"Run directory: {self.dir}")

    def create(self, config: Any) -> pathlib.Path:
        """Create the run directory at once, for a run that never ends on its own, such as a server.

        Args:
            config: The stage's config dataclass, saved with the run.

        Returns:
            Path: The run directory.
        """
        self.dir.mkdir(parents=True)
        _save_config(config, run_dir=self.dir)
        return self.dir

    def read_config(self) -> dict[str, Any]:
        """Read the config the finished run was started with.

        Returns:
            dict[str, Any]: The config, as nested dictionaries.
        """
        return _read_config(self.dir)


def _save_config(config: Any, *, run_dir: pathlib.Path) -> None:
    """Save the config a run is started with."""
    (run_dir / _CONFIG_FILE).write_text(
        yaml.safe_dump(dataclasses.asdict(config), sort_keys=False)
    )


def _read_config(run_dir: pathlib.Path) -> dict[str, Any]:
    """Read the config saved in a run directory."""
    return yaml.safe_load((run_dir / _CONFIG_FILE).read_text())


def _read_variant(run_dir: pathlib.Path) -> variants.ModelVariant:
    """Read which model variant a run directory belongs to from its saved config."""
    config = _read_config(run_dir)
    return variants.ModelVariant(
        base_model=variants.BaseModel(**config["model"]),
        quantization=variants.Quantization(**config["quantization"]),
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
