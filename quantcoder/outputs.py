import contextlib
import dataclasses
import enum
import pathlib
import shutil
from collections.abc import Iterator
from typing import Any, Self

import yaml

from quantcoder import variants

# Directory every stage writes under
OUTPUT_ROOT = pathlib.Path("outputs")
# Ends the name of an output directory that is still a draft; dropped once the stage finishes.
_DRAFT_SUFFIX = ".partial"
_CONFIG_FILE = "config.yaml"


class Stage(enum.StrEnum):
    """A pipeline stage that keeps its outputs under `outputs/<stage>/<variant>/`."""

    QUANTIZE = "quantize"
    SERVE = "serve"
    FIDELITY_COMPARE = "fidelity_compare"
    LIVECODEBENCH_GENERATE = "livecodebench_generate"
    LIVECODEBENCH_GRADE = "livecodebench_grade"
    SWE_BENCH_SOLVE = "swe_bench_solve"
    SWE_BENCH_GRADE = "swe_bench_grade"


@dataclasses.dataclass(frozen=True, slots=True)
class OutputWriter:
    """Writes the output of a stage for one model variant, unless it is already saved.

    Attributes:
        stage: The stage that writes the output.
        config: The stage's config, which is saved with the output.
        output_name: What tells apart the outputs of one variant, such as `greedy`, or None when a
            variant has a single output. It names a subdirectory of the variant's.
    """

    stage: Stage
    config: variants.VariantConfig
    output_name: str | None = None

    @property
    def dir(self) -> pathlib.Path:
        """The directory of the output, which may or may not exist yet."""
        return _output_dir(
            stage=self.stage, variant=self.config.variant, output_name=self.output_name
        )

    def is_already_saved(self) -> bool:
        """Return whether the output was already saved, whatever its settings.

        Returns:
            bool: Whether the output directory exists, which for an output written with `draft`
                happens only when the stage finished.
        """
        return self.dir.exists()

    @contextlib.contextmanager
    def draft(self) -> Iterator[pathlib.Path]:
        """Yield a fresh draft directory.
        
        Becomes the output directory only if the block completes.

        Yields:
            Path: The draft directory to write the output's files into.

        Raises:
            FileExistsError: If the output is already saved.
        """
        if self.is_already_saved():
            raise FileExistsError(f"{self.dir} already exists")
        
        draft_dir = self.dir.with_name(self.dir.name + _DRAFT_SUFFIX)
        # If a draft is already present, delete it
        if draft_dir.exists():
            shutil.rmtree(draft_dir)
        
        draft_dir.mkdir(parents=True)
        _save_config(self.config, output_dir=draft_dir)
        yield draft_dir
        
        # Once the caller finishes, rename the directory
        draft_dir.rename(self.dir)
        print(f"Output directory: {self.dir}")

    def create(self) -> pathlib.Path:
        """Create the output directory at once.

        Returns:
            Path: The output directory.
        """
        self.dir.mkdir(parents=True)
        _save_config(self.config, output_dir=self.dir)
        return self.dir


@dataclasses.dataclass(frozen=True, slots=True)
class SavedOutput:
    """The output of a stage for one model variant.

    Attributes:
        stage: The stage that wrote the output.
        variant: The model variant the output is for.
        output_name: What tells apart the outputs of one variant.

    Raises:
        FileNotFoundError: If there is no such output.
    """

    stage: Stage
    variant: variants.ModelVariant
    output_name: str | None = None

    def __post_init__(self) -> None:
        """Check that the output exists."""
        if not self.dir.exists():
            raise FileNotFoundError(
                f"{self.dir} does not exist: run scripts/{self.stage}.py for {self.variant.name} first"
            )

    @classmethod
    def find(
        cls,
        *,
        stage: Stage,
        containing: str,
        variant: variants.ModelVariant | None = None,
        output_name: str | None = None,
    ) -> list[Self]:
        """Return the saved outputs of a stage that hold a given file.

        Args:
            stage: The stage whose outputs are searched.
            containing: The name of the file an output must hold. A server that stopped before it
                was ready, for example, has an output without memory metrics.
            variant: The only variant whose outputs are returned, or None for every variant.
            output_name: The only output name whose outputs are returned, or None for every output.

        Returns:
            list[Self]: The outputs, sorted by directory, without those still being written.
        """
        found_outputs = []
        for variant_dir in sorted(
            (OUTPUT_ROOT / stage).glob("*" if variant is None else variant.name)
        ):
            # A variant's directory is either its single output or holds its named outputs
            has_single_output = (variant_dir / _CONFIG_FILE).exists()
            output_dirs = (
                [variant_dir] if has_single_output else sorted(variant_dir.glob("*"))
            )
            for output_dir in output_dirs:
                found_name = None if has_single_output else output_dir.name
                if output_name is not None and found_name != output_name:
                    continue
                is_draft = output_dir.name.endswith(_DRAFT_SUFFIX)
                if is_draft or not (output_dir / containing).exists():
                    continue
                found_outputs.append(
                    cls(
                        stage=stage,
                        variant=_read_variant(output_dir)
                        if variant is None
                        else variant,
                        output_name=found_name,
                    )
                )
        return found_outputs

    @property
    def dir(self) -> pathlib.Path:
        """The directory of the output."""
        return _output_dir(
            stage=self.stage, variant=self.variant, output_name=self.output_name
        )

    def read_config(self) -> dict[str, Any]:
        """Read the config the stage was started with.

        Returns:
            dict[str, Any]: The config, as nested dictionaries.
        """
        return _load_config(self.dir)


def _output_dir(
    *, stage: Stage, variant: variants.ModelVariant, output_name: str | None
) -> pathlib.Path:
    """Return the directory of a stage output, which may or may not exist."""
    return OUTPUT_ROOT / stage / variant.name / (output_name or "")


def _save_config(config: variants.VariantConfig, *, output_dir: pathlib.Path) -> None:
    """Save the config a stage is started with."""
    (output_dir / _CONFIG_FILE).write_text(
        yaml.safe_dump(dataclasses.asdict(config), sort_keys=False)
    )


def _load_config(output_dir: pathlib.Path) -> dict[str, Any]:
    """Read the config a stage was started with."""
    return yaml.safe_load((output_dir / _CONFIG_FILE).read_text())


def _read_variant(output_dir: pathlib.Path) -> variants.ModelVariant:
    """Read which model variant an output directory belongs to from its saved config."""
    config = _load_config(output_dir)
    return variants.ModelVariant(
        base_model=variants.BaseModel(**config["model"]),
        quantization=variants.Quantization(**config["quantization"]),
    )
