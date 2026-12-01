import dataclasses
from typing import Any, Self

from hydra import utils as hydra_utils

from quantcoder import config_schemas

BASELINE_METHOD = "bf16"


@dataclasses.dataclass(frozen=True, slots=True)
class WeightSource:
    """A pinned location of model weights on the Hugging Face Hub."""

    repo_id: str
    revision: str

    @classmethod
    def from_config(cls, model: config_schemas.ModelConfig) -> Self:
        """Return the official checkpoint of a base model.

        Args:
            model: The base model, with its Hub id and pinned commit.

        Returns:
            Self: The checkpoint's repo at the pinned commit.
        """
        return cls(repo_id=model.hf_id, revision=model.revision)


@dataclasses.dataclass(frozen=True, slots=True)
class ModelVariant:
    """One base model at one quantization method and precision."""

    IDENTITY_COLUMNS = {
        "variant": "string",
        "base_model": "string",
        "quantization_method": "string",
        "bits": "Int64",
        "group_size": "Int64",
        "is_baseline": "bool",
    }

    base_model: str
    quantization_method: str
    bits: int | None
    group_size: int | None

    def __post_init__(self) -> None:
        if self.is_baseline != (self.bits is None and self.group_size is None):
            raise ValueError(
                f"{self.quantization_method} with bits={self.bits} and group_size={self.group_size}: the "
                f"{BASELINE_METHOD} baseline takes precision=none, and every other method needs a bit width"
            )

    @classmethod
    def from_config(
        cls,
        model: config_schemas.ModelConfig,
        quantization: config_schemas.QuantizationConfig,
    ) -> Self:
        """Build a model variant from a model and quantization config.

        Args:
            model: The base model.
            quantization: The quantization method and precision applied to it.

        Returns:
            Self: The variant, which is the BF16 baseline when the method is `bf16`.
        """
        return cls(
            base_model=model.name,
            quantization_method=quantization.method.name,
            bits=quantization.precision.bits,
            group_size=quantization.precision.group_size,
        )

    @classmethod
    def baseline_of(cls, base_model: str) -> Self:
        """Return the BF16 baseline of a base model.

        Args:
            base_model: The base model's name, such as `qwen3.5-9b`.

        Returns:
            Self: The unquantized variant.
        """
        return cls(
            base_model=base_model,
            quantization_method=BASELINE_METHOD,
            bits=None,
            group_size=None,
        )

    @property
    def is_baseline(self) -> bool:
        """Whether this is the unquantized model."""
        return self.quantization_method == BASELINE_METHOD

    @property
    def name(self) -> str:
        """Return the name that identifies the variant everywhere, including its branch in the variants repo.

        Returns:
            str: For example `qwen3.5-9b-gptq-w4-g128`, or `qwen3.5-9b-bf16` for the baseline.
        """
        if self.is_baseline:
            return f"{self.base_model}-{BASELINE_METHOD}"
        return f"{self.base_model}-{self.quantization_method}-w{self.bits}-g{self.group_size}"

    def identity(self) -> dict[str, str | int | bool | None]:
        """Return the fields that name the variant in a run record, which later stages read back.

        Returns:
            dict[str, str | int | bool | None]: The `IDENTITY_COLUMNS` of the variant, `variant` being its name.
        """
        return {
            column: self.name if column == "variant" else getattr(self, column)
            for column in self.IDENTITY_COLUMNS
        }

    def weight_source(self, *, base: WeightSource, hf_repo_id: str) -> WeightSource:
        """Return where the weights of this variant are published.

        Args:
            base: The official checkpoint of the model, pinned to one commit.
            hf_repo_id: The repo that holds every quantized variant, one branch each.

        Returns:
            WeightSource: The official checkpoint for the baseline, otherwise the variant's branch.
        """
        if self.is_baseline:
            return base
        return WeightSource(repo_id=hf_repo_id, revision=self.name)


def quantization_recipe(quantization: config_schemas.QuantizationConfig) -> list[Any]:
    """Build the llm-compressor modifiers that quantize a model to one method and precision.

    Every method quantizes the weights of the Linear layers outside `ignore`, in groups
    along each row, each group with its own scale.

    Args:
        quantization: A quantized method, whose `modifier` rounds the weights, and its precision.

    Returns:
        list[Any]: The method's preparation modifiers, then the modifier that rounds the weights.
    """
    method = quantization.method
    precision = quantization.precision
    weights = {
        "num_bits": precision.bits,
        "type": "int",
        "symmetric": method.symmetric,
        "strategy": "group",
        "group_size": precision.group_size,
    }
    return [
        *hydra_utils.instantiate(method.preparation, _convert_="all"),
        hydra_utils.instantiate(
            method.modifier,
            ignore=method.ignore,
            config_groups={
                "decoder_linears": {"targets": ["Linear"], "weights": weights}
            },
            _convert_="all",
        ),
    ]
