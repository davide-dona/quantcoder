from dataclasses import dataclass

from quantcoder.config import ModelConfig, QuantizationConfig

_BASELINE_METHOD = 'bf16'


@dataclass(frozen=True, slots=True)
class WeightSource:
    """A pinned location of model weights on the Hugging Face Hub."""

    repo_id: str
    revision: str


@dataclass(frozen=True, slots=True)
class ModelVariant:
    """One model of the grid: a base model, kept in BF16 or quantized by one quantization method."""

    # The fields of `identity` and their dtypes as table columns.
    IDENTITY_COLUMNS = {
        'variant': 'string',
        'base_model': 'string',
        'quantization_method': 'string',
        'bits': 'Int64',
        'group_size': 'Int64',
        'is_baseline': 'bool',
    }

    base_model: str
    quantization_method: str
    bits: int | None
    group_size: int | None

    def __post_init__(self) -> None:
        if self.is_baseline != (self.bits is None and self.group_size is None):
            raise ValueError(
                f'{self.quantization_method} with bits={self.bits} and group_size={self.group_size}: the '
                f'{_BASELINE_METHOD} baseline takes precision=none, and every other method needs a bit width'
            )

    @classmethod
    def from_config(cls, model: ModelConfig, quantization: QuantizationConfig) -> 'ModelVariant':
        """Build the variant that a model and a quantization setting produce.

        Args:
            model: The base model.
            quantization: The quantization method and precision applied to it.

        Returns:
            ModelVariant: The variant, which is the BF16 baseline when the method is `bf16`.
        """
        return cls(
            base_model=model.name,
            quantization_method=quantization.method.name,
            bits=quantization.precision.bits,
            group_size=quantization.precision.group_size,
        )

    @property
    def is_baseline(self) -> bool:
        """Whether this is the unquantized model."""
        return self.quantization_method == _BASELINE_METHOD

    @property
    def name(self) -> str:
        """Return the name that identifies the variant everywhere, including its branch in the variants repo.

        Returns:
            str: For example `qwen3.5-9b-gptq-w4-g128`, or `qwen3.5-9b-bf16` for the baseline.
        """
        if self.is_baseline:
            return f'{self.base_model}-{_BASELINE_METHOD}'
        return f'{self.base_model}-{self.quantization_method}-w{self.bits}-g{self.group_size}'

    def identity(self) -> dict[str, str | int | bool | None]:
        """Return the fields that name the variant in a run record, which the sweep reads back.

        Returns:
            dict[str, str | int | bool | None]: The `IDENTITY_COLUMNS` of the variant.
        """
        return {
            'variant': self.name,
            'base_model': self.base_model,
            'quantization_method': self.quantization_method,
            'bits': self.bits,
            'group_size': self.group_size,
            'is_baseline': self.is_baseline,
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
