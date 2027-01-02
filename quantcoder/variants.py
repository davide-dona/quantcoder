import dataclasses
from typing import Any

BASELINE_METHOD = "bf16"


@dataclasses.dataclass
class BaseModel:
    """An official BF16 checkpoint on the Hugging Face Hub, pinned to one commit."""

    name: str
    hf_id: str
    revision: str


@dataclasses.dataclass
class Quantization:
    """How a base model is quantized.

    Attributes:
        method: The method's name, `bf16` for the unquantized baseline.
        bits: The bit width of the weights, or None for the baseline.
        group_size: How many neighboring weights of a row share one scale, or None for the baseline.
        ignore: The layers left in BF16, as llm-compressor names or `re:` patterns.
        recipe: The configs of the llm-compressor modifiers, in the order they are applied.
    """

    method: str
    bits: int | None
    group_size: int | None
    ignore: list[str]
    recipe: list[Any]


@dataclasses.dataclass(frozen=True, slots=True)
class ModelVariant:
    """One base model at one quantization method and bit width."""

    base_model: BaseModel
    quantization: Quantization

    @property
    def is_baseline(self) -> bool:
        """Whether this is the unquantized model."""
        return self.quantization.method == BASELINE_METHOD

    @property
    def name(self) -> str:
        """The name that identifies the variant everywhere, including its branch on the Hub.

        For example `qwen3.5-9b-gptq-w4-g128`, or `qwen3.5-9b-bf16` for the baseline.
        """
        name = f"{self.base_model.name}-{self.quantization.method}"
        if self.is_baseline:
            return name
        return f"{name}-w{self.quantization.bits}-g{self.quantization.group_size}"


@dataclasses.dataclass
class VariantConfig:
    """The settings shared by every stage that works on one model variant."""

    model: BaseModel
    quantization: Quantization

    @property
    def variant(self) -> ModelVariant:
        """The model variant the stage works on."""
        return ModelVariant(base_model=self.model, quantization=self.quantization)
