import dataclasses
from typing import Any, Self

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

    IDENTITY_COLUMNS = {
        "variant": "string",
        "base_model": "string",
        "quantization_method": "string",
        "bits": "Int64",
        "is_baseline": "bool",
    }

    base_model: str
    quantization_method: str
    bits: int | None
    group_size: int | None

    @classmethod
    def of(cls, *, base_model: BaseModel, quantization: Quantization) -> Self:
        """Return the variant that a quantization makes of a base model.

        Args:
            base_model: The base model.
            quantization: The quantization applied to it.

        Returns:
            Self: The variant, which is the BF16 baseline when the method is `bf16`.
        """
        return cls(
            base_model=base_model.name,
            quantization_method=quantization.method,
            bits=quantization.bits,
            group_size=quantization.group_size,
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
        """The name that identifies the variant everywhere, including its branch on the Hub.

        For example `qwen3.5-9b-gptq-w4-g128`, or `qwen3.5-9b-bf16` for the baseline.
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
            "variant": self.name,
            "base_model": self.base_model,
            "quantization_method": self.quantization_method,
            "bits": self.bits,
            "is_baseline": self.is_baseline,
        }
