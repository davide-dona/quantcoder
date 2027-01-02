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


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class VariantIdentity:
    """The plain facts that tell one model variant from another.

    Attributes:
        base_model: The base model's name, such as `qwen3.5-9b`.
        quantization_method: The method's name, `bf16` for the unquantized baseline.
        bits: The bit width of the weights, or None for the baseline.
        group_size: How many neighboring weights of a row share one scale, or None for the baseline.
    """

    # The columns that identify a variant in a table, each a field or property, with its pandas dtype.
    COLUMNS = {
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

    @property
    def is_baseline(self) -> bool:
        """Whether this is the unquantized model."""
        return self.quantization_method == BASELINE_METHOD

    @property
    def variant(self) -> str:
        """The variant's name, such as `qwen3.5-9b-gptq-w4-g128`, or `qwen3.5-9b-bf16` for the baseline."""
        name = f"{self.base_model}-{self.quantization_method}"
        if self.is_baseline:
            return name
        return f"{name}-w{self.bits}-g{self.group_size}"

    def row(self) -> dict[str, str | int | bool | None]:
        """Return the identity as the cells of a table row.

        Returns:
            dict[str, str | int | bool | None]: The value of each of the `COLUMNS`.
        """
        return {column: getattr(self, column) for column in self.COLUMNS}


@dataclasses.dataclass(frozen=True, slots=True)
class ModelVariant:
    """One base model at one quantization method and bit width."""

    base_model: BaseModel
    quantization: Quantization

    @property
    def identity(self) -> VariantIdentity:
        """The facts that tell this variant from the others."""
        return VariantIdentity(
            base_model=self.base_model.name,
            quantization_method=self.quantization.method,
            bits=self.quantization.bits,
            group_size=self.quantization.group_size,
        )

    @property
    def is_baseline(self) -> bool:
        """Whether this is the unquantized model."""
        return self.identity.is_baseline

    @property
    def name(self) -> str:
        """The name that identifies the variant everywhere, including its branch on the Hub."""
        return self.identity.variant
