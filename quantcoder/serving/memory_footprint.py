import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, ClassVar, Self

# Each GiB is 1024^3 bytes = 2^30 bytes
_BYTES_PER_GIB = 1024**3
# Number of bytes each dtype takes in memory. The cache is always bfloat16
_DTYPE_BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}
_CACHE_DTYPE_BYTES = _DTYPE_BYTES["bfloat16"]


@dataclass(frozen=True, slots=True)
class MemoryFootprint:
    """The GPU memory a variant needs to serve one request at its full context."""

    FILE_NAME: ClassVar[str] = "memory.json"
    COLUMNS: ClassVar[dict[str, str]] = {
        "loaded_weights_gib": "float64",
        "full_context_cache_gib": "float64",
        "max_model_len": "int64",
    }

    loaded_weights_gib: float
    full_context_cache_gib: float
    max_model_len: int

    def save(self, path: Path) -> None:
        """Write the footprint as JSON.

        Args:
            path: The file to write.
        """
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read a footprint written by `save`.

        Args:
            path: The file to read.

        Returns:
            Self: The footprint.
        """
        return cls(**json.loads(path.read_text()))

    @classmethod
    def of(
        cls,
        *,
        loaded_weights_gib: float,
        architecture: dict[str, Any],
        max_model_len: int,
    ) -> Self:
        """Build the footprint of a served Qwen3.5 model at `max_model_len` tokens.

        Args:
            loaded_weights_gib: The weight memory the server allocated, in GiB.
            architecture: The `text_config` section of the model's `config.json`.
            max_model_len: The most tokens one request holds, prompt and output together.

        Returns:
            Self: The footprint.
        """
        cache_bytes = _full_context_cache_bytes(
            architecture=architecture, max_model_len=max_model_len
        )
        return cls(
            loaded_weights_gib=loaded_weights_gib,
            full_context_cache_gib=cache_bytes / _BYTES_PER_GIB,
            max_model_len=max_model_len,
        )


def _full_context_cache_bytes(
    *, architecture: dict[str, Any], max_model_len: int
) -> int:
    """Return the cache one request of `max_model_len` tokens holds in a Qwen3.5 model.

    Args:
        architecture: The `text_config` section of the model's `config.json`.
        max_model_len: The most tokens one request holds, prompt and output together.

    Returns:
        int: The cache size in bytes.
    """
    # Retrieve the number of full and linear attention layers
    layer_types = architecture["layer_types"]
    num_full_attention_layers = layer_types.count("full_attention")
    num_linear_attention_layers = layer_types.count("linear_attention")
    if num_full_attention_layers + num_linear_attention_layers != len(layer_types):
        raise ValueError(f"Unknown layer types in {sorted(set(layer_types))}")

    # Each token stores one key and one value for every KV head.
    kv_bytes_per_token_per_layer = (
        2
        * architecture["num_key_value_heads"]
        * architecture["head_dim"]
        * _CACHE_DTYPE_BYTES
    )
    full_attention_bytes = (
        num_full_attention_layers * max_model_len * kv_bytes_per_token_per_layer
    )

    num_value_heads = architecture["linear_num_value_heads"]
    key_head_dim = architecture["linear_key_head_dim"]
    value_head_dim = architecture["linear_value_head_dim"]

    # The recurrent state has its own dtype, separate from the rest of the cache.
    state_dtype_bytes = _DTYPE_BYTES[architecture.get("mamba_ssm_dtype", "float32")]
    # One (key_head_dim x value_head_dim) matrix per value head.
    recurrent_state_bytes_per_layer = (
        num_value_heads * key_head_dim * value_head_dim * state_dtype_bytes
    )

    # The causal conv runs over the concatenated q, k and v projections (q and k
    # share key_dim, hence the 2), and remembers its last kernel_size - 1 inputs.
    key_dim = architecture["linear_num_key_heads"] * key_head_dim
    value_dim = num_value_heads * value_head_dim
    conv_channels = 2 * key_dim + value_dim
    conv_history_len = architecture["linear_conv_kernel_dim"] - 1
    conv_state_bytes_per_layer = conv_channels * conv_history_len * _CACHE_DTYPE_BYTES

    linear_attention_bytes = num_linear_attention_layers * (
        recurrent_state_bytes_per_layer + conv_state_bytes_per_layer
    )
    return full_attention_bytes + linear_attention_bytes
