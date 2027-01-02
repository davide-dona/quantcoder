import json
import pathlib
from typing import Any, Self

from quantcoder import tables

_BYTES_PER_GIB = 1024**3
# Number of bytes each dtype takes in memory. The cache is always bfloat16
_DTYPE_BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}
_CACHE_DTYPE_BYTES = _DTYPE_BYTES["bfloat16"]


class MemoryMetrics(tables.Table):
    """The GPU memory a variant needs to serve one request at its full context."""

    FILE_NAME = "memory_metrics.jsonl"
    COLUMNS = {
        "loaded_weights_gib": "float64",
        "full_context_cache_gib": "float64",
        "full_context_request_gib": "float64",  # the weights plus the cache
        "max_model_len": "int64",
    }

    @classmethod
    def of(
        cls,
        *,
        checkpoint_dir: pathlib.Path,
        loaded_weights_gib: float,
        max_model_len: int,
    ) -> Self:
        """Measure the memory of a served Qwen3.5 model at `max_model_len` tokens.

        Args:
            checkpoint_dir: The checkpoint the server loaded, whose `config.json` gives the model's shape.
            loaded_weights_gib: The weight memory the server allocated, in GiB.
            max_model_len: The most tokens one request holds, prompt and output together.

        Returns:
            Self: The metrics.
        """
        cache_gib = (
            _full_context_cache_bytes(
                architecture=json.loads((checkpoint_dir / "config.json").read_text())[
                    "text_config"
                ],
                max_model_len=max_model_len,
            )
            / _BYTES_PER_GIB
        )
        return cls.from_rows(
            [
                {
                    "loaded_weights_gib": loaded_weights_gib,
                    "full_context_cache_gib": cache_gib,
                    "full_context_request_gib": loaded_weights_gib + cache_gib,
                    "max_model_len": max_model_len,
                }
            ]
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
