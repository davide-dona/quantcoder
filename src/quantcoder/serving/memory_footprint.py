import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, ClassVar, Self

# Each GiB is 1024^3 bytes = 2^30 bytes
_BYTES_PER_GIB = 1024**3
# Cache is stored in bfloat16, which is 2 bytes
_CACHE_DTYPE_BYTES = 2


@dataclass(frozen=True, slots=True)
class MemoryFootprint:
    """The GPU memory a variant needs to serve one request at its full context."""

    FILE_NAME: ClassVar[str] = 'memory.json'
    COLUMNS: ClassVar[dict[str, str]] = {'weight_gib': 'float64', 'cache_gib': 'float64', 'max_model_len': 'int64'}

    weight_gib: float
    cache_gib: float
    max_model_len: int

    def save(self, path: Path) -> None:
        """Write the footprint as JSON.

        Args:
            path: The file to write.
        """
        path.write_text(json.dumps(asdict(self), indent=2) + '\n')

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
    def of(cls, *, weight_gib: float, architecture: dict[str, Any], max_model_len: int) -> Self:
        """Build the footprint of a served Qwen3.5 model at `max_model_len` tokens.

        Args:
            weight_gib: The weight memory the server allocated, in GiB.
            architecture: The `text_config` section of the model's `config.json`.
            max_model_len: The most tokens one request holds, prompt and output together.

        Returns:
            Self: The footprint.
        """
        cache_bytes = _full_context_cache_bytes(architecture=architecture, max_model_len=max_model_len)
        return cls(weight_gib=weight_gib, cache_gib=cache_bytes / _BYTES_PER_GIB, max_model_len=max_model_len)


def _full_context_cache_bytes(*, architecture: dict[str, Any], max_model_len: int) -> int:
    """Return the cache one request of `max_model_len` tokens holds in a Qwen3.5 model.

    Args:
        architecture: The `text_config` section of the model's `config.json`.
        max_model_len: The most tokens one request holds, prompt and output together.

    Returns:
        int: The cache size in bytes.
    """
    layer_types = architecture['layer_types']
    num_full = layer_types.count('full_attention')
    num_linear = layer_types.count('linear_attention')
    if num_full + num_linear != len(layer_types):
        raise ValueError(f'Unknown layer types in {sorted(set(layer_types))}')

    key_value_per_token = 2 * architecture['num_key_value_heads'] * architecture['head_dim'] * _CACHE_DTYPE_BYTES
    full_attention = num_full * max_model_len * key_value_per_token

    state_dtype_bytes = {'float32': 4, 'bfloat16': 2, 'float16': 2}[architecture.get('mamba_ssm_dtype', 'float32')]
    key_dim = architecture['linear_num_key_heads'] * architecture['linear_key_head_dim']
    value_dim = architecture['linear_num_value_heads'] * architecture['linear_value_head_dim']
    recurrent_state = (
        architecture['linear_num_value_heads']
        * architecture['linear_key_head_dim']
        * architecture['linear_value_head_dim']
        * state_dtype_bytes
    )
    conv_state = (2 * key_dim + value_dim) * (architecture['linear_conv_kernel_dim'] - 1) * _CACHE_DTYPE_BYTES
    linear_attention = num_linear * (recurrent_state + conv_state)
    return full_attention + linear_attention
