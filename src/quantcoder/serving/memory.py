import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, ClassVar, Self


@dataclass(frozen=True, slots=True)
class MemoryFootprint:
    """The GPU memory a variant needs to serve one request at its full context.

    The weights are measured by vLLM as it loads them, and the cache is computed from the
    model's shape with `full_context_cache_bytes`.
    """

    FILE_NAME: ClassVar[str] = 'memory.json'
    COLUMNS: ClassVar[dict[str, str]] = {'weight_gib': 'float64', 'cache_gib': 'float64', 'context_length': 'int64'}

    weight_gib: float
    cache_gib: float
    context_length: int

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


def read_weight_memory_gib(server_log: str) -> float:
    """Return the GPU memory the variant's weights took when vLLM loaded them.

    With tensor parallelism each worker logs the memory of its own shard, and the total is
    their sum.

    Args:
        server_log: The text vLLM wrote while starting.

    Returns:
        float: The weight memory in GiB, summed over the workers.
    """
    shards = [float(match) for match in re.findall(r'Model loading took ([0-9.]+) GiB memory', server_log)]
    if not shards:
        raise ValueError('The server log has no "Model loading took" line')
    return sum(shards)


def full_context_cache_bytes(*, text_config: dict[str, Any], context_length: int, cache_dtype_bytes: int) -> int:
    """Return the GPU memory one request holds while decoding at `context_length` tokens in a Qwen3.5 model.

    Only the full-attention layers keep keys and values for every token. The
    linear-attention (Gated DeltaNet) layers keep a fixed-size state per sequence: a
    recurrent state per value head, held in `mamba_ssm_dtype`, and the last
    `linear_conv_kernel_dim - 1` inputs of their short convolution.

    Args:
        text_config: The `text_config` of the model's `config.json`.
        context_length: The number of tokens in the sequence.
        cache_dtype_bytes: The bytes per value of the key-value and convolution caches.

    Returns:
        int: The cache size in bytes.
    """
    layer_types = text_config['layer_types']
    num_full = layer_types.count('full_attention')
    num_linear = layer_types.count('linear_attention')
    if num_full + num_linear != len(layer_types):
        raise ValueError(f'Unknown layer types in {sorted(set(layer_types))}')

    key_value_per_token = 2 * text_config['num_key_value_heads'] * text_config['head_dim'] * cache_dtype_bytes
    full_attention = num_full * context_length * key_value_per_token

    state_dtype_bytes = {'float32': 4, 'bfloat16': 2, 'float16': 2}[text_config.get('mamba_ssm_dtype', 'float32')]
    key_dim = text_config['linear_num_key_heads'] * text_config['linear_key_head_dim']
    value_dim = text_config['linear_num_value_heads'] * text_config['linear_value_head_dim']
    recurrent_state = (
        text_config['linear_num_value_heads']
        * text_config['linear_key_head_dim']
        * text_config['linear_value_head_dim']
        * state_dtype_bytes
    )
    conv_state = (2 * key_dim + value_dim) * (text_config['linear_conv_kernel_dim'] - 1) * cache_dtype_bytes
    linear_attention = num_linear * (recurrent_state + conv_state)
    return full_attention + linear_attention
