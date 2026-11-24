from typing import Any


def sequence_cache_bytes(*, text_config: dict[str, Any], context_length: int, cache_dtype_bytes: int) -> int:
    """Return the memory the cache of one sequence takes at a given context length in a Qwen3.5 model.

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
