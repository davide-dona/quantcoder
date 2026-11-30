from pathlib import Path

import torch
from transformers import (
    AutoModelForImageTextToText,
    CompressedTensorsConfig,
    PreTrainedModel,
)

from quantcoder.json_files import read_json


def load_dense_checkpoint(
    weights_dir: Path, *, gpus: list[int], memory_per_gpu: str
) -> PreTrainedModel:
    """Load a checkpoint in BF16 spread over the given GPUs only, decompressing quantized weights to dense ones.

    Args:
        weights_dir: The checkpoint, either the official BF16 one or a quantized one in the
            compressed-tensors format.
        gpus: The indices of the GPUs the model is spread over.
        memory_per_gpu: The most memory the weights take on each GPU, such as `60GiB`.

    Returns:
        PreTrainedModel: The model, in evaluation mode.
    """
    is_quantized = "quantization_config" in read_json(weights_dir / "config.json")
    model = AutoModelForImageTextToText.from_pretrained(
        weights_dir,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory=dict.fromkeys(gpus, memory_per_gpu),
        **(
            {"quantization_config": CompressedTensorsConfig(run_compressed=False)}
            if is_quantized
            else {}
        ),
    )
    return model.eval()
