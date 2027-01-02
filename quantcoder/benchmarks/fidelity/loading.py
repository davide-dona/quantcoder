import pathlib

import torch
import transformers


def load_model(
    *,
    checkpoint_dir: pathlib.Path,
    gpus: list[int],
    memory_per_gpu: str,
    decompress: bool,
) -> transformers.PreTrainedModel:
    """Load a model in BF16 spread over the given GPUs only.

    Args:
        checkpoint_dir: The checkpoint, either the official BF16 one or a quantized one in the
            compressed-tensors format.
        gpus: The indices of the GPUs the model is spread over.
        memory_per_gpu: The most memory the weights take on each GPU, such as `60GiB`.
        decompress: Whether to turn the quantized weights back into dense BF16 ones, so the
            model runs the same BF16 kernels as the baseline.

    Returns:
        PreTrainedModel: The model, in evaluation mode.
    """
    model = transformers.AutoModelForImageTextToText.from_pretrained(
        checkpoint_dir,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory=dict.fromkeys(gpus, memory_per_gpu),
        **(
            {
                "quantization_config": transformers.CompressedTensorsConfig(
                    run_compressed=False
                )
            }
            if decompress
            else {}
        ),
    )
    return model.eval()
