import pathlib

import datasets
import llmcompressor
import torch
import transformers
from compressed_tensors import offload
from llmcompressor import modifiers
from llmcompressor import utils as llmcompressor_utils


def quantize_model(
    *,
    base_dir: pathlib.Path,
    processor: transformers.ProcessorMixin,
    recipe: list[modifiers.Modifier],
    calibration_sequences: list[list[int]],
    max_seq_length: int,
    checkpoint_dir: pathlib.Path,
) -> None:
    """Quantize a BF16 base model on the GPU and save its compressed checkpoint with its processor.

    Args:
        base_dir: The checkpoint of the base model.
        processor: The processor of the base model.
        recipe: The llm-compressor modifiers, in the order they are applied.
        calibration_sequences: The token ids of each calibration sample, used in this order.
        max_seq_length: The most tokens a calibration sample has.
        checkpoint_dir: The directory the quantized checkpoint is written to.
    """
    # Load the base model in BF16 on the GPU
    with llmcompressor_utils.load_context(
        transformers.AutoModelForImageTextToText, load_mtp=False
    ):
        model = transformers.AutoModelForImageTextToText.from_pretrained(
            base_dir, dtype=torch.bfloat16, device_map="cuda"
        )
    offload.set_onload_device(model, "cuda")
    # Calibrate and quantize the model with the method's recipe
    llmcompressor.oneshot(
        model=model,
        processor=processor,
        recipe=recipe,
        dataset=datasets.Dataset.from_dict({"input_ids": calibration_sequences}),
        num_calibration_samples=len(calibration_sequences),
        max_seq_length=max_seq_length,
        shuffle_calibration_samples=False,
    )
    # Save the compressed checkpoint with its processor
    model.save_pretrained(checkpoint_dir, save_compressed=True)
    processor.save_pretrained(checkpoint_dir)
