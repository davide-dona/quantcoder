import pathlib

from quantcoder import outputs, variants


def quantize_output(variant: variants.ModelVariant) -> outputs.SavedOutput:
    """Return the saved output of quantizing a variant on this machine.

    Args:
        variant: The quantized variant.

    Returns:
        SavedOutput: The quantize output.

    Raises:
        ValueError: If the variant is the BF16 baseline, which is never quantized.
        FileNotFoundError: If the variant was not quantized here.
    """
    if variant.is_baseline:
        raise ValueError(
            "The BF16 baseline is not quantized, so it has no local checkpoint"
        )
    return outputs.SavedOutput(stage=outputs.Stage.QUANTIZE, variant=variant)


def variant_checkpoint_dir(variant: variants.ModelVariant) -> pathlib.Path:
    """Return the checkpoint of a variant that was quantized on this machine.

    Args:
        variant: The quantized variant.

    Returns:
        Path: The directory of the weights, config and tokenizer.

    Raises:
        ValueError: If the variant is the BF16 baseline, which is never quantized.
        FileNotFoundError: If the variant was not quantized here.
    """
    return output_checkpoint_dir(quantize_output(variant).dir)


def output_checkpoint_dir(output_dir: pathlib.Path) -> pathlib.Path:
    """Return where a quantize output keeps its checkpoint.

    Args:
        output_dir: The directory of the quantize output.

    Returns:
        Path: The checkpoint's directory.
    """
    return output_dir / "checkpoint"
