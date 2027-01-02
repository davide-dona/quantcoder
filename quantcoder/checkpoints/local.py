import pathlib

from quantcoder import runs, variants


def quantize_run(variant: variants.ModelVariant) -> runs.StageRun:
    """Return the finished run that quantized a variant on this machine.

    Args:
        variant: The quantized variant.

    Returns:
        StageRun: The quantize run, whose directory exists.

    Raises:
        ValueError: If the variant is the BF16 baseline, which is never quantized.
        FileNotFoundError: If the variant was not quantized here.
    """
    if variant.is_baseline:
        raise ValueError(
            "The BF16 baseline is not quantized, so it has no local checkpoint"
        )
    run = runs.StageRun(stage=runs.Stage.QUANTIZE, variant=variant)
    if not run.dir.exists():
        raise FileNotFoundError(
            f"{run.dir} does not exist: run scripts/quantize.py for {variant.name} first"
        )
    return run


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
    return run_checkpoint_dir(quantize_run(variant).dir)


def run_checkpoint_dir(run_dir: pathlib.Path) -> pathlib.Path:
    """Return where a quantize run keeps its checkpoint.

    Args:
        run_dir: The directory of the quantize run.

    Returns:
        Path: The checkpoint's directory.
    """
    return run_dir / "checkpoint"
