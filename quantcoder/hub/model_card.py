import pathlib

from quantcoder import model_variants
from quantcoder.hub import checkpoints


def variant_card(
    *,
    variant: model_variants.ModelVariant,
    base_model: model_variants.BaseModel,
    corpus_hf_id: str,
    num_samples: int,
    max_seq_length: int,
) -> str:
    """Fill in the Hugging Face model card of a quantized variant, which says what was changed from the base model.

    Args:
        variant: The quantized variant.
        base_model: The base model it was quantized from.
        corpus_hf_id: The Hub id of the dataset the calibration samples were drawn from.
        num_samples: How many calibration samples were used.
        max_seq_length: The length in tokens each calibration sample was cut to.

    Returns:
        str: The card, as the README.md of the variant's branch, with its metadata header.
    """
    template = pathlib.Path(__file__).with_name("model_card.md").read_text()
    return template.format(
        variant=variant,
        base_model=base_model,
        method=variant.quantization_method.upper(),
        corpus_hf_id=corpus_hf_id,
        num_samples=num_samples,
        max_seq_length=max_seq_length,
        variants_repo=checkpoints.VARIANTS_REPO,
    )
