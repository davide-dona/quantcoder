from quantcoder import hub, model_variants


def variant_card(
    *,
    variant: model_variants.ModelVariant,
    base_model: model_variants.BaseModel,
    corpus_hf_id: str,
    num_samples: int,
    max_seq_length: int,
) -> str:
    """Write the Hugging Face model card of a quantized variant, which says what was changed from the base model.

    Args:
        variant: The quantized variant.
        base_model: The base model it was quantized from.
        corpus_hf_id: The Hub id of the dataset the calibration samples were drawn from.
        num_samples: How many calibration samples were used.
        max_seq_length: The length in tokens each calibration sample was cut to.

    Returns:
        str: The card, as the README.md of the variant's branch, with its metadata header.
    """
    method = variant.quantization_method.upper()
    return f"""---
license: apache-2.0
base_model: {base_model.hf_id}
base_model_relation: quantized
library_name: transformers
pipeline_tag: image-text-to-text
datasets:
- {corpus_hf_id}
tags:
- compressed-tensors
- llm-compressor
- {variant.quantization_method}
---

# {variant.name}

[{base_model.hf_id}](https://huggingface.co/{base_model.hf_id}) at commit `{base_model.revision}`, quantized with {method} to {variant.bits}-bit weights in groups of {variant.group_size}. It was made for the study "Towards Local Coding Agents: How Much Precision Does a Small Code LLM Really Need?", with the code at [github.com/davide-dona/quantcoder](https://github.com/davide-dona/quantcoder).

## Changes from the base model

- The weights of the Linear layers inside the decoder blocks are rounded to {variant.bits}-bit integers. Each row is split into groups of {variant.group_size} values, and each group has its own scale.
- Activations stay 16-bit. lm_head, the embeddings and the vision tower stay BF16, and the multi-token prediction head is copied unchanged.
- {method} was calibrated on {num_samples} samples of up to {max_seq_length:,} tokens from [{corpus_hf_id}](https://huggingface.co/datasets/{corpus_hf_id}).
- The checkpoint was made with llm-compressor, which saved its exact recipe in `recipe.yaml`, and is stored in the compressed-tensors format, which vLLM loads directly.

## Usage

```bash
vllm serve {hub.VARIANTS_REPO} --revision {variant.name}
```

## License

Apache-2.0, the license of the base model. `LICENSE` is the license file of {base_model.hf_id} at the commit above.
"""
