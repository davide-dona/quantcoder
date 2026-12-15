from quantcoder import config_schemas, model_variants


def variant_card(
    *,
    model: config_schemas.ModelConfig,
    quantization: config_schemas.QuantizationConfig,
    corpus: config_schemas.CorpusConfig,
    num_samples: int,
    max_seq_length: int,
    base_commit: str,
    repo_id: str,
) -> str:
    """Write the Hugging Face model card of a quantized variant, which says what was changed from the base model.

    Args:
        model: The base model the variant was quantized from.
        quantization: The method and precision the variant was quantized with.
        corpus: The dataset the calibration samples were drawn from.
        num_samples: How many calibration samples were used.
        max_seq_length: The length in tokens of each calibration sample.
        base_commit: The commit of the base model's repo that was quantized.
        repo_id: The repo that holds the variant on its own branch.

    Returns:
        str: The card, as the README.md of the variant's branch, with its metadata header.
    """
    variant = model_variants.ModelVariant.from_config(
        model=model, quantization=quantization
    )
    if variant.is_baseline:
        raise ValueError(f"{variant.name} is not quantized and has no card")
    method = quantization.method.name.upper()
    scale = (
        "a symmetric scale and no zero point"
        if quantization.method.symmetric
        else "an asymmetric scale and a zero point"
    )
    return f"""---
license: apache-2.0
base_model: {model.hf_id}
base_model_relation: quantized
library_name: transformers
pipeline_tag: image-text-to-text
datasets:
- {corpus.hf_id}
tags:
- compressed-tensors
- llm-compressor
- {quantization.method.name}
---

# {variant.name}

[{model.hf_id}](https://huggingface.co/{model.hf_id}) at commit `{base_commit}`, quantized with {method} to {variant.bits}-bit weights in groups of {variant.group_size}. It was made for the study "Towards Local Coding Agents: How Much Precision Does a Small Code LLM Really Need?", with the code at [github.com/davide-dona/quantcoder](https://github.com/davide-dona/quantcoder).

## Changes from the base model

- The weights of the Linear layers inside the decoder blocks are rounded to {variant.bits}-bit integers. Each row is split into groups of {variant.group_size} values, and each group has {scale}.
- Activations stay 16-bit. lm_head, the embeddings and the vision tower stay BF16, and the multi-token prediction head is copied unchanged.
- {method} was calibrated on {num_samples} samples of {max_seq_length:,} tokens from [{corpus.hf_id}](https://huggingface.co/datasets/{corpus.hf_id}).
- The checkpoint was made with llm-compressor, which saved its exact recipe in `recipe.yaml`, and is stored in the compressed-tensors format, which vLLM loads directly.

## Usage

```bash
vllm serve {repo_id} --revision {variant.name}
```

## License

Apache-2.0, the license of the base model. `LICENSE` is the license file of {model.hf_id} at the commit above.
"""
