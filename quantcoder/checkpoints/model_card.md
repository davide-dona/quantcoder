---
license: apache-2.0
base_model: {variant.base_model.hf_id}
base_model_relation: quantized
library_name: transformers
pipeline_tag: image-text-to-text
datasets:
- {corpus_hf_id}
tags:
- compressed-tensors
- llm-compressor
- {variant.quantization.method}
---

# {variant.name}

[{variant.base_model.hf_id}](https://huggingface.co/{variant.base_model.hf_id}) at commit `{variant.base_model.revision}`, quantized with {method} to {variant.quantization.bits}-bit weights in groups of {variant.quantization.group_size}. It was made for the study "Towards Local Coding Agents: How Much Precision Does a Small Code LLM Really Need?", with the code at [github.com/davide-dona/quantcoder](https://github.com/davide-dona/quantcoder).

## Changes from the base model

- The weights of the Linear layers inside the decoder blocks are rounded to {variant.quantization.bits}-bit integers. Each row is split into groups of {variant.quantization.group_size} values, and each group has its own scale.
- Activations stay 16-bit. lm_head, the embeddings and the vision tower stay BF16, and the multi-token prediction head is copied unchanged.
- {method} was calibrated on {num_samples} samples of up to {max_seq_length:,} tokens from [{corpus_hf_id}](https://huggingface.co/datasets/{corpus_hf_id}).
- The checkpoint was made with llm-compressor, which saved its exact recipe in `recipe.yaml`, and is stored in the compressed-tensors format, which vLLM loads directly.

## Usage

```bash
vllm serve {quantized_models_repo} --revision {variant.name}
```

## License

Apache-2.0, the license of the base model. `LICENSE` is the license file of {variant.base_model.hf_id} at the commit above.
