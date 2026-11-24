# Future works

- Mixture-of-experts code models, such as the Qwen3-Coder MoE models. Their expert layers quantize differently from dense models.
- Other groupings: one scale per output channel, or groups of 64 or 32 values, at the same bit widths.
- SmoothQuant (weights and activations at 8 bits) and BiLLM (1 bit), the two other methods of the Qwen3 study.
