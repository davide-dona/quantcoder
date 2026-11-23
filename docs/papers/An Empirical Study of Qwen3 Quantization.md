---
status: unread
source: https://arxiv.org/abs/2505.02214
---

# An Empirical Study of Qwen3 Quantization

Low-bit quantization is the usual way to run an open model on limited hardware, and its effect on Qwen3 had not been measured when the family was released.

Zheng et al. quantize the Qwen3 models from 0.6B to 32B with five classic post-training methods, from 8 bits down to 1, under one shared protocol. This is the closest generic counterpart of this project's sweep: one Qwen family at several sizes, the same three weight-only methods (RTN, [[GPTQ - Accurate Post-Training Quantization for Generative Pre-trained Transformers|GPTQ]], [[AWQ - Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration|AWQ]]), the same bit widths and the same group size of 128. It has no code benchmark, no distance to the unquantized model, and no statistics, since every cell is a single run.

Qwen3 is lossless at 8 bits, loses measurably at 4 bits, and collapses at 3 bits and below, more steeply than LLaMA3 under the same setting.

## Method
The study covers the post-trained Qwen3 models (0.6B, 1.7B, 4B, 8B, 14B, 32B) and the base models up to 14B. The weight-only methods are RTN, GPTQ and AWQ, from 8 down to 2 bits. SmoothQuant quantizes weights and activations, and BiLLM binarizes the weights to about 1 bit. Each method runs from its original codebase. All methods share the same calibration data: 128 samples of 2048 tokens from C4, a generic web corpus. One set of tables quantizes per channel, the other per group of 128 weights. RTN appears only in the per-channel tables, and GPTQ is not run at 3 bits.

Each model is scored by perplexity on WikiText2 and C4, by the mean accuracy of six zero-shot commonsense tasks, and by 5-shot MMLU. All of these score likelihoods of given text; none asks the model to generate.

## Results
Four findings bear on this project, all from the per-group tables of the post-trained models:

- **8 bits is free.** Qwen3-8B keeps MMLU at 74.7 with GPTQ and 74.5 with AWQ, and WikiText2 perplexity moves from 9.71 to 9.70 and 9.72.
- **At 4 bits the small models pay most, and GPTQ beats AWQ.** MMLU drops from 60.0 to 55.7 (GPTQ) and 52.5 (AWQ) on the 1.7B model, from 74.7 to 73.4 and 69.3 on the 8B, and from 78.5 to 77.4 and 75.9 on the 14B. GPTQ is ahead of AWQ at every size.
- **3 bits is close to collapse.** With AWQ, the only method run there, the 8B falls to 33.2 on MMLU and the 0.6B to 25.0, which is chance on four options.
- **At 2 bits perplexity separates methods that accuracy cannot.** AWQ reaches perplexities around 10^7, while GPTQ keeps 52.1 on the 8B. Both sit at chance on MMLU.

Qwen3 also degrades faster than LLaMA3: AWQ at 3 bits moves C4 perplexity from 9.2 to 11.6 on LLaMA3-8B but from 10.4 to 23.8 on Qwen3-8B-Base. The authors suggest that more thorough pre-training leaves less redundancy in the weights, which they do not test.

## Limitations
- **Single runs.** There are no seeds, intervals or tests, and a few cells look copied or swapped (the 4B GPTQ 8-bit per-channel row repeats the 1.7B row), so numbers should be checked before quoting.
- **No generation.** Likelihood-scored tasks say nothing direct about writing correct code.
- **Incomplete grid.** RTN is missing from the group-128 tables and GPTQ from 3 bits, so the method comparison at low bits is partial. Calibration uses generic text only.
