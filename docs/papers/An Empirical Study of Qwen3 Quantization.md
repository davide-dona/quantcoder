---
status: read by Andrea
source: https://arxiv.org/abs/2505.02214
---

# An Empirical Study of Qwen3 Quantization

This study measures how well Qwen3 holds up under post-training quantization (PTQ), to find where compressing the model is safe and where it breaks.

The authors test five methods:
- **Round-to-Nearest (RTN):** rounds each weight to the closest value on the low-bit grid, with no data and no error correction. It is the simplest baseline the other methods are compared against.
- **[[GPTQ - Accurate Post-Training Quantization for Generative Pre-trained Transformers|GPTQ]]:** quantizes a layer one column at a time and adjusts the columns not yet quantized to cancel the error just made. A small calibration set tells it how much each error changes the layer's output.
- **[[AWQ - Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration|AWQ]]:** finds the few weights that matter most, judged by the size of the activations they multiply, and scales them up before rounding so they lose less precision. It uses calibration data only to measure those activations.
- **SmoothQuant:** quantizes the activations as well as the weights, so the matrix products can run in low-bit integers. It moves the activation outliers, which make activations hard to quantize, into the weights through a per-channel scale.
- **BiLLM:** binarizes the weights, keeping only a sign and a scale for most of them. It spends a few extra bits on the most important weights, so the average stays just above 1 bit.

They evaluate the quantized models on language tasks: perplexity on WikiText2 and C4, six zero-shot commonsense reasoning tasks, and 5-shot MMLU.

## Experimental Settings
They quantize the post-trained Qwen3 models (0.6B, 1.7B, 4B, 8B, 14B and 32B) and the pre-trained base models from 0.6B to 14B. Testing both shows whether post-training changes how well a model tolerates quantization, and the range of sizes shows how that tolerance grows with scale.

Each method runs from its authors' open-source code, so all methods work under the same conditions.

For a fair comparison, three things are the same for every method:
- **Calibration data:** every method sees the same 128 samples of 2048 tokens from C4, a generic web corpus, so all of them have the same information to estimate their quantization parameters.
- **Granularity:** weights that share a scale are rounded on the same grid, and one large weight makes the grid coarse for all of them. Per-channel runs share one scale across a whole row of the weight matrix. Per-group runs give every 128 weights their own scale, so a large weight only affects its own group.
- **Weight-only setting:** for RTN, GPTQ, AWQ and BiLLM, only the weights are quantized and the activations stay in 16 bits.

The bit widths actually run are:
- RTN: 8, 4 and 2 bits, per-channel only.
- GPTQ: 8, 4 and 2 bits, per-channel and per-group. It is not run at 3 bits.
- AWQ: 8, 4, 3 and 2 bits, per-channel and per-group.
- SmoothQuant: 8-bit weights with 8-bit activations, and 4-bit weights with 8-bit or 4-bit activations, per-channel only. Activations stay at 4 or 8 bits because lower widths usually degrade the model badly.
- BiLLM: about 1.05 bits on average (1.04 to 1.07 depending on the model), per-group only.

