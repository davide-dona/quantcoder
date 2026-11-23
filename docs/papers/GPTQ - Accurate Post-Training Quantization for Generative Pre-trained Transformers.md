---
status: unread
source: https://arxiv.org/abs/2210.17323
---

# GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers

Before GPTQ, the accurate post-training quantizers (AdaRound, BRECQ, OBQ) needed hours for a model of 100M parameters, so only round-to-nearest (RTN) had been applied to models of 100B and more. RTN works at 8 bits but loses accuracy at 4 and fails at 3.

Frantar et al. make second-order quantization fast enough for the largest models: OPT-175B and BLOOM-176B are quantized to 3 or 4 bits in about 4 hours on one A100, with a small loss in perplexity. GPTQ is one of this project's three methods.

The evaluation covers base OPT and BLOOM models with perplexity and zero-shot tasks only, with no code, instruction-tuned models or free generation.

## Method
GPTQ quantizes one linear layer at a time. Given the layer's weights $W$ and its inputs $X$ on calibration data, it looks for quantized weights $\hat W$ that keep the layer's output, $$ \hat W = \arg\min_{\hat W} \| W X - \hat W X \|_2^2 . $$ After a weight is rounded, the weights not yet quantized are shifted to cancel its error. The shift uses the inverse of $H = 2 X X^\top$, the second derivative of this error, following the earlier OBQ method. Three changes make this scale to billions of weights:

1. Every row quantizes its columns in the same fixed order, so all rows share one $H^{-1}$ and its update cost is divided by the number of rows.
2. Columns are processed in blocks of 128, and the rest of the matrix is updated once per block instead of once per column, which removes a memory-bandwidth bottleneck.
3. The needed rows of $H^{-1}$ are precomputed with a Cholesky decomposition, and 1% of the mean diagonal of $H$ is added to its diagonal. This prevents the numerical failures that repeated updates cause on large models.

Calibration uses 128 random segments of 2048 tokens from C4. Weights go on an asymmetric min-max grid, per row or per group (a group of 128 costs about 0.15 extra bits per weight). The model is quantized one transformer block at a time, and each block receives inputs from the blocks already quantized. RTN on the same grid is the baseline.

## Results
Four findings bear on this project:

- **4 bits is close to lossless, and RTN is erratic.** OPT-175B goes from 8.34 to 8.37 WikiText2 perplexity with GPTQ and to 10.54 with RTN. OPT-1.3B goes from 14.63 to 15.47 with GPTQ and to 48.17 with RTN.
- **At 3 bits RTN collapses and GPTQ holds on large models.** RTN perplexities run into the thousands. GPTQ reaches 20.97 on OPT-1.3B, 14.86 on OPT-6.7B and 8.68 on OPT-175B. On LAMBADA OPT-1.3B falls from 58.80 to 37.26 with GPTQ and to 0.00 with RTN.
- **Small models are harder to quantize.** The gap to full precision shrinks with size, with OPT-66B as the exception.
- **Groups help at low bits.** With groups of 128, 3-bit BLOOM-176B reaches 8.26 against 8.11 at full precision. At 2 bits with groups of 128 (about 2.2 bits per weight), OPT-175B reaches 9.58 against 8.34, a test the paper runs only on the two largest models.

## Limitations
- **Base models and likelihood tasks.** There is no code, no instruction tuning and no generated text, and C4 is used both for calibration and as an evaluation set.
- **No variance.** Each result is one run on one random calibration draw.
- **Speed comes from memory only.** The speedups (3-bit OPT-175B runs 3.24 times faster per token on one A100 than FP16 on five) come from custom kernels that move fewer bytes, not from faster arithmetic.
