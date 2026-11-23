---
status: unread
source: https://arxiv.org/abs/2306.00978
---

# AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration

Running LLMs on-device needs low-bit weights. Training with quantization is too costly, RTN loses accuracy at low bits, and [[GPTQ - Accurate Post-Training Quantization for Generative Pre-trained Transformers|GPTQ]] fits each layer to its calibration data, which the authors argue can overfit that data and hurt other domains.

Lin et al. observe that a small fraction of weights matters most, and that these weights are found by the size of the activations they multiply, not by their own size. AWQ protects them by scaling instead of keeping them in high precision, so every weight stays on the same low-bit grid. It needs no backpropagation, only the mean activation size per channel from a small calibration set. AWQ is one of this project's three methods. The paper also introduces TinyChat, an inference engine, which is not relevant here.

Most results are WikiText2 perplexity on LLaMA and OPT; the only code result is one model at 4 bits.

## Method
The method follows from three observations:

1. Keeping 1% of the weight channels in FP16 recovers most of the 3-bit loss, but only when the channels are picked by activation size. On OPT-6.7B at 3 bits with groups of 128, perplexity goes from 23.54 with RTN to 11.39. Picking by weight size or at random does not help.
2. Mixed precision is slow on hardware. Multiplying a salient weight channel by $s > 1$ and dividing its input by $s$ gives the same output, while the rounding error of each weight stays about the same. The channel's relative error therefore falls by about $1/s$. On OPT-6.7B, $s = 2$ gives 11.92, and larger values hurt the other channels (12.36 at $s = 4$).
3. The scales come from a grid search, because gradient-based fitting was unstable for the authors: $s = s_X^{\alpha}$, where $s_X$ is the mean activation size of each input channel and $\alpha$ is one number per layer, chosen from 20 points in $[0, 1]$ to minimize $$ \| Q(W \, \mathrm{diag}(s)) \, (\mathrm{diag}(s)^{-1} X) - W X \| . $$ A second search clips the weight range to reduce rounding error. The factor $1/s$ is folded into the previous operation, so inference does no extra work.

Calibration is a small set from the Pile. Groups of 128 weights are used throughout.

## Results
Four findings bear on this project:

- **With groups of 128, RTN is already strong at 4 bits.** On Llama-2-7B, WikiText2 perplexity goes from 5.47 to 5.73 with RTN, 5.69 with GPTQ and 5.60 with AWQ. At 3 bits the gaps widen: 6.66, 6.43 and 6.24.
- **On code at 4 bits, AWQ keeps pass@1 and GPTQ loses it.** CodeLlama-7B-Instruct scores 38.53 on MBPP at FP16, 37.51 with RTN, 31.97 with GPTQ and 40.64 with AWQ, in a single run.
- **AWQ needs less calibration data and transfers better.** On OPT-6.7B at 3 bits, AWQ with 16 sequences beats GPTQ with 192. When calibration and evaluation texts come from different domains, AWQ's perplexity rises by 0.5 to 0.6 and GPTQ's by 2.3 to 4.9.
- **At 2 bits RTN fails.** On OPT with groups of 64, RTN perplexities run from 7,622 to 193,210, while GPTQ keeps 16.65 on the 6.7B and AWQ combined with GPTQ 15.71. AWQ alone is not reported at 2 bits.

Small models are the most fragile: at 3 bits OPT-1.3B reaches 119.47 with RTN and 16.32 with AWQ, against 14.62 at FP16.

## Limitations
- **Mostly perplexity.** Code is one model, one benchmark and one bit width, with no intervals.
- **Generic calibration.** The Pile is never compared with code calibration, although the paper's own results show that the calibration domain matters.
- **The authors compare against their own method.** GPTQ's calibration set and settings are not stated to match AWQ's.
