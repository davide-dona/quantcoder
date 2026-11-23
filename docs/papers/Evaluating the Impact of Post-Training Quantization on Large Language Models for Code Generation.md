---
status: unread
source: https://arxiv.org/abs/2503.07103
---

# Evaluating the Impact of Post-Training Quantization on Large Language Models for Code Generation

Large code LLMs need tens of gigabytes of GPU memory (about 64 GB for DeepSeek-Coder-33B at inference), far beyond a developer's machine.

Wei et al. showed that 8-bit quantization costs code models of up to 16B parameters little. Their study predates methods that reach 2 to 4 bits, stops at 16B, and never varies the calibration data.

Giagnorio et al. replicate and extend it. They quantize CodeLlama (7B, 13B, 34B) and DeepSeek-Coder (1B, 7B, 33B) to 8, 4, 3 and 2 bits, evaluate Python and Java, try three calibration sets, and add optional fine-tuning after quantization. It is the code study closest to this project: same bit widths, pass@1, and McNemar tests against the unquantized model. It uses a single method, AQLM, which encodes weights with learned codebooks instead of the integer grid of RTN, [[GPTQ - Accurate Post-Training Quantization for Generative Pre-trained Transformers|GPTQ]] and [[AWQ - Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration|AWQ]]. Its models are base models, not instruct ones, and it samples instead of decoding greedily.

At 4 bits memory falls by 70% with no significant loss in most cases. At 3 and 2 bits the loss is significant, and code in the calibration set limits it.

## Method
AQLM splits each weight row into groups of 8 weights and writes each group as a sum of M vectors, one taken from each of M learned codebooks of 2^B entries. The codes are chosen to minimize the error of the layer's output on calibration inputs. The bit width follows from M and B: M=4 and B=15 for 8 bits, M=2 and B=15 for 4, M=2 and B=12 for 3, M=1 and B=15 for 2.

Each calibration set has 1,024 samples of 4,096 tokens drawn from RedPajama. Random samples the whole corpus, which is mostly web text. Mixed takes half GitHub files in Python and Java and half Stack Overflow posts. Code takes only GitHub files. At 3 and 2 bits the authors also fine-tune each quantized model to match the outputs of its unquantized original for 5 epochs.

The benchmarks are HumanEval translated by MultiPL-E (161 Python and 158 Java tasks) and McEval (42 Python and 53 Java tasks). Each task gets 20 samples at temperature 0.2, and pass@1 is the mean fraction of correct samples. Each quantized model is compared with its original by McNemar's test with Benjamini-Hochberg correction.

## Results
Four findings bear on this project:

- **8 and 4 bits are almost free.** DeepSeek-Coder-7B scores 45.8 on MultiPL-E Python at fp16, 46.2 at 8 bits and 45.2 at 4 bits, while its size drops from 13.48 GB to 4.00 GB. The only significant 4-bit losses are on Java for CodeLlama-7B, such as 29.3 to 25.3 on McEval.
- **3 and 2 bits lose significantly.** DeepSeek-Coder-7B falls to 41.1 at 3 bits and 27.6 at 2 bits on MultiPL-E Python. The worst case is 2-bit DeepSeek-Coder-7B on McEval Python, from 41.8 to 13.7.
- **Code calibration helps only below 4 bits.** At 2 bits DeepSeek-Coder-7B scores 27.6 on MultiPL-E Python with Random calibration, 35.7 with Mixed and 34.8 with Code. At 8 and 4 bits the calibration set makes no significant difference, and neither Mixed nor Code wins consistently.
- **Larger models survive 2 bits better.** With Mixed calibration, 2-bit DeepSeek-Coder loses 51.1% of its Python score at 1B, 22.1% at 7B and 16.7% at 33B. CodeLlama-34B at 2 bits (9.54 GB) beats CodeLlama-7B at fp16 (13.48 GB), 37.1 against 29.8 on Python. The same table also shows the opposite for DeepSeek-Coder: the 7B at fp16 (45.8) beats the 33B at 2 bits (43.4).

Fine-tuning after quantization raises the 2-bit scores by 29% on average for CodeLlama and 24% for DeepSeek-Coder. It brings no significant gain at 3 bits and helps less as models grow.

## Limitations
- **One method.** The study says nothing about how RTN, GPTQ and AWQ compare, and codebook quantization may degrade differently from an integer grid.
- **Small and sampled benchmarks.** McEval has 42 and 53 tasks, HumanEval keeps its original weak tests, and the paper does not say how 20 samples per task become the single outcome that McNemar's test needs.
- **Calibration sets differ in several ways at once.** Mixed and Code change the content and its source together, and only three sets are tried.
