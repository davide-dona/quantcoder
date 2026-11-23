---
status: unread
source: https://arxiv.org/abs/2611.02368
---

# Beyond Accuracy: How Quantization Affects Coding Agents

Coding agents run their programs, read the output and revise. Quantization studies on code score a single generated answer, so they cannot say whether the execution loop absorbs quantization error or exposes it.

Mehboob et al. compare BF16 with 4-bit AWQ and GPTQ, made with llm-compressor, for Qwen2.5-Coder-Instruct at 7B, 14B and 32B and for Devstral-Small-2507 (24B). Each model runs as an agent with a code executor on OJBench competitive programming problems. It shares this project's models, quantization tool and paired McNemar test, and it is the closest evidence for the agentic use that motivates the project. It tests only 4 bits, and accuracy is so low (5% to 14%) that its tests can detect only large losses.

No agent loses significant accuracy, but quantization changes how the agents reach their answers.

## Method
The agents attempt the 115 easy and medium problems of OJBench in Python; the hard ones are dropped because every configuration solves none. Three seeds give 345 paired observations per configuration. The agent has one tool that runs Python code with given input, up to 5 calls per problem, a 30-second timeout and a 32K-token context. Decoding samples at temperature 0.6 with top-p 0.9. The calibration set has 256 samples of 1,024 tokens, from a dataset the paper does not name.

Besides accuracy, each failure gets a category (runtime error, wrong answer, timeout, compile error, memory limit), and each solve is labeled one-shot (no tool call) or loop (at least one execution round). Accuracy is compared with an exact McNemar test with Holm correction over 8 comparisons, and checked at the problem level with a bootstrap over problems.

## Results
Three findings bear on this project:

- **No significant loss, at low power.** Qwen-32B goes from 13.91% to 10.72% with AWQ and 11.01% with GPTQ, and Qwen-7B from 7.83% to 7.25% and 6.67%. The largest drop, Qwen-32B with AWQ, has p = 0.027 before correction and 0.21 after.
- **The path to a solution changes.** Over the 345 attempts, Qwen-7B has 17 one-shot solves at BF16, 0 with AWQ and 3 with GPTQ, while its loop solves rise from 10 to 25 and 20. The quantized model needs execution feedback to reach answers the original wrote directly.
- **Failure types shift by model.** Devstral's runtime errors fall from 53.3 to about 38 per seed, replaced by wrong answers and timeouts, the only significant shift. Qwen-32B's compile errors rise from 13.3 to 17.7 (AWQ) and 20.7 (GPTQ), not significantly.

Quantization makes the checkpoints about 3.4 times smaller.

## Limitations
- **4 bits only.** There is no RTN, no 8, 3 or 2 bits, and no distance to the original model such as KL.
- **Low power.** With few solves, a non-significant result does not show that nothing was lost.
- **One benchmark, one scaffold.** Devstral's tool calls are malformed 77% of the time even at BF16, which mixes tool-format failures with quantization effects.
