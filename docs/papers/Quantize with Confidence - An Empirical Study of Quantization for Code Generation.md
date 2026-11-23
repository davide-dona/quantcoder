---
status: unread
source: https://arxiv.org/abs/2607.14181
---

# Quantize with Confidence? An Empirical Study of Quantization for Code Generation

Developers run code models locally through tools such as Ollama, usually quantized to 4 bits. Prior code studies each test one or two quantization methods and score only whether the code passes its tests.

Afrin et al. compare six 4-bit methods (GPTQ, AWQ, QuIP#, AQLM, BitsAndBytes NF4 and GGUF Q4_K_M) on Qwen2.5-Coder-7B-Instruct and CodeLlama-7B-Instruct, using McEval, CoderEval and BigCodeBench in Python and Java. Besides pass@1 they score code quality with static analysis and test whether complex prompts suffer more. It shares this project's 7B model, greedy decoding and McNemar test. It covers only 4 bits, and four of the six methods come as ready-made Hugging Face checkpoints with unknown calibration, so each method is confounded with whoever built its checkpoint.

At 4 bits correctness is largely preserved. AQLM matches or beats FP16 and QuIP# degrades most.

## Method
Generation is greedy, with prompts cut at 1,024 tokens. GPTQ uses group size 128, AWQ its default setting, AQLM two codebooks and BitsAndBytes NF4 with double quantization; GGUF runs through llama.cpp. The AWQ, GPTQ, GGUF and BitsAndBytes models are downloaded pre-quantized; AQLM and QuIP# are quantized by the authors with WikiText-2 calibration.

Correctness is pass@1, compared with FP16 by McNemar's test with Holm correction. Quality comes from SonarCloud (security, reliability, maintainability, lines of code, cyclomatic and cognitive complexity), compared by Wilcoxon tests with Cliff's delta. Prompt complexity is the word-level Shannon entropy and the length of the prompt, correlated with the tasks that FP16 solves and the quantized model fails.

## Results
Four findings bear on this project:

- **Few changes are significant.** For Qwen only QuIP# loses significantly, on BigCodeBench Python (odds ratio 2.71). There FP16 scores 0.41, AWQ, GPTQ and AQLM 0.41, GGUF 0.40, BitsAndBytes 0.39 and QuIP# 0.32. On the small McEval sets (42 and 53 tasks) scores swing by up to 15 points in both directions, mostly without significance.
- **The same method can help one model and hurt another.** GPTQ on McEval Java moves CodeLlama from 0.25 to 0.34 and Qwen from 0.45 to 0.32.
- **Complex prompts hurt CodeLlama, not Qwen.** For CodeLlama five of six methods degrade more on high-entropy prompts (QuIP# r = 0.325); for Qwen almost no correlation is significant.
- **Code quality barely moves.** No configuration produces security issues, but on CoderEval Python every quantized Qwen writes more code than FP16 (1,367 to 1,618 lines against 988).

Memory falls by 63% to 66%.

## Limitations
- **4 bits and one size.** Nothing is said about 8, 3 or 2 bits, about RTN, or about models below 7B.
- **Unknown calibration.** Four methods come from third-party checkpoints, so differences between methods may come from how each checkpoint was made.
- **Weak baselines and small sets.** FP16 pass@1 is 0.20 to 0.45, and the McEval sets are too small to resolve differences of a few tasks.
