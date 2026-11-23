# Papers

The papers this project builds on, grouped by the role they play. A paper with a summary note in this folder links to it in the Note column. Papers marked "none" are listed for reference only and have no note.

## Quantization of general LLMs

The closest generic counterparts of this project's sweep, without code tasks.

| Paper | What it shows | Relation to this project | Note |
|---|---|---|---|
| Zheng et al., [An Empirical Study of Qwen3 Quantization](https://arxiv.org/abs/2505.02214), 2025 | Qwen3 from 0.6B to 32B under RTN, GPTQ, AWQ and two other methods, from 8 bits to 1. Lossless at 8 bits, a measurable loss at 4 bits that is largest on small models, collapse at 3 bits and below. | The same grid on a generic Qwen family, scored by perplexity and multiple-choice accuracy. The study to replicate on code. | [note](An%20Empirical%20Study%20of%20Qwen3%20Quantization.md) |
| Dutta et al., [Accuracy is Not All You Need](https://arxiv.org/abs/2407.09141), 2024 | Compressed models keep their accuracy while many answers flip between correct and wrong. KL divergence to the original model tracks the share of flips closely. | The basis of RQ4 and of comparing each variant with its own bf16 model. | [note](Accuracy%20is%20Not%20All%20You%20Need.md) |
| Kurtic et al., ["Give Me BF16 or Give Me Death"? Accuracy-Performance Trade-Offs in LLM Quantization](https://arxiv.org/abs/2411.02355), 2025 | Over 500,000 evaluations of the Llama-3.1 family: FP8 is lossless, INT8 loses 1 to 3%, and 4-bit weight-only rivals 8 bits. | A generic reference for 8 and 4 bits, on larger models than ours. | none |
| Lee et al., [Exploring the Trade-Offs: Quantization Methods, Task Difficulty, and Model Size in Large Language Models From Edge to Giant](https://arxiv.org/abs/2409.11055), 2024 | Instruction-tuned models from 1B to 405B with four methods on 13 datasets. Small models can drop sharply at 4 bits, and AWQ tends to beat GPTQ. | Prior evidence that small instruct models are the fragile case. | none |
| Dettmers and Zettlemoyer, [The case for 4-bit precision: k-bit Inference Scaling Laws](https://arxiv.org/abs/2212.09720), 2022 | Over 35,000 experiments from 19M to 176B parameters: at a fixed number of total model bits, 4-bit precision almost always maximizes zero-shot accuracy. | Generic prior for RQ3. | none |
| Qamar et al., [Accuracy is Not Enough: A Divergence-Based Approach to Evaluate Fidelity Loss in Quantized LLMs](https://arxiv.org/abs/2609.07664), 2026 | Jensen-Shannon divergence and total variation distance to the BF16 model grow under stronger llama.cpp quantization, while accuracy can move non-monotonically. | Another distance-based fidelity measure next to the KL divergence of RQ4. | none |

## Quantization of code LLMs

These are the closest prior studies. Together they already establish that 4 bits is close to lossless for code generation and that 2 bits is not.

| Paper | What it shows | Relation to this project | Note |
|---|---|---|---|
| Wei et al., [Greener yet Powerful: Taming Large Code Generation Models with Quantization](https://arxiv.org/abs/2303.05378), 2023 | Code models of up to 16B parameters lose little when quantized to 8 bit integers. | The starting point of the line of work. | none |
| Giagnorio et al., [Evaluating the Impact of Post-Training Quantization on Large Language Models for Code Generation](https://arxiv.org/abs/2503.07103), 2025 | A replication of Wei et al. with models up to 34B, down to 2 bits. 4 bits shows no significant loss, and at 3 and 2 bits a code-specific calibration set limits the loss. | Already answers the calibration question in [future works](../future_works.md) for larger models. We study models of 1.5B, 3B, and 7B and compare methods under one scheme. | [note](Evaluating%20the%20Impact%20of%20Post-Training%20Quantization%20on%20Large%20Language%20Models%20for%20Code%20Generation.md) |
| Mehboob et al., [Beyond Accuracy: How Quantization Affects Coding Agents](https://arxiv.org/abs/2611.02368), 2026 | Qwen2.5-Coder-Instruct 7B to 32B at 4-bit AWQ and GPTQ, run as coding agents, show no significant accuracy loss, but how they reach solutions changes. | Same models and tool at 4 bits, in the agentic setting that motivates the project. | [note](Beyond%20Accuracy%20-%20How%20Quantization%20Affects%20Coding%20Agents.md) |
| Afrin et al., [Quantize with Confidence? An Empirical Study of Quantization for Code Generation](https://arxiv.org/abs/2607.14181), 2026 | Six 4-bit methods on Qwen2.5-Coder-7B-Instruct and CodeLlama-7B-Instruct largely preserve pass@1 and code quality. AQLM matches FP16 and QuIP# degrades most. | Our 7B model at 4 bits, with GPTQ and AWQ among the methods. | [note](Quantize%20with%20Confidence%20-%20An%20Empirical%20Study%20of%20Quantization%20for%20Code%20Generation.md) |
| Nyamsuren, [Evaluating Quantized Large Language Models for Code Generation on Low-Resource Language Benchmarks](https://arxiv.org/abs/2410.14766), 2024 | On Lua tasks, 7B models at 4 bits give the best trade-off, beat unquantized models of 1.3B to 3B of similar size, and drop sharply at 2 bits. | Prior evidence for RQ3 on another language and other models. | none |
| Melin et al., [Precision or Peril: A PoC of Python Code Quality from Quantized Large Language Models](https://arxiv.org/abs/2411.10656), 2024 | Four small models at 8 and 4 bits, scored by code similarity and static quality checks. The effect of quantization varies by model. | Motivates measuring functional correctness with tests instead of similarity. | none |
| Patodiya, [Broken on Arrival: Non-Functional Quantized LLM Artifacts in Public Model Registries and How to Catch Them](https://arxiv.org/abs/2609.05881), 2026 | Seven official low-bit Ollama tags of models up to 4B solve at most 6 of 164 HumanEval+ tasks. Adding calibration raises Qwen2.5-Coder-3B from 0 to between 76 and 113 tasks at three quantization levels. | Uncalibrated low-bit quantization can break a small code model completely, which bears on RTN at 3 and 2 bits. | none |

## Quantization on long contexts

| Paper | What it shows | Relation to this project | Note |
|---|---|---|---|
| Mekala et al., [Does quantization affect models' performance on long-context tasks?](https://arxiv.org/abs/2505.20276), 2025 | On inputs over 64K tokens and long outputs, 8 bit quantization costs about 0.8% accuracy on average, while 4 bit methods lose up to 59%. The effect depends heavily on the method, model, and task. | Motivates the project: agents rely on long contexts, which single-function benchmarks do not test. | none |

## Quantization methods

| Paper | Role | Note |
|---|---|---|
| Frantar et al., [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323), 2022 | Defines GPTQ, one of the three methods. | [note](GPTQ%20-%20Accurate%20Post-Training%20Quantization%20for%20Generative%20Pre-trained%20Transformers.md) |
| Lin et al., [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978), 2023 | Defines AWQ, one of the three methods. | [note](AWQ%20-%20Activation-aware%20Weight%20Quantization%20for%20On-Device%20LLM%20Compression%20and%20Acceleration.md) |
| Williams and Aletras, [On the Impact of Calibration Data in Post-training Quantization and Pruning](https://arxiv.org/abs/2311.09755), 2023 | Shows that downstream performance varies substantially with the calibration data. Background for the calibration question in [future works](../future_works.md) and for the single calibration seed listed under limits. | none |

## Models, benchmarks, and data

| Paper | Role | Note |
|---|---|---|
| Hui et al., [Qwen2.5-Coder Technical Report](https://arxiv.org/abs/2409.12186), 2024 | The models under study. | none |
| Liu et al., [Is Your Code Generated by ChatGPT Really Correct?](https://arxiv.org/abs/2305.01210), 2023 | EvalPlus, the source of HumanEval+ and MBPP+ and of the generation protocol. | none |
| Chen et al., [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374), 2021 | HumanEval and the pass@k metric. | none |
| Austin et al., [Program Synthesis with Large Language Models](https://arxiv.org/abs/2108.07732), 2021 | MBPP. | none |
| Wei et al., [Magicoder: Empowering Code Generation with OSS-Instruct](https://arxiv.org/abs/2312.02120), 2023 | The corpus used for calibration and for fidelity. | none |
