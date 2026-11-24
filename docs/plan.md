# Plan

Trying GPTQ and AWQ quantization on Qwen models to see how much of their coding and agentic ability survives at each bit width.

## Research questions

- RQ1: Are quantized coding models equivalent to their BF16 base on agentic and coding tasks, and at what bit width does that stop holding?
- RQ2: Under a fixed VRAM budget, does a larger quantized model beat a smaller model at higher precision?
- RQ3: Beyond accuracy, does quantization change the agentic workflow (steps, tokens generated, repeated actions, malformed tool calls, wall-clock time)?

## Configuration

- Every stage has its own Hydra config, so each run shows every parameter it used.
- Each concept is one config group, defined once: base model (Qwen id and pinned commit), method with its settings, bit width and group size, calibration corpus, and the Hugging Face repo. A stage composes the groups it needs.
- A variant's name is built from its parts (model, method, bit width, group size), as in `qwen3.5-9b-gptq-w4-g128`. The same name is its branch in the Hugging Face repo, so every stage rebuilds it the same way.

## Phase 1: Models

- Qwen3.5 at 4B, 9B and 27B.
- The BF16 baselines are the official Qwen checkpoints, pinned to one commit.
- Open: thinking on or off. It changes answer length and run time on both benchmarks, so it is decided after the plan review.

## Phase 2: Quantization

- Quantization runs on separate GPUs. The A100 64GB is kept for inference, so every evaluation runs on the same hardware.
- Library: llm-compressor, which supports Qwen3.5 for both methods since version 0.15.0. Its output, the compressed-tensors format, loads directly in vLLM.
- Bit widths: 8, 4 and 3, weight-only (W8A16, W4A16, W3A16).
- Rules shared by every variant:
  - Only the weights of the Linear layers inside the decoder blocks are quantized, including the linear-attention projections. Activations stay 16-bit.
  - Each row of a weight matrix is split into groups of 128 values, and each group has its own scale. This holds at every bit width, 8 bits included.
  - lm_head, the embeddings and the vision tower stay BF16. The multi-token prediction head is not loaded during calibration and is copied unchanged.
  - Every method uses the same calibration set: same samples, same order, same length.
- Method settings, each as the method is normally used:
  - GPTQ: symmetric scale with no zero point, columns processed in activation order (act-order), dampening 0.01.
  - AWQ: asymmetric scale with a zero point, scaling of the salient channels through llm-compressor's built-in mappings for Qwen3.5.
- Calibration data: 256 samples of 2,048 tokens of code instruction data (Magicoder OSS-Instruct).

## Phase 3: Model storage on Hugging Face

- One Hugging Face model repo holds every quantized variant, one branch per variant, for example `qwen3.5-9b-gptq-w4-g128`.
- The BF16 baselines are not uploaded. They load from the official Qwen repos.
- A variant's branch is its name, built as in Configuration.
- Uploads run from the machine that quantizes, never from a laptop.

## Phase 4: Serving

- vLLM starts one OpenAI-compatible server per variant on the A100 64GB. The benchmark runners only talk to that server, so serving and benchmarking stay separate.
- 27B in BF16 is about 54 GB of weights, which leaves too little room for long contexts on one GPU. It runs with tensor parallelism on 2 GPUs. Any other variant whose weights and context do not fit runs the same way.
- Fixed for every variant: the vLLM version, the maximum context length, the sampling settings Qwen recommends for the chosen thinking mode, the seed, and vLLM's tool-call parser for Qwen3.5.

## Phase 5: Benchmarks

### LiveCodeBench

- The official LiveCodeBench runner, code generation scenario, pointed at the vLLM server.
- Each problem is a single turn with no tools, so the runs give code and token counts but no tool calls.
- pass@k: 10 samples per problem, reporting pass@1 and pass@5 with the unbiased estimator.
- Problem: pretraining leak. The last release, release_v6, holds problems up to April 2025 and was last updated in June 2025. Qwen3.5 came out in February 2026.

### SWE-bench with SWE-agent

- SWE-agent is the agent harness: the full version with function calling, so malformed tool calls can be counted. The SWE-bench harness judges whether each patch resolves its issue.

## Phase 6: Logging

The benchmark tools already write everything we need. We only write the parsers that read their outputs into one table per benchmark:

- LiveCodeBench: the generations and their judgments.
- SWE-agent: the trajectory file of each task, with every step, tool call and observation.
- SWE-bench: the evaluation report of each task.
- vLLM: the token counts of each request.
- Hydra saves the resolved config of every run next to its outputs. Each run also records what the config does not hold: the branch commit, the vLLM version and the GPU.

## Phase 7: Metrics

- LiveCodeBench: pass@k is the main metric. Tokens generated, answer length and failure type (wrong answer, runtime error, time limit, syntax error) are secondary.
- SWE-bench: resolved rate, steps, input and output tokens, malformed tool calls, repeated actions, exit status and wall-clock time.
- Flips, on both benchmarks against the model's own BF16 version: the share of problems that change from correct to incorrect or from incorrect to correct. They come from one extra greedy run (temperature 0) per variant, separate from the sampled pass@k runs.
- KL divergence against the model's own BF16 version, on a fixed code text that is the same for every variant, computed exactly over the full vocabulary offline with HF transformers. Both models read the same text, as in the fixed-text setup of Dutta et al.
  - The text is a set of held-out Magicoder OSS-Instruct samples, the same dataset as the calibration set, with none of the calibration samples in it.
- Memory, for RQ2: the weight memory vLLM reports when it loads the variant, plus the KV cache needed at one fixed context length, computed from the model shape.

## Grid

3 models × (BF16 + 2 methods × 3 bit widths) = 21 variants. Approximate weight sizes in GB, before the group scales:

| Model | BF16 | GPTQ W8 | GPTQ W4 | GPTQ W3 | AWQ W8 | AWQ W4 | AWQ W3 |
|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | 8 | 4 | 2 | 1.5 | 4 | 2 | 1.5 |
| Qwen3.5-9B | 18 | 9 | 4.5 | 3.4 | 9 | 4.5 | 3.4 |
| Qwen3.5-27B | 54 | 27 | 13.5 | 10.1 | 27 | 13.5 | 10.1 |

Pairs for RQ2, close in size: 27B W4 (13.5) against 9B BF16 (18), 27B W3 (10.1) against 9B W8 (9), and 9B W4 (4.5) against 4B W8 (4).
