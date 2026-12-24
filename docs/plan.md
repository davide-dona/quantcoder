# Plan

Trying GPTQ and AWQ quantization on Qwen models to see how much of their coding and agentic ability survives at each bit width.

## Research questions

- RQ1: Are quantized coding models equivalent to their BF16 base on agentic and coding tasks, and at what bit width does that stop holding?
- RQ2: Under a fixed VRAM budget, does a larger quantized model beat a smaller model at higher precision?
- RQ3: Beyond accuracy, does quantization change the agentic workflow (why runs stop, loops, malformed tool calls, and the requests and tokens of submitted runs)?

## Configuration

- Every stage has its own Hydra config, so each run shows every parameter it used.
- Each concept is one config group, defined once: base model (Qwen id and pinned commit), method with its settings, bit width and group size, calibration corpus, and the Hugging Face repo. A stage composes the groups it needs.
- A variant's name is built from its parts (model, method, bit width, group size), as in `qwen3.5-9b-gptq-w4-g128`. The same name is its branch in the Hugging Face repo, so every stage rebuilds it the same way.

## Phase 1: Models

- Qwen3.5 at 4B, 9B and 27B.
- The BF16 baselines are the official Qwen checkpoints, pinned to one commit.
- Thinking is off on both benchmarks. vLLM applies it to every request as a default of the chat template.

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

- One Hugging Face model repo, `446f6e6e79/quantcoder`, holds every quantized variant, one branch per variant, for example `qwen3.5-9b-gptq-w4-g128`.
- The BF16 baselines are not uploaded. They load from the official Qwen repos.
- A variant's branch is its name, built as in Configuration.
- Uploads run from the machine that quantizes, never from a laptop.
- Each branch also holds a model card, which names the base model and says what was changed, and the base model's LICENSE, as Apache-2.0 asks of a modified model. The upload stage writes both with the weights. The 18 branches uploaded before that got these two files once from a laptop.

## Phase 4: Serving

- vLLM starts one OpenAI-compatible server per variant on the A100 64GB. The benchmark runners only talk to that server, so serving and benchmarking stay separate.
- 27B in BF16 is about 54 GB of weights, which leaves too little room for long contexts on one GPU. It runs with tensor parallelism on 2 GPUs. Any other variant whose weights and context do not fit runs the same way.
- Fixed for every variant: the vLLM version, a maximum context length of 131,072 tokens, the seed, and vLLM's tool-call parser for Qwen3.5 (`qwen3_coder`).
- Sampling is set by each client per request. The sampled LiveCodeBench runs use Qwen's non-thinking settings (temperature 0.7, top_p 0.8, top_k 20, presence penalty 1.5). The greedy runs use temperature 0.

## Phase 5: Benchmarks

### LiveCodeBench

- LiveCodeBench's own prompt, code extraction and tests, code generation scenario, on `release_v6`. The requests go through our own client, one request per response, so that each request carries the full sampling settings and returns its token count.
- Each problem is a single turn with no tools, so the runs give code and token counts but no tool calls.
- pass@k: 10 responses per problem, reporting pass@1 and pass@5 with the unbiased estimator.
- Limitation: pretraining leak. The last release, release_v6, holds problems up to April 2025 and was last updated in June 2025, while Qwen3.5 came out in February 2026. Every variant is compared with its own BF16 version, so the leak affects all variants of a model alike; the paper states it as a limitation.

### SWE-bench with mini-swe-agent

- mini-swe-agent v2 is the agent harness, set up as on the SWE-bench Bash Only leaderboard: its shipped `swebench.yaml`, one `bash` tool called through function calling, and greedy decoding. Malformed tool calls can then be counted. The SWE-bench harness judges whether each patch resolves its issue, as it does for the leaderboard.
- SWE-bench Verified Mini, the 50-task subset of SWE-bench Verified (Django and Sphinx), one greedy run per variant. That run gives both the resolved rate and the flips.
- As on the leaderboard, each task gets at most 250 model calls and each command at most 60 seconds. No call has an output cap, so a response may fill what is left of the context. LiteLLM cannot price a local model, so the cost limit never triggers.
- A task that ends on a limit or an error submits no patch, and the harness counts it as unresolved.
- mini-swe-agent and the harness need Docker but no GPU. They run on a separate machine that reaches the vLLM server through an SSH tunnel; which machine is still open.

## Phase 6: Logging

The benchmark tools already write everything we need. We only write the parsers that read their outputs into one table per benchmark:

- LiveCodeBench: the responses and their grades.
- mini-swe-agent: the trajectory file of each task, with every model response, tool call and observation.
- SWE-bench: the harness's report, which grades the patch of each task.
- vLLM: the token counts and latency of each request, which a small middleware loaded into the server appends to a file.
- Hydra saves the resolved config of every run next to its outputs. Each run also records what the config does not hold: the branch commit, the vLLM version and the GPU.

## Phase 7: Metrics

- LiveCodeBench: pass@k is the main metric. Tokens generated, response length and outcome (wrong answer, runtime error, time limit, syntax error) are secondary.
- SWE-bench: resolved rate, actions, prompt and completion tokens, malformed tool calls, repeated actions, exit reason and wall-clock time.
  - RQ3 counts the tasks where a failure happens, as a mean over tasks that end in different ways mostly reflects the mix of endings: the exit reasons, the tasks with a loop, the tasks with a malformed tool call, and the resolved tasks. The table gives each as a number of tasks out of the 50, never as a percentage. The RQ3 table shows only the 27B model, as the smaller ones already leave more than half of the tasks unsubmitted in BF16, and the appendix has the same table for all three sizes.
  - A run has a loop when at least 10 of its actions are repeated, in total over the run.
  - Model requests and output tokens are compared with BF16 only over the tasks that both submitted.
  - An action is one executed bash command. A repeated action is a command identical to the one just before it.
  - A malformed tool call is a model response mini-swe-agent cannot parse into at least one valid `bash` tool call.
  - Wall-clock time runs from the start of the task's first model request to the end of its last, as the server logs them. Model time is the sum of the request latencies, and environment time, spent running commands in the task's container, is the rest. Load on the Docker machine then does not count against the model.
- Flips, on both benchmarks against the model's own BF16 version: the share of problems that change from correct to incorrect or from incorrect to correct. They come from one extra greedy run (temperature 0) per variant, separate from the sampled pass@k runs.
- KL divergence against the model's own BF16 version, on a fixed code text that is the same for every variant, computed exactly over the full vocabulary offline with HF transformers. Both models read the same text, as in the fixed-text setup of Dutta et al.
  - The text is a set of held-out Magicoder OSS-Instruct samples, the same dataset as the calibration set, with none of the calibration samples in it.
  - The KL is averaged over all token positions of the text, every token weighed alike, as perplexity is. Dutta et al. average per answer option in their multiple-choice formula (Eq. 1) and do not state the averaging of their fixed-text KL.
- Memory, for RQ2: the weight memory vLLM reports when it loads the variant, plus the cache of one sequence at 131,072 tokens, computed from the model shape. Only the full-attention layers keep keys and values per token; the linear-attention layers keep a fixed-size state.

- Differences to BF16 are reported with a 95% paired bootstrap interval over problems or tasks, and flips with the exact McNemar test.

## Grid

3 models × (BF16 + 2 methods × 3 bit widths) = 21 variants. Approximate weight sizes in GB, before the group scales:

| Model | BF16 | GPTQ W8 | GPTQ W4 | GPTQ W3 | AWQ W8 | AWQ W4 | AWQ W3 |
|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | 8 | 4 | 2 | 1.5 | 4 | 2 | 1.5 |
| Qwen3.5-9B | 18 | 9 | 4.5 | 3.4 | 9 | 4.5 | 3.4 |
| Qwen3.5-27B | 54 | 27 | 13.5 | 10.1 | 27 | 13.5 | 10.1 |

Pairs for RQ2, close in size: 27B W4 (13.5) against 9B BF16 (18), 27B W3 (10.1) against 9B W8 (9), and 9B W4 (4.5) against 4B W8 (4).

If the pinned vLLM cannot serve W3A16 with groups of 128, W3 is dropped from the grid.
