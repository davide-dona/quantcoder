# Experiment design

The experiment is one sweep: every model is evaluated unquantized and quantized by every method at every bit width, on every benchmark, under one protocol. This document fixes each choice of that sweep. The values live in `configs/`, and `./scripts/precision_sweep.sh` runs the sweep.

## Grid

| Axis | Values |
|---|---|
| Model | Qwen2.5-Coder-7B-Instruct, Qwen2.5-Coder-1.5B-Instruct |
| Reference | the unquantized model in bf16 |
| Method | RTN, GPTQ, AWQ |
| Weight precision | 8 bits (RTN only), 4, 3, 2 bits |
| Benchmark | HumanEval+ (164 tasks), MBPP+ (378 tasks) |

Each model therefore has 11 variants: the reference and 10 quantized checkpoints. At 8 bits only RTN runs, because rounding to 256 levels is already close to lossless and leaves nothing for a calibrated method to recover.

Both models are loaded from pinned Hugging Face revisions. The instruct versions are used because coding agents talk to a model through chat turns.

## Quantization

Every method applies the same scheme, so that a difference between methods is a difference in how weights are rounded and nothing else:

- All linear layers are quantized except the output head, which stays in bf16. The token embedding is not a linear layer and also stays in bf16.
- Weights become integers of the configured bit width. Activations are not quantized.
- Each row of a weight matrix is cut into groups of 128 consecutive weights. Every group has its own scale and zero point, and the integer range is asymmetric around zero.

The three methods:

- **RTN** rounds each weight to the nearest integer level. It uses no data.
- **GPTQ** quantizes a layer one column at a time and adjusts the columns not yet quantized to cancel the error, using second-order statistics of the layer's inputs on calibration data.
- **AWQ** first rescales weight channels so that the channels the calibration activations make important lose less to rounding, then rounds as RTN does.

GPTQ and AWQ receive the same calibration set at every bit width: 512 rows of Magicoder-OSS-Instruct-75K, a corpus of coding problems with solutions, each rendered as a user turn and an assistant turn and cut at 2048 tokens. The rows are drawn with the run seed from the part of the corpus that the fidelity stage never reads.

Quantization uses llm-compressor. Checkpoints store packed integers, and the reported size of a variant is the size of its weight files on disk. That size includes the unquantized embedding and head and the per-group scales, so a nominal 4 bit checkpoint takes more than 4 bits per weight.

## Benchmarks

HumanEval+ and MBPP+ ask for one Python function per task and check it with unit tests. Both come from EvalPlus, which adds many tests to the original HumanEval and MBPP so that fewer wrong solutions pass.

Generation follows the EvalPlus protocol for chat models. The task is placed in a user turn, and the assistant turn is prefilled up to the opening of a Python code block, so the model continues with code. Decoding is greedy with at most 768 new tokens, and stops at the end of the code block. Each task gets exactly one solution.

EvalPlus then extracts the target function and runs the tests. A solution passes only if it passes both the original tests and the added ones. Every failed task is also assigned a failure type from the raw completion: empty, a syntax error, a timeout, or failed tests (a wrong result or an exception).

## Fidelity

The fidelity stage measures how far a quantized model's predictions move from the reference, without any benchmark. Both models read the same 256 held-out rows of the calibration corpus, cut at 1024 tokens. At every token position it records:

- the negative log-likelihood of the actual next token under each model, which gives perplexity,
- the KL divergence from the reference distribution over the next token to the quantized model's,
- whether both models rank the same token first.

The held-out rows are the last 2000 rows of a fixed shuffle of the corpus. Calibration draws only from the other rows, so no model is scored on text it was calibrated on.

## Statistics

Every stage saves one record per task or per sequence, and the reporting stage computes all aggregates from those records.

- pass@1 is the mean over tasks, with a 95% percentile bootstrap interval from 10,000 resamples of the tasks.
- Each quantized variant is compared with the reference of its model on the same tasks. The reported difference has a paired bootstrap interval, and an exact McNemar test gives the probability of a split this uneven among the tasks that only one of the two solves. Pairing matters: the unpaired interval on 164 tasks is about 6 points wide on each side, while the paired difference depends only on the tasks where the two models disagree.
- Fidelity metrics are means over token positions, with intervals from resampling whole sequences.

No setting is tuned on the benchmarks. Quantization hyperparameters are the llm-compressor defaults, written out in `configs/method/`, and are fixed before any evaluation.

## Limits

- The inference stage expands the packed integers back to bf16 before running, because no runtime used here executes 3 and 2 bit weights directly. The sweep therefore reports accuracy and size on disk, but not memory in use or tokens per second.
- HumanEval and MBPP are old enough to appear in training data. Absolute scores may be inflated. The comparison between a model and its own quantized variants is less affected, since every variant saw the same training data.
- Each calibrated variant uses one calibration seed, so the sweep does not show how much results vary with the choice of calibration rows. The seed is a configuration value, and repeating a variant over seeds needs no code change.
- The sweep runs 40 paired tests and reports their p-values uncorrected.
- Single-function Python tasks are a proxy for what an agent needs. They do not exercise long contexts, tool calls, or multi-turn work.
