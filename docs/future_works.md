# Future works

The following research questions are not required to answer the main questions, but they may be interesting to explore once those are answered. An initial set of them should be handled concurrently with the main questions.

## Calibration data

Does calibrating GPTQ and AWQ on code beat calibrating on generic text, or on a mix of both, with the same number of samples? Giagnorio et al. report that code calibration helps at 3 and 2 bits (see [papers](papers/README.md)), so this would replicate their result on smaller and newer models.

## Recovery fine-tuning

Does fine-tuning a quantized model with QLoRA close the gap to bf16? A control fine-tunes the bf16 model with the same data budget, which separates recovery from what the fine-tuning data would teach any model.

## Low-resource languages

Are languages with little training data, such as Lua or Rust, hit harder than Python? MultiPL-E translates HumanEval and MBPP into other languages.

## Agentic check

Do the best and worst configurations still work inside an open-source agent harness such as SWE-agent, OpenHands or Aider, and what do they cost in memory and latency on consumer hardware? A first check would use 20 to 50 SWE-bench Lite tasks, scored by resolve rate and by tool-call and format failures. Models of 1.5B and 3B are far below what these tasks demand, so the scores may sit at the floor. Measuring memory and latency needs a runtime that executes 3 and 2 bit weights directly (see Limits in [experiment_design.md](experiment_design.md)).

## Larger models on agentic tasks

Models up to 32B fit on one 48 GB GPU at 4 bits. Evaluating them on repository-level issue resolution and multi-turn tool use would measure agent capability directly, for which single-function benchmarks are only a proxy.