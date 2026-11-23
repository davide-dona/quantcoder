# Research questions

Open-source agent harnesses such as SWE-agent, OpenHands and Aider are freely available, so the model is what keeps a coding agent off consumer hardware. Agentic use needs long contexts and many turns of reliable generation, which strong models serve only on large GPUs or through paid APIs. Running a model locally keeps code private, avoids per-call costs and works offline. Mekala et al. find that 4 bit quantization loses most on long-context tasks (see [papers](papers/README.md)), and agents rely on exactly those.

The project asks how much weight precision a small code LLM needs. Quantization stores each weight in fewer bits, which shrinks the model enough to run on consumer hardware and removes information the model may need. We measure where coding ability starts to fall as different quantization methods are applied, and how far they can be pushed before the model becomes unusable.

%#TODO: Move into an evaluation part keeping that part more generic as possible
Coding ability is measured as pass@1: the fraction of benchmark tasks for which the single solution a model generates passes all tests. The reference is the unquantized model, stored in 16 bit floating point (bf16).

## Questions in scope

### RQ1: At which precision does coding ability fall?

For each model, we quantize the weights to 8, 4, 3, and 2 bits and compare pass@1 with the bf16 model on the same tasks.

- Hypothesis: 8 and 4 bits are indistinguishable from bf16, 3 bits loses a measurable share of tasks, and 2 bits leaves the model unusable.
- Evidence: the paired pass@1 difference to bf16 with its bootstrap interval, per benchmark and model.

### RQ2: How far do calibrated methods move that point?

Round to nearest (RTN) rounds every weight independently and needs no data. GPTQ and AWQ use a small calibration set to choose a rounding that preserves each layer's outputs. At 4, 3, and 2 bits all three use the same quantization scheme, so they differ only in how they round.

- Hypothesis: the methods agree at 4 bits and above, and GPTQ and AWQ retain clearly more than RTN at 3 and 2 bits.
- Evidence: pass@1 per method at each bit width, and the fidelity metrics of RQ4.

### RQ3: At equal size, is a larger model at low precision better than a smaller one at high precision?

A 7B model at 3 or 4 bits takes about as much space as a 3B model in bf16, and a 3B model at 8 bits about as much as a 1.5B model in bf16. Someone with a fixed memory budget has to choose between them.

- Hypothesis: the larger model at 3 or 4 bits beats the smaller model at any precision of the same size.
- Evidence: pass@1 against the size of the weights on disk, with all models on one axis.

### RQ4: Does the output distribution degrade before pass@1 does?

The benchmarks have 164 and 378 tasks, so pass@1 cannot resolve small losses. Fidelity compares the next-token distributions of a quantized model and its bf16 original on held-out code: the Kullback-Leibler (KL) divergence between them, how often they agree on the most likely token, and perplexity.

- Hypothesis: KL divergence grows steadily as bits are removed, including between settings whose pass@1 intervals overlap.
- Evidence: KL divergence per method and bit width, next to the pass@1 results.
