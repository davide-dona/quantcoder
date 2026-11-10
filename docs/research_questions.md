# Research questions

The project asks how much weight precision a small code LLM needs. Quantization stores each weight in fewer bits, which shrinks the model enough to run on consumer hardware and removes information the model may need. We measure where coding ability starts to fall as the bit width drops from 16 to 2, and how much the choice of quantization method moves that point.

Coding ability is measured as pass@1: the fraction of benchmark tasks for which the single solution a model generates passes all tests. The reference is the unquantized model, stored in 16 bit floating point (bf16).

## Questions in scope

### RQ1: At which precision does coding ability fall?

For each model, we quantize the weights to 8, 4, 3, and 2 bits and compare pass@1 with the bf16 model on the same tasks.

- Hypothesis: 8 and 4 bits are indistinguishable from bf16, 3 bits loses a measurable share of tasks, and 2 bits leaves the model unusable.
- Evidence: the paired pass@1 difference to bf16 with its bootstrap interval, per benchmark and model.

### RQ2: How far do calibrated methods move that point?

Round to nearest (RTN) rounds every weight independently and needs no data. GPTQ and AWQ use a small calibration set to choose a rounding that preserves each layer's outputs. All three use the same bit widths and the same quantization scheme, so they differ only in how they round.

- Hypothesis: the methods agree at 4 bits and above, and GPTQ and AWQ retain clearly more than RTN at 3 and 2 bits.
- Evidence: pass@1 per method at each bit width, and the fidelity metrics of RQ4.

### RQ3: At equal size, is a larger model at low precision better than a smaller one at high precision?

A 7B model at 3 bits and a 1.5B model at 16 bits take about the same space. Someone with a fixed memory budget has to choose between them.

- Hypothesis: the larger model at 3 or 4 bits beats the smaller model at any precision of the same size.
- Evidence: pass@1 against the size of the weights on disk, with both models on one axis.

### RQ4: Does the output distribution degrade before pass@1 does?

The benchmarks have 164 and 378 tasks, so pass@1 cannot resolve small losses. The fidelity stage compares the next-token distributions of a quantized model and its bf16 original on held-out code: the Kullback-Leibler (KL) divergence between them, how often they agree on the most likely token, and perplexity.

- Hypothesis: KL divergence grows steadily as bits are removed, including between settings whose pass@1 intervals overlap.
- Evidence: KL divergence per method and bit width, next to the pass@1 results.

## Deferred questions

These come from the [project sketch](sketch.pdf) and are out of scope until the questions above are answered. The repository is built so that each one adds configuration or a stage without restructuring.

- Does calibrating on code beat calibrating on generic text? Giagnorio et al. already report that code calibration helps at 3 and 2 bits (see [papers](papers/README.md)), so this would be a replication on newer models.
- Does recovery fine-tuning with QLoRA close the remaining gap, compared with fine-tuning the bf16 model on the same data?
- Are low-resource programming languages hit harder than Python?
- Do the best quantized models still work inside an open-source agent harness on a small set of repository-level tasks?
