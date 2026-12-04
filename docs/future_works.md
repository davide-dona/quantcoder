# Future works

- Mixture-of-experts code models, such as the Qwen3-Coder MoE models. Their expert layers quantize differently from dense models.
- Other groupings: one scale per output channel, or groups of 64 or 32 values, at the same bit widths.
- SmoothQuant (weights and activations at 8 bits) and BiLLM (1 bit), the two other methods of the Qwen3 study.
- KL divergence on long code documents, up to the context lengths of the SWE trajectories, reported against position in the text.
- Speed per variant: time to first token, time per output token and throughput, measured one request at a time.
- Bigger benchmarks for statistical significance, for example SWE Verified Bench instead of SWE Verified Mini Bench.
- Repeated greedy runs of every variant, to measure the run-to-run noise in the flips and the SWE-bench scores: vLLM greedy decoding is not repeatable under batching.

## To consider after running

These change only the report, so they need no new run.

- SWE-bench: drop the equivalence band, since 50 tasks give an interval of about plus or minus 10 points; report the interval, flips and McNemar instead.
- Implement the exact McNemar test on flips, which `docs/plan.md` names but no code computes.
- LiveCodeBench: if the interval is about plus or minus 2 points or wider, use a 90% interval for equivalence or a wider margin, chosen from the pilot's interval width only.
