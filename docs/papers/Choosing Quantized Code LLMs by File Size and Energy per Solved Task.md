---
status: unread
source: https://arxiv.org/abs/2611.17605
---

# Choosing Quantized Code LLMs by File Size and Energy per Solved Task

A developer who runs a code model locally downloads one quantized file, and that file fixes both the model size and its precision. A common rule says a larger model at lower precision beats a smaller model at higher precision.

Patodiya tests this rule on Qwen2.5-Coder from 0.5B to 7B, with 24 quantized files from the Ollama registry, on HumanEval+ and MBPP+. Each file is scored by the tasks it solves and by the energy it spends per solved task on a laptop. It is the code study closest to this project: the same model family, the same benchmarks, a full ladder of bit widths and exact paired tests. It uses only ready-made llama.cpp files, so it cannot say how RTN, GPTQ and AWQ compare under one calibration set, and it never measures how far a quantized model drifts from the original.

## Experimental Settings
The models are Qwen2.5-Coder-Instruct at 0.5B, 1.5B, 3B and 7B. Every size runs five llama.cpp recipes: q3_K_M, q4_K_M, q5_K_M, q6_K and q8_0. The three smaller sizes also run fp16, and the 7B model adds q2_K to reach the lowest precision, for 24 files in total. The 7B model has no fp16 file because it does not fit in the laptop's 16 GB of memory.

A llama.cpp recipe mixes several tensor types in one file, so its name does not give the bits it actually stores. The author reads the effective bits per weight from the runtime: the 0.5B q3_K_M file stores 5.66 bits per weight, and the 7B q2_K file stores 3.16.

All files run through Ollama on a fanless MacBook Air M2, with greedy decoding, a context of 2,048 tokens and at most 768 new tokens per answer. A task is solved when the answer passes both the original and the extra tests of EvalPlus, over 542 tasks: 164 from HumanEval+ and 378 from MBPP+. Energy comes from the power readings of the CPU, GPU and memory, sampled once per second, divided by the number of solved tasks.

Two files are compared task by task with the exact McNemar test and Holm correction, with bootstrap intervals on the difference in pass rate. Two files count as equivalent when that difference stays within 3 points, a margin chosen after seeing the data.

## Results
From 1.5B up, the 4-bit recipe stays within a few points of the highest precision at its size and is among the cheapest files per solved task. The larger-model rule pays from 1.5B to 3B but fails at the next step: the 2-bit 7B file solves no more tasks than the 4-bit 3B file and spends far more energy per solved task. One shipped 3-bit file of the 3B model is broken and solves almost nothing, so the name of a file tells neither the bits it stores nor whether it works.

## Limitations
- Ready-made files only. Each file comes from the registry as built by someone else, so a difference between files can come from how each one was made.
- No distance to the original model. Flips are counted only between pairs of files, and there is no KL divergence.
- One prompt, Python only and one session per file. The energy figures hold for one laptop.
