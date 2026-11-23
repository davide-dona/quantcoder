---
status: unread
source: https://arxiv.org/abs/2407.09141
---

# Accuracy is Not All You Need

Compressed LLMs are usually validated by benchmark accuracy: when the compressed model scores about the same as the original, it is assumed to behave the same.

Dutta et al. show that this assumption fails. Under quantization, pruning and layer dropping, accuracy moves by 0 to 2 points while many single answers change. They call these changes flips, answers that go from correct to wrong or from wrong to correct. The two directions roughly cancel, so the score hides them.

They propose to judge a compressed model by its distance to the original, with two metrics that agree closely: the share of flips and the KL divergence between the two models' token distributions. The study covers only 8 and 4 bits, on general chat models of 6B to 70B parameters, with no code task.

## Method
A flip is a test item that one model answers correctly and the other does not. Items both models get wrong are excluded, even when the wrong answer changes. The KL divergence runs from the original model's next-token distribution to the compressed model's, averaged over every token of every answer option and item.

The models are Llama2 chat (7B, 13B, 70B) and Yi chat (6B, 34B). The schemes are LLM.int8 at W8A8, bitsandbytes at W4A4, GPTQ at W8A16 and W4A16, AWQ at W4A16, and SmoothQuant at W8A8. GPTQ and AWQ use group size 128 and their default settings. Tasks are MMLU, PIQA, HellaSwag, ARC, LAMBADA and Winogrande, plus GSM8k and TriviaQA for generation and MT-Bench judged by GPT-4.

The authors explain why flips cancel in four steps:

1. Quantization perturbs the probabilities of the answer options like noise.
2. An answer whose best option leads the second by a small margin is the most likely to change.
3. Wrong answers have smaller margins than correct ones, so they change at least twice as often (on MMLU with Llama2-7B chat at 4 bits, 19.9% of wrong answers change against 12.8% of correct ones).
4. Some of the changed wrong answers land on the correct option, which offsets the correct answers lost.

The same cancellation affects perplexity. When Gaussian noise is added to the log-probabilities of Llama2-13B chat, perplexity stays at 5.70, while KL rises from 0 to 5.67 and the share of tokens the model would pick greedily falls from 61.3% to 21.5%.

## Results
Four findings bear on this project:

- **Accuracy hides the change.** On MMLU with Llama2-7B chat (47.2% baseline), GPTQ at 4 bits loses 0.58 points but flips 8.26% of answers, and AWQ loses 0.62 points with 7.50% flips. Only GPTQ at 8 bits keeps flips near zero, at 1.42% or less on every task.
- **KL tracks flips.** Across models and schemes on MMLU, the Spearman correlation between KL and flips is 0.981. KL needs no labels, so it can be measured on any text.
- **Fewer bits and smaller models flip more.** At 4 bits Llama2-70B chat flips 4.05% to 5.65% of MMLU answers, against 7.50% to 10.65% for the 7B.
- **Flips show in free generation.** On MT-Bench, Llama2-70B chat falls from 7.43 to 6.80 with GPTQ and 6.94 with AWQ at 4 bits, and the second turn loses more than the first.

This project's paired comparison already counts flips: the McNemar test uses exactly the tasks that only one of the two models solves.

## Limitations
- **A flip is only a warning.** The authors say a high flip rate may or may not lead to degradation a user notices.
- **No low bits, no code, no statistics.** Nothing below 4 bits is tested. The calibration data of GPTQ and AWQ is not reported, and each scheme runs in a different library.
- **The perplexity argument is an analogy.** The authors state that they do not know whether noise on the log-probabilities models real quantization error.
