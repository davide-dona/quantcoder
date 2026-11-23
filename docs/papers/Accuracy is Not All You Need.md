---
status: read by Andrea
source: https://arxiv.org/abs/2407.09141
---

# Accuracy is Not All You Need

Compressed LLMs are usually validated by benchmark accuracy, but this study shows that it doesn't capture the change of behavior that compression can cause

In this paper, the authors show that compressed models can have the same accuracy as the original model while producing different answers. They propose to measure this change differently.

The target of a compression scheme is to create a more efficient model that mimics the baseline model
as closely as possible and not necessarily to create a more capable model.

# Metrics

They propose to judge a compressed model by its distance to the original, with two metrics that agree closely: the share of flips and the KL divergence between the two models' token distributions. 

## Flips

The flip rate is the share of the response changes in the dataset:

$$\text{flips} = \frac{100}{N} \sum_{n=1}^{N} \mathbb{1}\left[c_b(n) \neq c_q(n)\right]$$

where $N$ is the number of items and $\mathbb{1}[\cdot]$ is 1 when its condition holds and 0 otherwise. $c_b(n)$ is the correctness of the baseline model on item $n$: 1 if its answer is right, 0 if it is wrong. $c_q(n)$ is the same for the quantized model. The two differ only when one model is right and the other wrong, which is a flip. Items both models get wrong do not count, because free-form wrong answers rarely match token by token and users care less about them; on multiple-choice tasks, counting them would raise the flip rate by another 20 to 40%.

## KL divergence

The KL divergence measures how far the quantized model's next-token probabilities are from the baseline's. On a multiple-choice dataset, $P_b(i, j)$ and $P_q(i, j)$ are the distributions of the baseline and the quantized model at the $j$-th token of answer option $i$. The KL divergence of the dataset averages over every token of every option and every item:

$$\text{KL} = \frac{1}{N} \sum_{\text{items}} \frac{1}{|\text{options}|} \sum_{i \in \text{options}} \frac{1}{|\text{tokens}|} \sum_{j \in \text{tokens}} D_{KL}\left(P_b(i, j) \,\|\, P_q(i, j)\right)$$

Flips need correct answers to compare against, while KL needs none, so it can be measured on any text.
