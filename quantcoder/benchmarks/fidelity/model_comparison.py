import math

import torch
import torch.nn.functional as F
import tqdm
import transformers
from jaxtyping import Float, Float64, Int

from quantcoder.benchmarks.fidelity import metrics as fidelity_metrics

# Positions compared at a time, which bounds the memory the float32 distributions take
_CHUNK_SIZE = 512


def compare_models(
    *,
    baseline: transformers.PreTrainedModel,
    variant: transformers.PreTrainedModel,
    input_ids: list[list[int]],
) -> fidelity_metrics.FidelityMetrics:
    """Compare the next-token distributions of two models at every position of every sequence.

    The KL divergence is computed over the whole vocabulary. The two models may sit on
    different devices.

    Args:
        baseline: The BF16 model.
        variant: The quantized model.
        input_ids: The token ids of each sequence.

    Returns:
        FidelityMetrics: The averages over every prediction of every sequence.
    """
    # Compare all the sequences, summing the partial results
    with torch.inference_mode():
        sums = sum(
            _compare_sequence(
                baseline=baseline, variant=variant, input_ids=sequence_ids
            )
            for sequence_ids in tqdm.tqdm(input_ids, unit="sequence")
        )
    # Average the sums over every prediction of every sequence
    num_predictions = sum(len(sequence_ids) - 1 for sequence_ids in input_ids)
    baseline_nll, variant_nll, kl_divergence, token_flip_rate = (
        sums / num_predictions
    ).tolist()
    return fidelity_metrics.FidelityMetrics.from_rows(
        [
            {
                "perplexity": math.exp(variant_nll),
                "kl_divergence": kl_divergence,
                "token_flip_rate": token_flip_rate,
                "baseline_perplexity": math.exp(baseline_nll),
            }
        ]
    )


def _compare_sequence(
    *,
    baseline: transformers.PreTrainedModel,
    variant: transformers.PreTrainedModel,
    input_ids: list[int],
) -> Float64[torch.Tensor, "4"]:
    """Compare the two models' next-token predictions on one sequence and sum them up.

    The positions are taken in chunks of `_CHUNK_SIZE`, so only one chunk of the full-vocabulary
    distributions is held in float32 at a time.

    Args:
        baseline: The BF16 model.
        variant: The quantized model.
        input_ids: The token ids of the sequence.

    Returns:
        Float64[Tensor, "4"]: The sums of `_compare_chunk` over the sequence.
    """
    baseline_logits = _next_token_logits(model=baseline, input_ids=input_ids)
    variant_logits = _next_token_logits(model=variant, input_ids=input_ids)
    targets = torch.tensor(input_ids[1:], device=baseline_logits.device).unsqueeze(1)
    # Break down the comparison in chunks and sum the results
    return sum(
        _compare_chunk(
            baseline_logits=baseline_chunk,
            variant_logits=variant_chunk,
            targets=target_chunk,
        )
        for baseline_chunk, variant_chunk, target_chunk in zip(
            baseline_logits.split(_CHUNK_SIZE),
            variant_logits.split(_CHUNK_SIZE),
            targets.split(_CHUNK_SIZE),
            strict=True,
        )
    )


def _next_token_logits(
    *, model: transformers.PreTrainedModel, input_ids: list[int]
) -> Float[torch.Tensor, "P V"]:
    """Run the model on a sequence and return its logits for the token after each position.

    Last token is ignored, since it has no next token.

    Args:
        model: The model, on whichever device it sits.
        input_ids: The token ids of the sequence, T of them.

    Returns:
        Float[Tensor, "P V"]: The logits on the model's device, P = T - 1 rows over the vocabulary.
    """
    return model(torch.tensor([input_ids], device=model.device)).logits[0, :-1]


def _compare_chunk(
    *,
    baseline_logits: Float[torch.Tensor, "C V"],
    variant_logits: Float[torch.Tensor, "C V"],
    targets: Int[torch.Tensor, "C 1"],
) -> Float64[torch.Tensor, "4"]:
    """Compare the two models' next-token predictions at a chunk of positions.

    Args:
        baseline_logits: The baseline model's logits at C positions.
        variant_logits: The variant model's logits at the same positions, on any device.
        targets: The token that actually follows each position, on the baseline's device.

    Returns:
        Float64[Tensor, "4"]: The baseline NLL, variant NLL, KL(baseline || variant)
            in nats and the number of token flips, on the baseline's device.
    """
    baseline_log_probs = torch.log_softmax(baseline_logits.float(), dim=-1)
    variant_log_probs = torch.log_softmax(
        variant_logits.to(baseline_logits.device).float(), dim=-1
    )
    return torch.stack(
        [
            -baseline_log_probs.gather(1, targets).sum(),
            -variant_log_probs.gather(1, targets).sum(),
            F.kl_div(
                input=variant_log_probs,
                target=baseline_log_probs,
                reduction="sum",
                log_target=True,
            ),
            (baseline_log_probs.argmax(dim=1) != variant_log_probs.argmax(dim=1)).sum(),
        ]
    ).double()
