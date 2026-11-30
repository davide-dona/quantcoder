from collections.abc import Callable
from typing import Any

import pandas as pd
import torch
from jaxtyping import Float
from transformers import PreTrainedModel

from quantcoder.benchmarks.fidelity.sequence_comparisons import SequenceComparisons


def compare_models(
    *,
    reference: PreTrainedModel,
    candidate: PreTrainedModel,
    corpus_indices: list[int],
    input_ids: list[list[int]],
    on_sequence: Callable[[], None],
) -> SequenceComparisons:
    """Compare the next-token distributions of two models at every position of every sequence.

    The KL divergence is computed over the whole vocabulary. The two models may sit on
    different devices. Returns the sums of each sequence, which can be summarized later 
    to get the average KL divergence and top-1 agreement per prediction.

    Args:
        reference: The BF16 model.
        candidate: The quantized model.
        corpus_indices: The corpus index of each sequence.
        input_ids: The token ids of each sequence.
        on_sequence: Called after each sequence, to report progress.

    Returns:
        SequenceComparisons: One row per sequence.
    """
    rows = []
    # Compare the two models on every sequence, one at a time
    for corpus_index, sequence_ids in zip(corpus_indices, input_ids, strict=True):
        rows.append(
            {
                "corpus_index": corpus_index,
                **_compare_sequence(
                    reference=reference, candidate=candidate, input_ids=sequence_ids
                ),
            }
        )
        on_sequence()
    return SequenceComparisons(
        pd.DataFrame(rows, columns=list(SequenceComparisons.COLUMNS))
    )


@torch.inference_mode()
def _compare_sequence(
    *, reference: PreTrainedModel, candidate: PreTrainedModel, input_ids: list[int]
) -> dict[str, Any]:
    """Return the KL divergence and top-1 agreement between the two models on a single sequence."""
    # Compute the log-probabilities of the next token at every position, for both models
    reference_log_probs = _next_token_log_probs(model=reference, input_ids=input_ids)
    candidate_log_probs = _next_token_log_probs(
        model=candidate, input_ids=input_ids
    ).to(reference_log_probs.device)
    # Transform the targets into a tensor of shape (P, 1)
    targets = torch.tensor(input_ids[1:], device=reference_log_probs.device).unsqueeze(
        1
    )  # (P, 1)
    # Compute the KL divergence and the number of top-1 agreements between the two models
    kl_divergence = (
        reference_log_probs.exp() * (reference_log_probs - candidate_log_probs)
    ).sum()
    top1_agreements = (
        reference_log_probs.argmax(dim=1) == candidate_log_probs.argmax(dim=1)
    ).sum()
    # Return the sums of each quantity
    return {
        "num_predictions": len(input_ids) - 1,
        "reference_nll": -reference_log_probs.gather(1, targets).sum().item(),
        "candidate_nll": -candidate_log_probs.gather(1, targets).sum().item(),
        "kl_divergence": kl_divergence.item(),
        "top1_agreements": top1_agreements.item(),
    }


def _next_token_log_probs(
    *, model: PreTrainedModel, input_ids: list[int]
) -> Float[torch.Tensor, "P V"]:
    """Return the log-probabilities over the token following each position but the last, P = T - 1 of them."""
    logits = model(torch.tensor([input_ids], device=model.device)).logits[0, :-1]
    return torch.log_softmax(logits.float(), dim=-1)
