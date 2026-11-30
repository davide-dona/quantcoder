from collections.abc import Callable
from typing import Any

import pandas as pd
import torch
from jaxtyping import Float
from transformers import PreTrainedModel

from quantcoder.benchmarks.fidelity.sequences import Sequences


def compare_next_tokens(
    *,
    reference: PreTrainedModel,
    candidate: PreTrainedModel,
    row_ids: list[int],
    input_ids: list[list[int]],
    on_sequence: Callable[[], None],
) -> Sequences:
    """Compare the next-token distributions of two models at every position of every sequence.

    The KL divergence is exact, over the whole vocabulary. The two models may sit on
    different devices; the candidate's distributions are moved to the reference's device.
    Each row holds sums rather than means, so that every token weighs the same once the
    sums of all rows are divided by their summed predictions.

    Args:
        reference: The BF16 model.
        candidate: The quantized model.
        row_ids: The corpus row of each sequence.
        input_ids: The token ids of each sequence.
        on_sequence: Called after each sequence, to report progress.

    Returns:
        Sequences: One row per sequence.
    """
    rows = []
    for row_id, sequence_ids in zip(row_ids, input_ids, strict=True):
        rows.append(
            {
                "row_id": row_id,
                **_compare_sequence(
                    reference=reference, candidate=candidate, input_ids=sequence_ids
                ),
            }
        )
        on_sequence()
    return Sequences(pd.DataFrame(rows, columns=list(Sequences.COLUMNS)))


@torch.inference_mode()
def _compare_sequence(
    *, reference: PreTrainedModel, candidate: PreTrainedModel, input_ids: list[int]
) -> dict[str, Any]:
    """Return the sums of one sequence, the columns of `Sequences` but `row_id`."""
    reference_log_probs = _next_token_log_probs(model=reference, input_ids=input_ids)
    candidate_log_probs = _next_token_log_probs(
        model=candidate, input_ids=input_ids
    ).to(reference_log_probs.device)
    targets = torch.tensor(input_ids[1:], device=reference_log_probs.device).unsqueeze(
        1
    )  # (P, 1)
    kl_divergence = (
        reference_log_probs.exp() * (reference_log_probs - candidate_log_probs)
    ).sum()
    top1_agreements = (
        reference_log_probs.argmax(dim=1) == candidate_log_probs.argmax(dim=1)
    ).sum()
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
