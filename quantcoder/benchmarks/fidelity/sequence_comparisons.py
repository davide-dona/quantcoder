from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from quantcoder.tables import ParquetTable

if TYPE_CHECKING:
    from transformers import PreTrainedModel


class SequenceComparisons(ParquetTable):
    """One row per held-out sequence, with sums over its next-token predictions under both models."""

    FILE_NAME = "sequence_comparisons.parquet"
    COLUMNS = {
        # the sequence's row in the corpus as published, before the shuffle
        "corpus_index": "int64",
        # number of next-token predictions in the sequence
        "num_predictions": "int64",
        # negative log-likelihood of the text under each model, in nats
        "reference_nll": "float64",
        "candidate_nll": "float64",
        # KL(reference || candidate) between the two next-token distributions, in nats
        "kl_divergence": "float64",
        # predictions where both models rank the same token first
        "top1_agreements": "int64",
    }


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
    import torch

    rows = []
    with torch.inference_mode():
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
    return SequenceComparisons.from_rows(rows)


def _compare_sequence(
    *, reference: PreTrainedModel, candidate: PreTrainedModel, input_ids: list[int]
) -> dict[str, Any]:
    """Return the sums of one sequence's next-token comparisons, on the reference model's device.

    The log-probabilities are computed in float32 over chunks of positions, so only one
    chunk of the full-vocabulary distributions is held at a time.
    """
    import torch
    import torch.nn.functional as F

    reference_logits = reference(
        torch.tensor([input_ids], device=reference.device)
    ).logits[0, :-1]
    candidate_logits = candidate(
        torch.tensor([input_ids], device=candidate.device)
    ).logits[0, :-1]
    device = reference_logits.device
    targets = torch.tensor(input_ids[1:], device=device).unsqueeze(1)  # (P, 1)
    # reference NLL, candidate NLL, KL divergence and top-1 agreements, summed over positions
    sums = torch.zeros(4, dtype=torch.float64, device=device)
    for start in range(0, len(targets), 256):
        end = start + 256
        reference_log_probs = torch.log_softmax(
            reference_logits[start:end].float(), dim=-1
        )
        candidate_log_probs = torch.log_softmax(
            candidate_logits[start:end].to(device).float(), dim=-1
        )
        chunk_targets = targets[start:end]
        sums += torch.stack(
            [
                -reference_log_probs.gather(1, chunk_targets).sum(),
                -candidate_log_probs.gather(1, chunk_targets).sum(),
                F.kl_div(
                    input=candidate_log_probs,
                    target=reference_log_probs,
                    reduction="sum",
                    log_target=True,
                ),
                (
                    reference_log_probs.argmax(dim=1)
                    == candidate_log_probs.argmax(dim=1)
                ).sum(),
            ]
        ).double()
    reference_nll, candidate_nll, kl_divergence, top1_agreements = sums.tolist()
    return {
        "num_predictions": len(input_ids) - 1,
        "reference_nll": reference_nll,
        "candidate_nll": candidate_nll,
        "kl_divergence": kl_divergence,
        "top1_agreements": int(top1_agreements),
    }
