from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from quantcoder import tables

if TYPE_CHECKING:
    import torch
    import transformers
    from jaxtyping import Float, Float64, Int


class SequenceComparisons(tables.ParquetTable):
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
    reference: transformers.PreTrainedModel,
    candidate: transformers.PreTrainedModel,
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
    *,
    reference: transformers.PreTrainedModel,
    candidate: transformers.PreTrainedModel,
    input_ids: list[int],
) -> dict[str, Any]:
    """Compare the two models' next-token predictions on one sequence and sum them up.

    The positions are taken in chunks of 256, so only one chunk of the full-vocabulary
    distributions is held in float32 at a time.

    Args:
        reference: The BF16 model.
        candidate: The quantized model.
        input_ids: The token ids of the sequence.

    Returns:
        dict[str, Any]: The sequence's columns of SequenceComparisons, all but corpus_index.
    """
    import torch

    # Compute the logits of both models at every position
    reference_logits = _next_token_logits(model=reference, input_ids=input_ids)
    candidate_logits = _next_token_logits(model=candidate, input_ids=input_ids)
    targets = torch.tensor(input_ids[1:], device=reference_logits.device).unsqueeze(1)

    # Sum the NLLs, KL divergence and top-1 agreements over the sequence in chunks of 256 positions
    sums = sum(
        _compare_chunk(
            reference_logits=reference_chunk,
            candidate_logits=candidate_chunk,
            targets=target_chunk,
        )
        for reference_chunk, candidate_chunk, target_chunk in zip(
            reference_logits.split(256),
            candidate_logits.split(256),
            targets.split(256),
            strict=True,
        )
    )
    reference_nll, candidate_nll, kl_divergence, top1_agreements = sums.tolist()
    return {
        "num_predictions": len(input_ids) - 1,
        "reference_nll": reference_nll,
        "candidate_nll": candidate_nll,
        "kl_divergence": kl_divergence,
        "top1_agreements": int(top1_agreements),
    }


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
    import torch

    return model(torch.tensor([input_ids], device=model.device)).logits[0, :-1]


def _compare_chunk(
    *,
    reference_logits: Float[torch.Tensor, "C V"],
    candidate_logits: Float[torch.Tensor, "C V"],
    targets: Int[torch.Tensor, "C 1"],
) -> Float64[torch.Tensor, "4"]:  # noqa: UP037 (a jaxtyping shape, not a forward reference)
    """Compare the two models' next-token predictions at a chunk of positions.

    Args:
        reference_logits: The reference model's logits at C positions.
        candidate_logits: The candidate model's logits at the same positions, on any device.
        targets: The token that actually follows each position, on the reference's device.

    Returns:
        Float64[Tensor, "4"]: The reference NLL, candidate NLL, KL(reference || candidate)
            in nats and the number of top-1 agreements, on the reference's device.
    """
    import torch
    import torch.nn.functional as F

    reference_log_probs = torch.log_softmax(reference_logits.float(), dim=-1)
    candidate_log_probs = torch.log_softmax(
        candidate_logits.to(reference_logits.device).float(), dim=-1
    )
    return torch.stack(
        [
            -reference_log_probs.gather(1, targets).sum(),
            -candidate_log_probs.gather(1, targets).sum(),
            F.kl_div(
                input=candidate_log_probs,
                target=reference_log_probs,
                reduction="sum",
                log_target=True,
            ),
            (
                reference_log_probs.argmax(dim=1) == candidate_log_probs.argmax(dim=1)
            ).sum(),
        ]
    ).double()
