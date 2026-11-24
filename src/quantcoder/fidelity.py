from typing import NamedTuple

import torch
from jaxtyping import Float
from transformers import PreTrainedModel

from quantcoder.parquet import ParquetTable


class SequenceFidelity(NamedTuple):
    """Sums over the next-token predictions of one sequence."""

    num_predictions: int
    reference_nll: float  # negative log-likelihood of the text under the reference model, in nats
    candidate_nll: float
    kl_divergence: float  # KL(reference || candidate) between the two next-token distributions, in nats
    top1_agreements: int  # predictions where both models rank the same token first


class SequenceComparisons(ParquetTable):
    """One row per held-out sequence, with the sums of `SequenceFidelity`."""

    COLUMNS = {
        'row_id': 'int64',
        'num_predictions': 'int64',
        'reference_nll': 'float64',
        'candidate_nll': 'float64',
        'kl_divergence': 'float64',
        'top1_agreements': 'int64',
    }


@torch.inference_mode()
def compare_on_sequence(
    *, reference: PreTrainedModel, candidate: PreTrainedModel, input_ids: list[int]
) -> SequenceFidelity:
    """Compare the next-token distributions of two models at every position of one token sequence.

    The KL divergence is exact, over the whole vocabulary. The two models may sit on
    different devices; the candidate's distributions are moved to the reference's device.
    Sums are returned rather than means, so that every token weighs the same once the
    caller divides the summed values by the summed predictions.

    Args:
        reference: The BF16 model.
        candidate: The quantized model.
        input_ids: The token ids of the sequence.

    Returns:
        SequenceFidelity: The sums over the sequence's predictions.
    """
    reference_log_probs = _next_token_log_probs(model=reference, input_ids=input_ids)
    candidate_log_probs = _next_token_log_probs(model=candidate, input_ids=input_ids).to(reference_log_probs.device)
    targets = torch.tensor(input_ids[1:], device=reference_log_probs.device).unsqueeze(1)  # (T - 1, 1)
    kl_divergence = (reference_log_probs.exp() * (reference_log_probs - candidate_log_probs)).sum()
    return SequenceFidelity(
        num_predictions=len(input_ids) - 1,
        reference_nll=-reference_log_probs.gather(1, targets).sum().item(),
        candidate_nll=-candidate_log_probs.gather(1, targets).sum().item(),
        kl_divergence=kl_divergence.item(),
        top1_agreements=(reference_log_probs.argmax(dim=1) == candidate_log_probs.argmax(dim=1)).sum().item(),
    )


def _next_token_log_probs(*, model: PreTrainedModel, input_ids: list[int]) -> Float[torch.Tensor, 'P V']:
    """Return the log-probabilities over the token following each position but the last, P = T - 1 of them."""
    logits = model(torch.tensor([input_ids], device=model.device)).logits[0, :-1]
    return torch.log_softmax(logits.float(), dim=-1)
