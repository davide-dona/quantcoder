from typing import NamedTuple

import torch
from transformers import PreTrainedModel


class SequenceFidelity(NamedTuple):
    """Sums over the next-token predictions of one sequence."""

    num_predictions: int
    reference_nll: float  # negative log-likelihood of the text under the reference model, in nats
    candidate_nll: float
    kl_divergence: float  # KL(reference || candidate) between the two next-token distributions
    top1_agreements: int  # predictions where both models rank the same token first


@torch.inference_mode()
def compare_on_sequence(
    *, reference: PreTrainedModel, candidate: PreTrainedModel, input_ids: list[int]
) -> SequenceFidelity:
    """Compare the next-token distributions of two models at every position of one token sequence."""
    reference_log_probs = _next_token_log_probs(reference, input_ids)
    candidate_log_probs = _next_token_log_probs(candidate, input_ids).to(reference_log_probs.device)
    targets = torch.tensor(input_ids[1:], device=reference_log_probs.device).unsqueeze(1)
    kl_divergence = (reference_log_probs.exp() * (reference_log_probs - candidate_log_probs)).sum()
    return SequenceFidelity(
        num_predictions=len(input_ids) - 1,
        reference_nll=-reference_log_probs.gather(1, targets).sum().item(),
        candidate_nll=-candidate_log_probs.gather(1, targets).sum().item(),
        kl_divergence=kl_divergence.item(),
        top1_agreements=(reference_log_probs.argmax(dim=1) == candidate_log_probs.argmax(dim=1)).sum().item(),
    )


def _next_token_log_probs(model: PreTrainedModel, input_ids: list[int]) -> torch.Tensor:
    """Return the log-probabilities over the token following each position but the last, shape (T - 1, V)."""
    logits = model(torch.tensor([input_ids], device=model.device)).logits[0, :-1]
    return torch.log_softmax(logits.float(), dim=-1)
