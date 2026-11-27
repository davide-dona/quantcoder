import math
from dataclasses import dataclass
from typing import ClassVar

from quantcoder.tables import ParquetTable


@dataclass(frozen=True, slots=True)
class Fidelity:
    """How closely a quantized variant predicts the held-out text like its BF16 model, every token weighed alike."""

    COLUMNS: ClassVar[dict[str, str]] = {
        "kl_divergence": "float64",
        "top1_agreement": "float64",
        "reference_perplexity": "float64",
        "candidate_perplexity": "float64",
    }

    kl_divergence: float  # KL(reference || candidate) per prediction, in nats
    top1_agreement: (
        float  # share of predictions where both models rank the same token first
    )
    reference_perplexity: float
    candidate_perplexity: float


class SequenceComparisons(ParquetTable):
    """One row per held-out sequence, with the sums of `SequenceFidelity`."""

    FILE_NAME = "sequences.parquet"
    COLUMNS = {
        "row_id": "int64",
        "num_predictions": "int64",
        "reference_nll": "float64",
        "candidate_nll": "float64",
        "kl_divergence": "float64",
        "top1_agreements": "int64",
    }

    def fidelity(self) -> Fidelity:
        """Average the sums over every prediction of every sequence.

        Returns:
            Fidelity: The KL divergence and top-1 agreement per prediction, and both perplexities.
        """
        sums = self.frame.sum()
        num_predictions = sums["num_predictions"]
        return Fidelity(
            kl_divergence=float(sums["kl_divergence"] / num_predictions),
            top1_agreement=float(sums["top1_agreements"] / num_predictions),
            reference_perplexity=math.exp(sums["reference_nll"] / num_predictions),
            candidate_perplexity=math.exp(sums["candidate_nll"] / num_predictions),
        )
