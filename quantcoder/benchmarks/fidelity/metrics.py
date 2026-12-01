from typing import Self

import numpy as np

from quantcoder.benchmarks.fidelity.sequence_comparisons import SequenceComparisons
from quantcoder.tables import JsonRowTable


class FidelityMetrics(JsonRowTable):
    """How closely one quantized variant follows its BF16 reference, per prediction, every token weighed alike."""

    FILE_NAME = "metrics.json"
    COLUMNS = {
        "perplexity": "float64",  # of the text under the variant
        "kl_divergence": "float64",
        "top1_agreement": "float64",
        "reference_perplexity": "float64",  # of the text under the BF16 reference
    }

    @classmethod
    def of(cls, comparisons: SequenceComparisons) -> Self:
        """Summarize the sums of every sequence.

        Args:
            comparisons: The sequence comparisons of one run.

        Returns:
            Self: The run's metrics.
        """
        sums = comparisons.frame.sum()
        num_predictions = sums["num_predictions"]
        return cls.from_rows(
            [
                {
                    "perplexity": np.exp(sums["candidate_nll"] / num_predictions),
                    "kl_divergence": sums["kl_divergence"] / num_predictions,
                    "top1_agreement": sums["top1_agreements"] / num_predictions,
                    "reference_perplexity": np.exp(
                        sums["reference_nll"] / num_predictions
                    ),
                }
            ]
        )
