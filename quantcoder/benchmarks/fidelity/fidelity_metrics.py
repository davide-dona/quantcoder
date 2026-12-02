from typing import Self

import numpy as np

from quantcoder import tables
from quantcoder.benchmarks.fidelity import sequence_measures


class FidelityMetrics(tables.JsonRowTable):
    """How closely one quantized variant follows its BF16 baseline, per prediction, every token weighed alike."""

    FILE_NAME = "fidelity_metrics.json"
    COLUMNS = {
        "perplexity": "float64",  # of the text under the variant
        "kl_divergence": "float64",
        # share of predictions where the two models rank a different token first
        "token_flip_rate": "float64",
        "baseline_perplexity": "float64",  # of the text under the BF16 baseline
    }

    @classmethod
    def of(cls, sequences: sequence_measures.SequenceMeasures) -> Self:
        """Summarize the sums of every sequence.

        Args:
            sequences: The measures of every sequence of one run.

        Returns:
            Self: The run's metrics.
        """
        sums = sequences.frame.sum()
        num_predictions = sums["num_predictions"]
        return cls.from_rows(
            [
                {
                    "perplexity": np.exp(sums["variant_nll"] / num_predictions),
                    "kl_divergence": sums["kl_divergence"] / num_predictions,
                    "token_flip_rate": sums["num_token_flips"] / num_predictions,
                    "baseline_perplexity": np.exp(
                        sums["baseline_nll"] / num_predictions
                    ),
                }
            ]
        )
