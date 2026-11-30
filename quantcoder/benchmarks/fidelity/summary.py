import numpy as np
import pandas as pd

from quantcoder.model_variants import ModelVariant

_IDENTITY_COLUMNS = list(ModelVariant.IDENTITY_COLUMNS)


def summarize(comparisons: pd.DataFrame) -> pd.DataFrame:
    """Summarize the fidelity runs, one row per variant, every token weighed alike.

    Args:
        comparisons: The sequence comparisons of every variant, with the variant's identity columns.

    Returns:
        pd.DataFrame: For each variant, the KL divergence and top-1 agreement per prediction,
            and the perplexity of the text under the reference and the candidate model.
    """
    sums = (
        comparisons.groupby(_IDENTITY_COLUMNS, dropna=False)[
            [
                "num_predictions",
                "reference_nll",
                "candidate_nll",
                "kl_divergence",
                "top1_agreements",
            ]
        ]
        .sum()
        .reset_index()
    )
    num_predictions = sums["num_predictions"]
    return sums[_IDENTITY_COLUMNS].assign(
        kl_divergence=sums["kl_divergence"] / num_predictions,
        top1_agreement=sums["top1_agreements"] / num_predictions,
        reference_perplexity=np.exp(sums["reference_nll"] / num_predictions),
        candidate_perplexity=np.exp(sums["candidate_nll"] / num_predictions),
    )
