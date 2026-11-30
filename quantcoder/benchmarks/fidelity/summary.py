import numpy as np
import pandas as pd

from quantcoder.model_variants import ModelVariant


def summarize(comparisons: pd.DataFrame) -> pd.DataFrame:
    """Summarize the fidelity runs, one row per variant, every token weighed alike.

    Args:
        comparisons: The sequence comparisons of every variant, with the variant's identity columns.

    Returns:
        pd.DataFrame: For each quantized variant, its identity, the KL divergence and top-1
            agreement per prediction, and the perplexity of the text under it. For each BF16
            baseline, its identity and the perplexity under it, from the runs that used it as
            the reference.
    """
    identity_columns = list(ModelVariant.IDENTITY_COLUMNS)
    sums = (
        comparisons.groupby(identity_columns, dropna=False)[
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
    quantized = sums[identity_columns].assign(
        perplexity=np.exp(sums["candidate_nll"] / num_predictions),
        kl_divergence=sums["kl_divergence"] / num_predictions,
        top1_agreement=sums["top1_agreements"] / num_predictions,
    )
    # Every quantized variant of a base model reads the same text under the same reference.
    reference_perplexity = (
        np.exp(sums["reference_nll"] / num_predictions)
        .groupby(sums["base_model"])
        .first()
    )
    baselines = pd.DataFrame(
        [
            ModelVariant.baseline_of(base_model).identity() | {"perplexity": perplexity}
            for base_model, perplexity in reference_perplexity.items()
        ],
        columns=[*identity_columns, "perplexity"],
    )
    return pd.concat([quantized, baselines], ignore_index=True)
