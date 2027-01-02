from quantcoder import tables


class FidelityMetrics(tables.Table):
    """How closely one quantized variant follows its BF16 baseline."""

    FILE_NAME = "fidelity_metrics.jsonl"
    COLUMNS = {
        # of the text under the BF16 baseline
        "baseline_perplexity": "float64",
        # of the text under the variant
        "perplexity": "float64",
        # KL(baseline || variant) between the two next-token distributions, in nats
        "kl_divergence": "float64",
        # share of predictions where the two models rank a different token first
        "token_flip_rate": "float64",
    }
