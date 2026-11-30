from quantcoder.tables import ParquetTable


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
