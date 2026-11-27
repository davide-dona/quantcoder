from quantcoder.tables import ParquetTable


class Sequences(ParquetTable):
    """One row per held-out sequence, with sums over its next-token predictions under both models."""

    FILE_NAME = "sequences.parquet"
    COLUMNS = {
        "row_id": "int64",
        "num_predictions": "int64",
        "reference_nll": "float64",  # negative log-likelihood of the text under the reference model, in nats
        "candidate_nll": "float64",
        "kl_divergence": "float64",  # KL(reference || candidate) between the two next-token distributions, in nats
        "top1_agreements": "int64",  # predictions where both models rank the same token first
    }
