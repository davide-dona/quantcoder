from quantcoder.report.tables.tabular import Column, Table

# Fidelity to BF16 on the held-out code text.
FIDELITY_TABLE = Table(
    columns=[
        Column(header="PPL", column="perplexity", digits=3),
        Column(header="KL", column="kl_divergence", digits=4),
        Column.percent("Top-1", "top1_agreement"),
    ]
)
