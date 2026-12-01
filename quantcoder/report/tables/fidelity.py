from quantcoder.report.tables import tabular

# Fidelity to BF16 on the held-out code text.
FIDELITY_TABLE = tabular.Table(
    columns=[
        tabular.Column(header="PPL", column="perplexity", digits=3),
        tabular.Column(header="KL", column="kl_divergence", digits=4),
        tabular.Column.percent("Top-1", "top1_agreement"),
    ]
)
