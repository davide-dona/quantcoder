from quantcoder.report.tables import layout

# Fidelity to BF16 on the held-out code text.
FIDELITY_TABLE = layout.TableLayout(
    columns=[
        layout.Column(header="PPL", column="perplexity", digits=3),
        layout.Column(header="KL", column="kl_divergence", digits=4),
        layout.Column.percent("Top-1", "top1_agreement"),
    ]
)
