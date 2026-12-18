from quantcoder.report import names
from quantcoder.report.tables import layout

# Fidelity to BF16 on the held-out code text, with the KL divergence in thousandths of a nat.
FIDELITY_TABLE = layout.TableLayout(
    columns=[
        layout.ValueColumn(
            header=names.METRIC_NAMES["perplexity"], column="perplexity", digits=3
        ),
        layout.ValueColumn(
            header=names.METRIC_NAMES["kl_divergence"],
            column="kl_divergence",
            digits=1,
            factor=1e3,
        ),
        layout.ValueColumn.percent(
            names.METRIC_NAMES["token_flip_rate"], "token_flip_rate"
        ),
    ]
)
