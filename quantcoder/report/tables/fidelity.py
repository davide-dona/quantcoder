from quantcoder.report import names
from quantcoder.report.tables import layout

# Fidelity to BF16 on the held-out code text, with the KL divergence in thousandths of a nat.
FIDELITY_COLUMNS = [
    layout.Column(
        header=names.METRIC_NAMES["perplexity"], column="perplexity", digits=3
    ),
    layout.Column(
        header=names.METRIC_NAMES["kl_divergence"],
        column="kl_divergence",
        digits=1,
        factor=1e3,
    ),
    layout.Column.percent(
        header=names.METRIC_NAMES["token_flip_rate"], column="token_flip_rate"
    ),
]
