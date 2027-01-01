from quantcoder.benchmarks.livecodebench import problem_results
from quantcoder.report import names
from quantcoder.report.tables import layout

# LiveCodeBench accuracy and pass@k on the sampled runs, and the problems whose greedy verdict flips from BF16's.
LIVECODEBENCH_COLUMNS = [
    layout.Column.percent(
        header=names.METRIC_NAMES["accuracy"], column="accuracy", with_interval=True
    ),
    *(
        layout.Column.percent(
            header=f"pass@{k}", column=f"pass@{k}", with_interval=True
        )
        for k in problem_results.PASS_AT_KS
        if k != 1
    ),
    layout.ColumnGroup(
        header="Flips (\\%)",
        columns=[
            layout.Column.percent(header="To fail", column="flip_to_fail_rate"),
            layout.Column.percent(header="To pass", column="flip_to_pass_rate"),
        ],
    ),
]
# The share of the sampled LiveCodeBench generations that are correct, and of each error.
LIVECODEBENCH_ERRORS_COLUMNS = [
    layout.Column.percent(header=names.METRIC_NAMES["accuracy"], column="accuracy"),
    layout.ColumnGroup(
        header="Errors",
        columns=[
            layout.Column.percent(header=name, column=f"share_outcome_{outcome}")
            for outcome, name in names.ERROR_NAMES.items()
        ],
    ),
]
