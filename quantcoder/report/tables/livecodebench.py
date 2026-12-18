from quantcoder.benchmarks.livecodebench import problem_measures
from quantcoder.report import names
from quantcoder.report.tables import layout

# LiveCodeBench accuracy and pass@k on the sampled runs, and the problems whose greedy verdict flips from BF16's.
LIVECODEBENCH_TABLE = layout.TableLayout(
    columns=[
        layout.ValueColumn.percent(
            names.METRIC_NAMES["accuracy"], "accuracy", with_interval=True
        ),
        *(
            layout.ValueColumn.percent(f"pass@{k}", f"pass@{k}", with_interval=True)
            for k in problem_measures.PASS_AT_KS
            if k != 1
        ),
        layout.ColumnGroup(
            header="Flips (\\%)",
            columns=[
                layout.ValueColumn.percent("To fail", "flip_to_fail_rate"),
                layout.ValueColumn.percent("To pass", "flip_to_pass_rate"),
            ],
        ),
    ]
)
# The share of the sampled LiveCodeBench responses that are correct, and of each error.
LIVECODEBENCH_ERRORS_TABLE = layout.TableLayout(
    columns=[
        layout.ValueColumn.percent(names.METRIC_NAMES["accuracy"], "accuracy"),
        layout.ColumnGroup(
            header="Errors",
            columns=[
                layout.ValueColumn.percent(name, f"share_outcome_{outcome}")
                for outcome, name in names.ERROR_NAMES.items()
            ],
        ),
    ]
)
