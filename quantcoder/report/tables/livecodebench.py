from quantcoder.benchmarks.livecodebench import answers as livecodebench_answers
from quantcoder.report import names
from quantcoder.report.tables import tabular

# LiveCodeBench scores on the sampled runs.
LIVECODEBENCH_TABLE = tabular.Table(
    columns=[
        tabular.Column.percent("pass@1", "lcb_pass@1", with_interval=True),
        tabular.Column.percent("pass@5", "lcb_pass@5"),
    ]
)
# The share of each outcome of the sampled LiveCodeBench answers.
LIVECODEBENCH_OUTCOMES_TABLE = tabular.Table(
    columns=[
        tabular.ColumnGroup(
            header="Outcome (\\%)",
            columns=[
                tabular.Column.percent(
                    names.OUTCOME_NAMES[failure_type], f"lcb_share_{failure_type}"
                )
                for failure_type in livecodebench_answers.FAILURE_TYPES
            ],
        )
    ]
)
