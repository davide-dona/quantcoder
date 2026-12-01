from quantcoder.benchmarks.livecodebench.answers import FAILURE_TYPES
from quantcoder.report.names import OUTCOME_NAMES
from quantcoder.report.tables.tabular import Column, ColumnGroup, Table

# LiveCodeBench scores on the sampled runs.
LIVECODEBENCH_TABLE = Table(
    columns=[
        Column.percent("pass@1", "lcb_pass@1", with_interval=True),
        Column.percent("pass@5", "lcb_pass@5"),
    ]
)
# The share of each outcome of the sampled LiveCodeBench answers.
LIVECODEBENCH_OUTCOMES_TABLE = Table(
    columns=[
        ColumnGroup(
            header="Outcome (\\%)",
            columns=[
                Column.percent(OUTCOME_NAMES[failure_type], f"lcb_share_{failure_type}")
                for failure_type in FAILURE_TYPES
            ],
        )
    ]
)
