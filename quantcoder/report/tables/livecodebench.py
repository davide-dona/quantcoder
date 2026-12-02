from quantcoder.benchmarks.livecodebench import response_grades
from quantcoder.report import names
from quantcoder.report.tables import layout

# LiveCodeBench scores on the sampled runs.
LIVECODEBENCH_TABLE = layout.TableLayout(
    columns=[
        layout.Column.percent("pass@1", "pass@1", with_interval=True),
        layout.Column.percent("pass@5", "pass@5"),
    ]
)
# The share of each outcome of the sampled LiveCodeBench responses.
LIVECODEBENCH_OUTCOMES_TABLE = layout.TableLayout(
    columns=[
        layout.ColumnGroup(
            header="Outcome (\\%)",
            columns=[
                layout.Column.percent(
                    names.OUTCOME_NAMES[outcome], f"share_outcome_{outcome}"
                )
                for outcome in response_grades.OUTCOMES
            ],
        )
    ]
)
