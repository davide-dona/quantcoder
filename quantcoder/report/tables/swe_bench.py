from quantcoder.benchmarks.swe.metrics import EXIT_REASONS
from quantcoder.report.names import EXIT_REASON_NAMES
from quantcoder.report.tables.tabular import Column, ColumnGroup, Table

# SWE-bench Verified scores and why the agent stopped.
SWE_BENCH_TABLE = Table(
    columns=[
        Column.percent("Resolved", "swe_resolved_rate", with_interval=True),
        Column.percent("Submitted", "swe_submitted_rate"),
        ColumnGroup(
            header="Exit (\\%)",
            columns=[
                Column.percent(EXIT_REASON_NAMES[reason], f"swe_share_exit_{reason}")
                for reason in EXIT_REASONS
            ],
        ),
    ]
)
# How the agent works on SWE-bench Verified, as means per task. The resolved and submitted
# rates are in `SWE_BENCH_TABLE`.
WORKFLOW_TABLE = Table(
    columns=[
        Column(header="Steps", column="swe_steps", digits=1),
        Column(header="Calls", column="swe_api_calls", digits=1),
        Column(header="Malformed", column="swe_malformed_tool_calls", digits=2),
        Column(header="Repeated", column="swe_repeated_actions", digits=2),
        ColumnGroup(
            header="Tokens (k)",
            columns=[
                Column(header="In", column="swe_input_tokens", digits=0, factor=1e-3),
                Column(header="Out", column="swe_output_tokens", digits=1, factor=1e-3),
            ],
        ),
        ColumnGroup(
            header="Time (min)",
            columns=[
                Column(header="Model", column="swe_model_s", digits=1, factor=1 / 60),
                Column(
                    header="Env.", column="swe_environment_s", digits=1, factor=1 / 60
                ),
            ],
        ),
    ]
)
