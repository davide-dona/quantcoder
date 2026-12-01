from quantcoder.benchmarks.swe import metrics as swe_metrics
from quantcoder.report import names
from quantcoder.report.tables import tabular

# SWE-bench Verified scores and why the agent stopped.
SWE_BENCH_TABLE = tabular.Table(
    columns=[
        tabular.Column.percent("Resolved", "swe_resolved_rate", with_interval=True),
        tabular.Column.percent("Submitted", "swe_submitted_rate"),
        tabular.ColumnGroup(
            header="Exit (\\%)",
            columns=[
                tabular.Column.percent(
                    names.EXIT_REASON_NAMES[reason], f"swe_share_exit_{reason}"
                )
                for reason in swe_metrics.EXIT_REASONS
            ],
        ),
    ]
)
# How the agent works on SWE-bench Verified, as means per task. The resolved and submitted
# rates are in `SWE_BENCH_TABLE`.
WORKFLOW_TABLE = tabular.Table(
    columns=[
        tabular.Column(header="Steps", column="swe_steps", digits=1),
        tabular.Column(header="Calls", column="swe_api_calls", digits=1),
        tabular.Column(header="Malformed", column="swe_malformed_tool_calls", digits=2),
        tabular.Column(header="Repeated", column="swe_repeated_actions", digits=2),
        tabular.ColumnGroup(
            header="Tokens (k)",
            columns=[
                tabular.Column(
                    header="In", column="swe_input_tokens", digits=0, factor=1e-3
                ),
                tabular.Column(
                    header="Out", column="swe_output_tokens", digits=1, factor=1e-3
                ),
            ],
        ),
        tabular.ColumnGroup(
            header="Time (min)",
            columns=[
                tabular.Column(
                    header="Model", column="swe_model_s", digits=1, factor=1 / 60
                ),
                tabular.Column(
                    header="Env.", column="swe_environment_s", digits=1, factor=1 / 60
                ),
            ],
        ),
    ]
)
