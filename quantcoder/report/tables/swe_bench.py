from quantcoder.benchmarks.swe_bench import task_measures
from quantcoder.report import names
from quantcoder.report.tables import layout

# SWE-bench Verified scores, the tasks whose verdict flips from BF16's, and why the agent stopped.
SWE_BENCH_TABLE = layout.TableLayout(
    columns=[
        layout.Column.percent("Resolved", "resolved_rate", with_interval=True),
        layout.ColumnGroup(
            header="Flips (\\%)",
            columns=[
                layout.Column.percent("To fail", "flip_to_fail_rate"),
                layout.Column.percent("To pass", "flip_to_pass_rate"),
            ],
        ),
        layout.Column.percent("Submitted", "submitted_rate"),
        layout.ColumnGroup(
            header="Exit (\\%)",
            columns=[
                layout.Column.percent(
                    names.EXIT_REASON_NAMES[reason], f"share_exit_reason_{reason}"
                )
                for reason in task_measures.EXIT_REASONS
            ],
        ),
    ]
)
# How the agent works on SWE-bench Verified, as means per task. The resolved and submitted
# rates are in `SWE_BENCH_TABLE`.
SWE_BENCH_WORKFLOW_TABLE = layout.TableLayout(
    columns=[
        layout.Column(header="Actions", column="num_actions", digits=1),
        layout.Column(header="Calls", column="num_api_calls", digits=1),
        layout.Column(header="Malformed", column="num_malformed_tool_calls", digits=2),
        layout.Column(header="Repeated", column="num_repeated_actions", digits=2),
        layout.ColumnGroup(
            header="Tokens (k)",
            columns=[
                layout.Column(
                    header="Prompt", column="prompt_tokens", digits=0, factor=1e-3
                ),
                layout.Column(
                    header="Completion",
                    column="completion_tokens",
                    digits=1,
                    factor=1e-3,
                ),
            ],
        ),
        layout.ColumnGroup(
            header="Time (min)",
            columns=[
                layout.Column(
                    header="Model", column="model_s", digits=1, factor=1 / 60
                ),
                layout.Column(
                    header="Env.", column="environment_s", digits=1, factor=1 / 60
                ),
            ],
        ),
    ]
)
