from quantcoder.benchmarks.swe_bench import task_measures
from quantcoder.report import names
from quantcoder.report.tables import layout

# SWE-bench Verified Mini scores, the tasks whose verdict flips from BF16's, and why the agent stopped.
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


def _workflow_table(*, suffix: str) -> layout.TableLayout:
    """Return the layout of a table of how the agent works on SWE-bench Verified Mini, per task.

    Every cell adds the half-width of its 95% interval.

    Args:
        suffix: Appended to each measure's column, `""` for the variant's mean or
            `"_difference"` for its paired difference to BF16.

    Returns:
        layout.TableLayout: The table's layout.
    """

    def column(
        header: str, name: str, *, digits: int, factor: float = 1.0
    ) -> layout.Column:
        return layout.Column(
            header=header,
            column=f"{name}{suffix}",
            digits=digits,
            factor=factor,
            with_interval=True,
        )

    return layout.TableLayout(
        columns=[
            column("Actions", "num_actions", digits=1),
            column("Calls", "num_api_calls", digits=1),
            column("Malformed", "num_malformed_tool_calls", digits=2),
            column("Repeated", "num_repeated_actions", digits=2),
            layout.ColumnGroup(
                header="Tokens (k)",
                columns=[
                    column("Prompt", "prompt_tokens", digits=0, factor=1e-3),
                    column("Completion", "completion_tokens", digits=1, factor=1e-3),
                ],
            ),
            layout.ColumnGroup(
                header="Time (min)",
                columns=[
                    column("Model", "model_s", digits=1, factor=1 / 60),
                    column("Env.", "environment_s", digits=1, factor=1 / 60),
                ],
            ),
        ]
    )


# How the agent works on SWE-bench Verified Mini, as means per task over the tasks with a finished
# trajectory. The resolved and submitted rates are in `SWE_BENCH_TABLE`.
SWE_BENCH_WORKFLOW_TABLE = _workflow_table(suffix="")
# The same measures as paired differences to BF16, over the tasks both finished. The BF16
# rows are empty.
SWE_BENCH_WORKFLOW_DIFFERENCE_TABLE = _workflow_table(suffix="_difference")
