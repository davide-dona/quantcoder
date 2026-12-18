from quantcoder.benchmarks.swe_bench import task_measures
from quantcoder.report import names
from quantcoder.report.tables import layout

# SWE-bench Verified Mini accuracy, the tasks whose verdict flips from BF16's, and why the agent stopped.
SWE_BENCH_TABLE = layout.TableLayout(
    columns=[
        layout.Column.percent(
            names.METRIC_NAMES["accuracy"], "accuracy", with_interval=True
        ),
        layout.ColumnGroup(
            header="Flips (\\%)",
            columns=[
                layout.Column.percent("To fail", "flip_to_fail_rate"),
                layout.Column.percent("To pass", "flip_to_pass_rate"),
            ],
        ),
        layout.ColumnGroup(
            header="Exit reason (\\%)",
            columns=[
                layout.Column.percent(
                    names.EXIT_REASON_NAMES[reason], f"share_exit_reason_{reason}"
                )
                for reason in task_measures.EXIT_REASONS
            ],
        ),
    ]
)


def _workflow_column(
    header: str, column: str, *, digits: int, factor: float = 1.0
) -> layout.Column:
    """Return a column of a per-task mean with its interval, in bold where it differs from BF16.

    Args:
        header: The column's header.
        column: The column of the written frame.
        digits: The number of decimals.
        factor: The factor the mean is written in.

    Returns:
        layout.Column: The column.
    """
    return layout.Column(
        header=header,
        column=column,
        digits=digits,
        factor=factor,
        with_interval=True,
        bold_if_different=True,
    )


# How the agent works on SWE-bench Verified Mini, as means per task over the tasks with a finished
# trajectory.
SWE_BENCH_WORKFLOW_TABLE = layout.TableLayout(
    columns=[
        _workflow_column("Model requests", "num_model_requests", digits=1),
        layout.ColumnGroup(
            header="Tool calls",
            columns=[
                _workflow_column("Executed", "num_tool_calls", digits=1),
                _workflow_column("Malformed", "num_malformed_tool_calls", digits=2),
                _workflow_column("Repeated", "num_repeated_tool_calls", digits=2),
            ],
        ),
        layout.ColumnGroup(
            header="Tokens (k)",
            columns=[
                _workflow_column("Input", "input_tokens", digits=0, factor=1e-3),
                _workflow_column("Output", "output_tokens", digits=1, factor=1e-3),
            ],
        ),
        _workflow_column("Model time (min)", "model_s", digits=1, factor=1 / 60),
    ]
)
