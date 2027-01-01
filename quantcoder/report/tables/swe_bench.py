from quantcoder.benchmarks.swe_bench import trajectories
from quantcoder.report import names
from quantcoder.report.tables import layout

# SWE-bench Verified Mini accuracy, the tasks whose verdict flips from BF16's, why the agent stopped, and the tasks it submitted with an empty patch.
SWE_BENCH_COLUMNS = [
    layout.Column.percent(
        header=names.METRIC_NAMES["accuracy"], column="accuracy", with_interval=True
    ),
    layout.ColumnGroup(
        header="Flips (\\%)",
        columns=[
            layout.Column.percent(header="To fail", column="flip_to_fail_rate"),
            layout.Column.percent(header="To pass", column="flip_to_pass_rate"),
        ],
    ),
    layout.ColumnGroup(
        header="Exit reason (\\%)",
        columns=[
            layout.Column.percent(
                header=names.EXIT_REASON_NAMES[reason],
                column=f"share_exit_reason_{reason}",
            )
            for reason in trajectories.EXIT_REASONS
        ],
    ),
    layout.Column.percent(
        header="Empty submission (\\%)", column="empty_submission_rate"
    ),
]

# How the agent's trajectories fail on SWE-bench Verified Mini: why they stop, what goes wrong on the way, and
# how many resolve their task. Every cell is a number of tasks, out of the same 50 for every variant.
SWE_BENCH_WORKFLOW_COLUMNS = [
    layout.ColumnGroup(
        header="Exit reason",
        columns=[
            layout.Column(
                header=names.EXIT_REASON_NAMES[reason],
                column=f"num_exit_reason_{reason}",
                digits=0,
            )
            for reason in ("submit", "format_errors", "response_timeout")
        ],
    ),
    layout.ColumnGroup(
        header="Tasks with",
        columns=[
            layout.Column(header="Loop", column="num_tasks_with_loop", digits=0),
            layout.Column(
                header="Malformed call",
                column="num_tasks_with_malformed_tool_call",
                digits=0,
            ),
        ],
    ),
    layout.Column(header="Resolved", column="num_resolved", digits=0),
]


def _effort_group(
    *, header: str, column: str, factor: float = 1.0
) -> layout.ColumnGroup:
    """Return the columns of a mean over the shared tasks and of its difference to BF16.

    Args:
        header: The header over the two columns.
        column: The column of the written frame that holds the mean.
        factor: The factor the mean is written in.

    Returns:
        layout.ColumnGroup: The two columns.
    """
    return layout.ColumnGroup(
        header=header,
        columns=[
            layout.Column(header="Mean", column=column, digits=1, factor=factor),
            layout.Column(
                header="$\\Delta$ BF16",
                column=f"{column}_difference",
                digits=1,
                factor=factor,
                with_interval=True,
            ),
        ],
    )


# The effort of the agent on the SWE-bench Verified Mini tasks that both the variant and its BF16 submitted.
SWE_BENCH_EFFORT_COLUMNS = [
    layout.Column(header="Shared tasks", column="num_shared_submissions", digits=0),
    _effort_group(header="Model requests", column="shared_num_model_requests"),
    _effort_group(
        header="Output tokens (k)", column="shared_output_tokens", factor=1e-3
    ),
]
