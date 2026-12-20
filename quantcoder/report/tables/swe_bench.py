from quantcoder.benchmarks.swe_bench import task_measures
from quantcoder.report import names
from quantcoder.report.tables import layout

# SWE-bench Verified Mini accuracy, the tasks whose verdict flips from BF16's, why the agent stopped, and the tasks it submitted with an empty patch.
SWE_BENCH_TABLE = layout.TableLayout(
    columns=[
        layout.ValueColumn.percent(
            names.METRIC_NAMES["accuracy"], "accuracy", with_interval=True
        ),
        layout.ColumnGroup(
            header="Flips (\\%)",
            columns=[
                layout.ValueColumn.percent("To fail", "flip_to_fail_rate"),
                layout.ValueColumn.percent("To pass", "flip_to_pass_rate"),
            ],
        ),
        layout.ColumnGroup(
            header="Exit reason (\\%)",
            columns=[
                layout.ValueColumn.percent(
                    names.EXIT_REASON_NAMES[reason], f"share_exit_reason_{reason}"
                )
                for reason in task_measures.EXIT_REASONS
            ],
        ),
        layout.ValueColumn.percent("Empty submission (\\%)", "empty_submission_rate"),
    ]
)

# How the agent's runs fail on SWE-bench Verified Mini: why they stop, what goes wrong on the way, and
# how many resolve their task. Every cell is a number of tasks, out of the same 50 for every variant.
SWE_BENCH_WORKFLOW_TABLE = layout.TableLayout(
    columns=[
        layout.ColumnGroup(
            header="Exit reason",
            columns=[
                layout.ValueColumn(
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
                layout.ValueColumn(
                    header="Loop", column="num_tasks_with_loop", digits=0
                ),
                layout.ValueColumn(
                    header="Malformed call",
                    column="num_tasks_with_malformed_tool_call",
                    digits=0,
                ),
            ],
        ),
        layout.ValueColumn(header="Resolved", column="num_resolved", digits=0),
    ]
)


def _effort_group(
    header: str, column: str, *, digits: int, factor: float = 1.0
) -> layout.ColumnGroup:
    """Return the columns of a mean over the shared tasks and of its difference to BF16.

    Args:
        header: The header over the two columns.
        column: The column of the written frame that holds the mean.
        digits: The number of decimals.
        factor: The factor the mean is written in.

    Returns:
        layout.ColumnGroup: The two columns.
    """
    return layout.ColumnGroup(
        header=header,
        columns=[
            layout.ValueColumn(
                header="Mean", column=column, digits=digits, factor=factor
            ),
            layout.ValueColumn(
                header="$\\Delta$ BF16",
                column=f"{column}_difference",
                digits=digits,
                factor=factor,
                with_interval=True,
            ),
        ],
    )


# The effort of the agent on the SWE-bench Verified Mini tasks that both the variant and its BF16 submitted.
SWE_BENCH_EFFORT_TABLE = layout.TableLayout(
    columns=[
        layout.ValueColumn(
            header="Shared tasks", column="num_shared_submissions", digits=0
        ),
        _effort_group("Model requests", "shared_num_model_requests", digits=1),
        _effort_group(
            "Output tokens (k)", "shared_output_tokens", digits=1, factor=1e-3
        ),
    ]
)
