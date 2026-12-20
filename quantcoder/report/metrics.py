import pandas as pd

from quantcoder import config_schemas, model_variants
from quantcoder.benchmarks.fidelity import fidelity_metrics
from quantcoder.benchmarks.livecodebench import problem_measures, response_grades
from quantcoder.benchmarks.swe_bench import task_measures
from quantcoder.report import summaries
from quantcoder.runs import pipeline
from quantcoder.serving import memory_metrics


def memory(*, output_root: str) -> pd.DataFrame:
    """Return the memory metrics of each served variant: what it needs for one request at the full context.

    Args:
        output_root: The directory every stage writes under.

    Returns:
        pd.DataFrame: One row per variant, with the identity columns and the memory metrics.
    """
    # A variant served more than once has one row per server, and they agree.
    return pipeline.SERVE.collect(
        output_root=output_root, table=memory_metrics.MemoryMetrics
    ).drop_duplicates("variant")


def fidelity(*, output_root: str) -> pd.DataFrame:
    """Return the fidelity metrics of each quantized variant, and a row per BF16 baseline with the perplexity under it.

    Every quantized variant of a base model reads the same text under the same baseline,
    so the first one's baseline perplexity is the baseline's own.

    Args:
        output_root: The directory every stage writes under.

    Returns:
        pd.DataFrame: One row per quantized variant with its fidelity metrics, then one row
            per baseline with only its identity and `perplexity`.
    """
    metrics = pipeline.FIDELITY_COMPARE.collect(
        output_root=output_root, table=fidelity_metrics.FidelityMetrics
    )
    identity_columns = list(model_variants.ModelVariant.IDENTITY_COLUMNS)
    baseline_perplexity = metrics.groupby("base_model")["baseline_perplexity"].first()
    baselines = pd.DataFrame(
        [
            model_variants.ModelVariant.baseline_of(base_model).identity()
            | {"perplexity": perplexity}
            for base_model, perplexity in baseline_perplexity.items()
        ],
        columns=[*identity_columns, "perplexity"],
    )
    return pd.concat(
        [metrics.drop(columns="baseline_perplexity"), baselines], ignore_index=True
    )


def livecodebench(
    *,
    output_root: str,
    sampled_run_kind: str,
    greedy_run_kind: str,
    bootstrap: config_schemas.BootstrapConfig,
) -> pd.DataFrame:
    """Return each variant's LiveCodeBench metrics: means over problems on the sampled runs, and flips on the greedy runs.

    Args:
        output_root: The directory every stage writes under.
        sampled_run_kind: The LiveCodeBench runs that give pass@k.
        greedy_run_kind: The LiveCodeBench runs of one response per problem that give the flips.
        bootstrap: The resamples of the intervals and of the paired comparisons.

    Returns:
        pd.DataFrame: One row per variant, with the identity columns, the accuracy, which
            is the mean pass@1, the mean of every other pass@k, output tokens, output
            characters and share of each outcome, the interval and difference to BF16 of the
            accuracy and of every pass@k, and the share of problems that flip from BF16's
            greedy verdict in each direction. A variant with only one kind of run has nulls
            for the other's metrics.
    """
    problems = pipeline.LIVECODEBENCH_GRADE.collect(
        output_root=output_root, table=problem_measures.ProblemMeasures
    )
    sampled = summaries.summarize(
        problems[problems["run_kind"] == sampled_run_kind],
        unit_column="question_id",
        metrics=[
            summaries.Mean(column="pass@1", name="accuracy", compared=True),
            *(
                summaries.Mean(column=f"pass@{k}", compared=True)
                for k in problem_measures.PASS_AT_KS
                if k != 1
            ),
            summaries.Mean("output_tokens"),
            summaries.Mean("output_chars"),
            *(
                summaries.Mean(f"share_outcome_{outcome}")
                for outcome in response_grades.OUTCOMES
            ),
        ],
        bootstrap=bootstrap,
    )
    # With one response per problem, pass@1 is the problem's pass or fail verdict
    greedy = summaries.summarize(
        problems[problems["run_kind"] == greedy_run_kind],
        unit_column="question_id",
        metrics=[summaries.Flips("pass@1")],
        bootstrap=bootstrap,
    )
    return sampled.merge(
        greedy,
        on=list(model_variants.ModelVariant.IDENTITY_COLUMNS),
        how="outer",
        validate="one_to_one",
    )


def swe_bench(
    *,
    output_root: str,
    loop_min_repeated_tool_calls: int,
    bootstrap: config_schemas.BootstrapConfig,
) -> pd.DataFrame:
    """Return each variant's SWE-bench Verified Mini metrics: how often it solves a task, how its runs fail and the effort of the runs it submits.

    Args:
        output_root: The directory every stage writes under.
        loop_min_repeated_tool_calls: The fewest repeated tool calls in a run that count as a loop.
        bootstrap: The resamples of the intervals and of the paired comparisons.

    Returns:
        pd.DataFrame: One row per variant, with the identity columns, the accuracy,
            which is the share of all tasks resolved, the share of tasks that flip from
            BF16's verdict in each direction, the share and the number of tasks with each exit
            reason, the number of tasks with a loop, with a malformed tool call and resolved,
            the share of empty submissions, and the number of shared submissions, which are
            the tasks both the variant and its BF16 submitted, with the mean model requests
            and output tokens over them. The accuracy and the two means have their interval
            and difference to BF16.
    """
    tasks = _with_run_conditions(
        pipeline.SWE_BENCH_GRADE.collect(
            output_root=output_root, table=task_measures.TaskMeasures
        ),
        loop_min_repeated_tool_calls=loop_min_repeated_tool_calls,
    )
    return summaries.summarize(
        tasks,
        unit_column="instance_id",
        metrics=[
            summaries.Mean(column="resolved", name="accuracy", compared=True),
            summaries.Flips("resolved"),
            summaries.Shares(
                column="exit_reason", categories=task_measures.EXIT_REASONS
            ),
            *(
                summaries.Count(
                    column="exit_reason",
                    name=f"num_exit_reason_{reason}",
                    category=reason,
                )
                for reason in task_measures.EXIT_REASONS
            ),
            summaries.Count(column="has_loop", name="num_tasks_with_loop"),
            summaries.Count(
                column="has_malformed_tool_call",
                name="num_tasks_with_malformed_tool_call",
            ),
            summaries.Count(column="resolved", name="num_resolved"),
            summaries.Mean(column="empty_submission", name="empty_submission_rate"),
            summaries.Count(column="shared_submission", name="num_shared_submissions"),
            summaries.Mean("shared_num_model_requests", compared=True),
            summaries.Mean("shared_output_tokens", compared=True),
        ],
        bootstrap=bootstrap,
    )


def _with_run_conditions(
    tasks: pd.DataFrame, *, loop_min_repeated_tool_calls: int
) -> pd.DataFrame:
    """Add to each task what happened in its run, and its effort when the run compares with BF16's.

    Args:
        tasks: One row per variant and task, with the identity columns and the task measures.
        loop_min_repeated_tool_calls: The fewest repeated tool calls in a run that count as a loop.

    Returns:
        pd.DataFrame: The same rows with the conditions `has_loop`, `has_malformed_tool_call`,
            `empty_submission` and `shared_submission`, and with `shared_num_model_requests`
            and `shared_output_tokens`, null unless the submission is shared. A BF16 run shares
            every submission with itself.
    """
    submitted = tasks["exit_reason"].eq("submit").fillna(False).astype(bool)
    baseline_submissions = tasks.loc[
        submitted & tasks["is_baseline"], ["base_model", "instance_id"]
    ]
    task_keys = pd.MultiIndex.from_frame(tasks[["base_model", "instance_id"]])
    shared = submitted & task_keys.isin(pd.MultiIndex.from_frame(baseline_submissions))
    return tasks.assign(
        has_loop=tasks["num_repeated_tool_calls"] >= loop_min_repeated_tool_calls,
        has_malformed_tool_call=tasks["num_malformed_tool_calls"] > 0,
        empty_submission=submitted & (tasks["outcome"] == "empty_patch"),
        shared_submission=shared,
        shared_num_model_requests=tasks["num_model_requests"].where(shared),
        shared_output_tokens=tasks["output_tokens"].where(shared),
    )


def pair_comparisons(
    *,
    output_root: str,
    sampled_run_kind: str,
    pairs: list[config_schemas.VariantPairConfig],
    bootstrap: config_schemas.BootstrapConfig,
) -> pd.DataFrame:
    """Return each pair's memory and paired accuracy differences, as the larger model minus the smaller.

    Args:
        output_root: The directory every stage writes under.
        sampled_run_kind: The LiveCodeBench runs that give pass@k.
        pairs: The variants compared, by name.
        bootstrap: The resamples of the paired comparisons.

    Returns:
        pd.DataFrame: One row per pair, in order, with the variant names `larger` and
            `smaller`, `livecodebench_accuracy_difference` and `swe_bench_accuracy_difference`, each with its
            `_low` and `_high` bounds, then each side's identity columns and memory in GiB,
            prefixed `larger_` and `smaller_`. A value is null while a variant it needs has
            no results.
    """
    problems = pipeline.LIVECODEBENCH_GRADE.collect(
        output_root=output_root, table=problem_measures.ProblemMeasures
    )
    tasks = pipeline.SWE_BENCH_GRADE.collect(
        output_root=output_root, table=task_measures.TaskMeasures
    )
    livecodebench = summaries.compare_pairs(
        problems[problems["run_kind"] == sampled_run_kind],
        unit_column="question_id",
        value_column="pass@1",
        pairs=pairs,
        bootstrap=bootstrap,
    )
    swe_bench = summaries.compare_pairs(
        tasks,
        unit_column="instance_id",
        value_column="resolved",
        pairs=pairs,
        bootstrap=bootstrap,
    )
    # Name each difference after its benchmark, as both are of the accuracy
    frame = livecodebench.rename(
        columns=lambda column: column.replace(
            "difference", "livecodebench_accuracy_difference"
        )
    ).merge(
        swe_bench.rename(
            columns=lambda column: column.replace(
                "difference", "swe_bench_accuracy_difference"
            )
        ),
        on=["larger", "smaller"],
        validate="one_to_one",
    )
    # Each side's identity, which names it in the table, and its memory
    variants = memory(output_root=output_root)[
        [*model_variants.ModelVariant.IDENTITY_COLUMNS, "full_context_request_gib"]
    ].rename(columns={"full_context_request_gib": "gib"})
    for side in ("larger", "smaller"):
        frame = frame.merge(
            variants.add_prefix(f"{side}_"),
            left_on=side,
            right_on=f"{side}_variant",
            how="left",
            validate="many_to_one",
        ).drop(columns=f"{side}_variant")
    return frame
