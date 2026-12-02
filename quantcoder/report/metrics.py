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
    bootstrap: config_schemas.BootstrapConfig,
) -> pd.DataFrame:
    """Return each variant's LiveCodeBench metrics on the sampled runs, as means over problems.

    Args:
        output_root: The directory every stage writes under.
        sampled_run_kind: The LiveCodeBench runs that give pass@k.
        bootstrap: The resamples of the intervals and of the paired comparisons.

    Returns:
        pd.DataFrame: One row per variant, with the identity columns, the mean pass@k,
            completion tokens, output characters and share of each outcome, and the interval
            and difference to BF16 of pass@1.
    """
    problems = pipeline.LIVECODEBENCH_GRADE.collect(
        output_root=output_root, table=problem_measures.ProblemMeasures
    )
    return summaries.summarize(
        problems[problems["run_kind"] == sampled_run_kind],
        unit_column="question_id",
        metrics=[
            summaries.Mean(column="pass@1", compared=True),
            *(
                summaries.Mean(f"pass@{k}")
                for k in problem_measures.PASS_AT_KS
                if k != 1
            ),
            summaries.Mean("completion_tokens"),
            summaries.Mean("output_chars"),
            *(
                summaries.Mean(f"share_outcome_{outcome}")
                for outcome in response_grades.OUTCOMES
            ),
        ],
        bootstrap=bootstrap,
    )


def swe_bench(
    *, output_root: str, bootstrap: config_schemas.BootstrapConfig
) -> pd.DataFrame:
    """Return each variant's SWE-bench Verified metrics, as means over tasks.

    Args:
        output_root: The directory every stage writes under.
        bootstrap: The resamples of the intervals and of the paired comparisons.

    Returns:
        pd.DataFrame: One row per variant, with the identity columns, the resolved and
            submitted rates over all tasks, the share of each exit reason and the mean of
            each trajectory and request measure over the tasks with a finished trajectory, and the interval
            and difference to BF16 of the resolved rate.
    """
    tasks = pipeline.SWE_BENCH_GRADE.collect(
        output_root=output_root, table=task_measures.TaskMeasures
    )
    return summaries.summarize(
        tasks,
        unit_column="instance_id",
        metrics=[
            summaries.Mean(column="resolved", name="resolved_rate", compared=True),
            summaries.Mean(column="submitted", name="submitted_rate"),
            summaries.Shares(
                column="exit_reason", categories=task_measures.EXIT_REASONS
            ),
            *(
                summaries.Mean(column)
                for column in (
                    "num_actions",
                    "num_malformed_tool_calls",
                    "num_repeated_actions",
                    "num_api_calls",
                    "prompt_tokens",
                    "completion_tokens",
                    "wall_clock_s",
                    "environment_s",
                    "model_s",
                )
            ),
        ],
        bootstrap=bootstrap,
    )
