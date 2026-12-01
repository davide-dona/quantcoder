from typing import Self

import pandas as pd

from quantcoder import config_schemas, model_variants, tables
from quantcoder.benchmarks.fidelity import metrics as fidelity_metrics
from quantcoder.benchmarks.livecodebench import answers as livecodebench_answers
from quantcoder.benchmarks.livecodebench import metrics as livecodebench_metrics
from quantcoder.benchmarks.swe import metrics as swe_metrics
from quantcoder.report.results import bootstrap as bootstrap_intervals
from quantcoder.runs import pipeline
from quantcoder.serving import memory_footprint


class VariantResults(tables.CsvTable):
    """Every measure of every variant, one row per variant.

    Shares are fractions, and intervals have the coverage of the report's bootstrap. A measure
    against the BF16 baseline is null on the baseline's own row, and a measure of a benchmark
    the variant has no run of is null.
    """

    FILE_NAME = "variant_results.csv"
    COLUMNS = (
        model_variants.ModelVariant.IDENTITY_COLUMNS
        | {
            # Memory to serve one request at the full context
            "loaded_weights_gib": "float64",
            "full_context_cache_gib": "float64",
            "full_context_request_gib": "float64",
            # Fidelity to BF16 on the held-out code text, per prediction
            "perplexity": "float64",
            "perplexity_ratio": "float64",  # perplexity over the baseline's
            "kl_divergence": "float64",
            "top1_agreement": "float64",
            # LiveCodeBench, sampled runs
            "lcb_pass@1": "float64",
            "lcb_pass@1_low": "float64",  # bootstrap interval over problems
            "lcb_pass@1_high": "float64",
            "lcb_recovery": "float64",  # pass@1 over the baseline's
            "lcb_difference": "float64",  # mean per-task difference to the baseline
            "lcb_difference_low": "float64",  # paired bootstrap interval over problems
            "lcb_difference_high": "float64",
            "lcb_differs": "boolean",  # paired bootstrap interval of the difference excludes zero
            "lcb_pass@5": "float64",
            "lcb_output_tokens": "float64",
            "lcb_output_chars": "float64",
            **{
                f"lcb_share_{failure_type}": "float64"
                for failure_type in livecodebench_answers.FAILURE_TYPES
            },
            # SWE-bench Verified, means per task
            "swe_resolved_rate": "float64",
            "swe_resolved_rate_low": "float64",  # bootstrap interval over tasks
            "swe_resolved_rate_high": "float64",
            "swe_recovery": "float64",  # resolved rate over the baseline's
            "swe_difference": "float64",  # mean per-task difference to the baseline
            "swe_difference_low": "float64",  # paired bootstrap interval over tasks
            "swe_difference_high": "float64",
            "swe_differs": "boolean",  # paired bootstrap interval of the difference excludes zero
            "swe_submitted_rate": "float64",
            **{
                f"swe_share_exit_{reason}": "float64"
                for reason in swe_metrics.EXIT_REASONS
            },
            "swe_steps": "float64",
            "swe_malformed_tool_calls": "float64",
            "swe_repeated_actions": "float64",
            "swe_api_calls": "float64",
            "swe_input_tokens": "float64",
            "swe_output_tokens": "float64",
            "swe_wall_clock_s": "float64",
            "swe_environment_s": "float64",
            "swe_model_s": "float64",
        }
    )

    @classmethod
    def collect(
        cls,
        *,
        output_root: str,
        sampled_run_kind: str,
        bootstrap: config_schemas.BootstrapConfig,
    ) -> Self:
        """Gather the metrics every variant's runs saved, and compare each quantized variant with its BF16.

        Args:
            output_root: The directory every stage writes under.
            sampled_run_kind: The LiveCodeBench runs that give pass@k.
            bootstrap: The resamples of the intervals and of the paired comparisons.

        Returns:
            Self: One row per variant.
        """
        lcb_metrics = pipeline.LIVECODEBENCH_EVALUATE.collect(
            output_root=output_root, table=livecodebench_metrics.LiveCodeBenchMetrics
        )
        problem_scores = pipeline.LIVECODEBENCH_EVALUATE.collect(
            output_root=output_root, table=livecodebench_metrics.ProblemScores
        )
        problem_scores = problem_scores[problem_scores["run_kind"] == sampled_run_kind]
        swe_tasks = pipeline.SWE_EVALUATE.collect(
            output_root=output_root, table=swe_metrics.SweTasks
        )
        results = cls._merged(
            [
                # A variant served more than once has one footprint per server, and they agree.
                pipeline.SERVE.collect(
                    output_root=output_root, table=memory_footprint.MemoryFootprint
                ).drop_duplicates("variant"),
                _fidelity(
                    pipeline.FIDELITY.collect(
                        output_root=output_root, table=fidelity_metrics.FidelityMetrics
                    )
                ),
                # LiveCodeBench: pass@k from the sampled runs, with its interval over problems
                _prefixed(
                    lcb_metrics[lcb_metrics["run_kind"] == sampled_run_kind].drop(
                        columns="run_kind"
                    ),
                    prefix="lcb",
                ),
                _prefixed(
                    bootstrap_intervals.bootstrap_scores(
                        problem_scores,
                        task_column="question_id",
                        value_column="pass@1",
                        score_name="pass@1",
                        bootstrap=bootstrap,
                    ),
                    prefix="lcb",
                ),
                # SWE-bench: the resolved rate and the workflow, with the interval over tasks
                _prefixed(
                    pipeline.SWE_EVALUATE.collect(
                        output_root=output_root, table=swe_metrics.SweMetrics
                    ),
                    prefix="swe",
                ),
                _prefixed(
                    bootstrap_intervals.bootstrap_scores(
                        swe_tasks,
                        task_column="instance_id",
                        value_column="resolved",
                        score_name="resolved_rate",
                        bootstrap=bootstrap,
                    ),
                    prefix="swe",
                ),
            ]
        )
        return cls(
            results.assign(
                perplexity_ratio=_relative_to_baseline(results, column="perplexity"),
                lcb_recovery=_relative_to_baseline(results, column="lcb_pass@1"),
                swe_recovery=_relative_to_baseline(results, column="swe_resolved_rate"),
            )
        )

    @staticmethod
    def _merged(measures: list[pd.DataFrame]) -> pd.DataFrame:
        """Merge frames of one row per variant, keyed by `variant`, into one row per variant.

        The variants listed are those of the frames that also hold every identity column.

        Args:
            measures: Frames of one row per variant, each with `variant` and its own measures.

        Returns:
            pd.DataFrame: The identity columns, then every frame's measures in order, null
                where a frame has no row for the variant.
        """
        identity_columns = list(model_variants.ModelVariant.IDENTITY_COLUMNS)
        results = pd.concat(
            [
                frame[identity_columns]
                for frame in measures
                if set(identity_columns) <= set(frame.columns)
            ],
            ignore_index=True,
        ).drop_duplicates("variant")
        for frame in measures:
            measure_columns = [
                column for column in frame.columns if column not in identity_columns
            ]
            results = results.merge(
                frame[["variant", *measure_columns]], on="variant", how="left"
            )
        return results


def _fidelity(metrics: pd.DataFrame) -> pd.DataFrame:
    """Return the fidelity of each quantized variant, and a row per BF16 baseline with the perplexity under it.

    Every quantized variant of a base model reads the same text under the same reference,
    so the first one's reference perplexity is the baseline's.

    Args:
        metrics: The fidelity metrics of every quantized variant.

    Returns:
        pd.DataFrame: The rows of `metrics` without `reference_perplexity`, then one row per
            baseline with only its identity and `perplexity`.
    """
    identity_columns = list(model_variants.ModelVariant.IDENTITY_COLUMNS)
    reference_perplexity = metrics.groupby("base_model")["reference_perplexity"].first()
    baselines = pd.DataFrame(
        [
            model_variants.ModelVariant.baseline_of(base_model).identity()
            | {"perplexity": perplexity}
            for base_model, perplexity in reference_perplexity.items()
        ],
        columns=[*identity_columns, "perplexity"],
    )
    return pd.concat(
        [metrics.drop(columns="reference_perplexity"), baselines], ignore_index=True
    )


def _relative_to_baseline(results: pd.DataFrame, *, column: str) -> pd.Series:
    """Return each quantized variant's value of `column` over its base model's BF16 value.

    Args:
        results: One row per variant, with the identity columns and `column`.
        column: The measure compared.

    Returns:
        pd.Series: The ratio on each row of `results`, null on the baselines' rows.
    """
    baseline_values = results[results["is_baseline"]].set_index("base_model")[column]
    ratios = results[column] / results["base_model"].map(baseline_values)
    return ratios.where(~results["is_baseline"])


def _prefixed(metrics: pd.DataFrame, *, prefix: str) -> pd.DataFrame:
    """Name every metric column of a benchmark with the benchmark's prefix, such as `lcb_pass@1`.

    Args:
        metrics: One row per variant of one benchmark, with any identity columns.
        prefix: The benchmark's prefix, such as `lcb`.

    Returns:
        pd.DataFrame: The same frame, with every column but the identity columns renamed.
    """
    return metrics.rename(
        columns={
            column: f"{prefix}_{column}"
            for column in metrics.columns
            if column not in model_variants.ModelVariant.IDENTITY_COLUMNS
        }
    )
