from typing import Self

import pandas as pd

from quantcoder.benchmarks.fidelity.metrics import FidelityMetrics
from quantcoder.benchmarks.livecodebench.answers import FAILURE_TYPES, Answers
from quantcoder.benchmarks.livecodebench.metrics import (
    LiveCodeBenchMetrics,
    ProblemScores,
)
from quantcoder.benchmarks.swe.metrics import SweMetrics, SweTasks
from quantcoder.config import BootstrapConfig
from quantcoder.model_variants import ModelVariant
from quantcoder.report.comparisons import (
    differences_to_baseline,
    flips_against_baseline,
)
from quantcoder.runs.pipeline import (
    FIDELITY,
    LIVECODEBENCH_EVALUATE,
    SERVE,
    SWE_EVALUATE,
)
from quantcoder.serving.memory_footprint import MemoryFootprint
from quantcoder.tables import CsvTable


class VariantResults(CsvTable):
    """Every measure of every variant, one row per variant.

    Shares are fractions. A measure against the BF16 baseline is null on the baseline's own
    row, and a measure of a benchmark the variant has no run of is null.
    """

    FILE_NAME = "variant_results.csv"
    COLUMNS = (
        ModelVariant.IDENTITY_COLUMNS
        | {
            # Memory to serve one request at the full context
            "loaded_weights_gib": "float64",
            "full_context_cache_gib": "float64",
            "full_context_request_gib": "float64",
            # Fidelity to BF16 on the held-out code text, per prediction
            "perplexity": "float64",
            "kl_divergence": "float64",
            "top1_agreement": "float64",
            # LiveCodeBench, sampled runs
            "lcb_pass@1": "float64",
            "lcb_pass@5": "float64",
            "lcb_delta": "float64",  # pass@1 minus the baseline's, with its bootstrap interval
            "lcb_delta_low": "float64",
            "lcb_delta_high": "float64",
            "lcb_output_tokens": "float64",
            "lcb_output_chars": "float64",
            **{
                f"lcb_share_{failure_type}": "float64" for failure_type in FAILURE_TYPES
            },
            # LiveCodeBench, greedy runs
            "lcb_flips_down": "Int64",
            "lcb_flips_up": "Int64",
            "lcb_flip_rate": "float64",
            "lcb_mcnemar_p": "float64",
            "lcb_flips_significant": "boolean",
            # SWE-bench Verified, means per task
            "swe_resolved_rate": "float64",
            "swe_submitted_rate": "float64",
            "swe_delta": "float64",  # resolved rate minus the baseline's, with its bootstrap interval
            "swe_delta_low": "float64",
            "swe_delta_high": "float64",
            "swe_flips_down": "Int64",
            "swe_flips_up": "Int64",
            "swe_flip_rate": "float64",
            "swe_mcnemar_p": "float64",
            "swe_flips_significant": "boolean",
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
        greedy_run_kind: str,
        bootstrap: BootstrapConfig,
    ) -> Self:
        """Gather the metrics every variant's runs saved, and compare each quantized variant with its BF16.

        Args:
            output_root: The directory every stage writes under.
            sampled_run_kind: The LiveCodeBench runs that give pass@k and its difference to BF16.
            greedy_run_kind: The LiveCodeBench runs that give the flips.
            bootstrap: The resamples of the intervals. Flips are significant at one minus its
                coverage.

        Returns:
            Self: One row per variant.
        """
        significance_level = 1 - bootstrap.confidence
        lcb_metrics = LIVECODEBENCH_EVALUATE.collect(
            output_root=output_root, table=LiveCodeBenchMetrics
        )
        problem_scores = LIVECODEBENCH_EVALUATE.collect(
            output_root=output_root, table=ProblemScores
        )
        answers = LIVECODEBENCH_EVALUATE.collect(output_root=output_root, table=Answers)
        swe_tasks = SWE_EVALUATE.collect(output_root=output_root, table=SweTasks)
        return cls._merged(
            [
                # A variant served more than once has one footprint per server, and they agree.
                SERVE.collect(
                    output_root=output_root, table=MemoryFootprint
                ).drop_duplicates("variant"),
                _fidelity(
                    FIDELITY.collect(output_root=output_root, table=FidelityMetrics)
                ),
                # LiveCodeBench: pass@k from the sampled runs, flips from the greedy ones
                _prefixed(
                    lcb_metrics[lcb_metrics["run_kind"] == sampled_run_kind].drop(
                        columns="run_kind"
                    ),
                    prefix="lcb",
                ),
                differences_to_baseline(
                    problem_scores[problem_scores["run_kind"] == sampled_run_kind],
                    task_column="question_id",
                    value_column="pass@1",
                    prefix="lcb",
                    bootstrap=bootstrap,
                ),
                flips_against_baseline(
                    answers[answers["run_kind"] == greedy_run_kind],
                    task_column="question_id",
                    passed_column="passed",
                    prefix="lcb",
                    significance_level=significance_level,
                ),
                # SWE-bench: the resolved rate and the workflow, then the comparisons per task
                _prefixed(
                    SWE_EVALUATE.collect(output_root=output_root, table=SweMetrics),
                    prefix="swe",
                ),
                differences_to_baseline(
                    swe_tasks,
                    task_column="instance_id",
                    value_column="resolved",
                    prefix="swe",
                    bootstrap=bootstrap,
                ),
                flips_against_baseline(
                    swe_tasks,
                    task_column="instance_id",
                    passed_column="resolved",
                    prefix="swe",
                    significance_level=significance_level,
                ),
            ]
        )

    @classmethod
    def _merged(cls, measures: list[pd.DataFrame]) -> Self:
        """Merge frames of one row per variant, keyed by `variant`, into one row per variant.

        The variants listed are those of the frames that also hold every identity column.
        """
        identity_columns = list(ModelVariant.IDENTITY_COLUMNS)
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
        return cls(results)


def _fidelity(metrics: pd.DataFrame) -> pd.DataFrame:
    """Return the fidelity of each quantized variant, and a row per BF16 baseline with the perplexity under it.

    Every quantized variant of a base model reads the same text under the same reference,
    so the first one's reference perplexity is the baseline's.
    """
    identity_columns = list(ModelVariant.IDENTITY_COLUMNS)
    reference_perplexity = metrics.groupby("base_model")["reference_perplexity"].first()
    baselines = pd.DataFrame(
        [
            ModelVariant.baseline_of(base_model).identity() | {"perplexity": perplexity}
            for base_model, perplexity in reference_perplexity.items()
        ],
        columns=[*identity_columns, "perplexity"],
    )
    return pd.concat(
        [metrics.drop(columns="reference_perplexity"), baselines], ignore_index=True
    )


def _prefixed(metrics: pd.DataFrame, *, prefix: str) -> pd.DataFrame:
    """Name every metric column of a benchmark with the benchmark's prefix, such as `lcb_pass@1`."""
    return metrics.rename(
        columns={
            column: f"{prefix}_{column}"
            for column in metrics.columns
            if column not in ModelVariant.IDENTITY_COLUMNS
        }
    )
