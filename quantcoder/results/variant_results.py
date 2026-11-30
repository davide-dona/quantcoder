import pandas as pd

from quantcoder.benchmarks.livecodebench.answers import FAILURE_TYPES
from quantcoder.model_variants import ModelVariant
from quantcoder.tables import ParquetTable


class VariantResults(ParquetTable):
    """Every measure of every variant, one row per variant.

    Shares are fractions. A measure against the BF16 baseline is null on the baseline's own
    row, and a measure of a benchmark the variant has no run of is null.
    """

    FILE_NAME = "variant_results.parquet"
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


def variant_results(measures: list[pd.DataFrame]) -> VariantResults:
    """Gather the measures of every variant into one row per variant.

    Args:
        measures: Frames with one row per variant and a `variant` column. The variants listed
            are those of the frames that also hold every identity column.

    Returns:
        VariantResults: One row per variant.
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
    return VariantResults(results)
