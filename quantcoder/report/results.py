import pandas as pd

from quantcoder.model_variants import ModelVariant

# Every number the tables and the figure show, one row per variant. Shares are fractions,
# and a value measured against the BF16 baseline is NaN on the baseline's own row.
VARIANT_RESULTS_COLUMNS = (
    ModelVariant.IDENTITY_COLUMNS
    | {
        "loaded_weights_gib": "float64",
        "full_context_request_gib": "float64",  # weights plus the cache of one sequence at the full context
        "perplexity": "float64",
        "kl_divergence": "float64",
        "top1_agreement": "float64",
        "lcb_pass@1": "float64",
        "lcb_pass@5": "float64",
        "lcb_delta": "float64",
        "lcb_delta_low": "float64",
        "lcb_delta_high": "float64",
        "lcb_flips_down": "Int64",
        "lcb_flips_up": "Int64",
        "lcb_mcnemar_p": "float64",
        "lcb_output_tokens": "float64",
        "swe_resolved": "float64",
        "swe_delta": "float64",
        "swe_delta_low": "float64",
        "swe_delta_high": "float64",
        "swe_flips_down": "Int64",
        "swe_flips_up": "Int64",
        "swe_mcnemar_p": "float64",
        "swe_steps": "float64",
        "swe_malformed": "float64",
        "swe_repeated": "float64",
        "swe_output_tokens": "float64",
        "swe_model_s": "float64",
    }
)


def variant_results(
    *,
    memory: pd.DataFrame,
    fidelity: pd.DataFrame,
    livecodebench: pd.DataFrame,
    livecodebench_flips: pd.DataFrame,
    swe_bench: pd.DataFrame,
    swe_bench_flips: pd.DataFrame,
) -> pd.DataFrame:
    """Gather every reported number of every variant into one row.

    The values measured against the BF16 baseline are NaN on the baseline's own row.

    Args:
        memory: One row per variant with `variant`, `loaded_weights_gib` and `full_context_cache_gib`.
        fidelity: One row per quantized variant with its identity and the fidelity measures.
        livecodebench: The LiveCodeBench summary with its `pass@1` difference to BF16.
        livecodebench_flips: The flips of the greedy LiveCodeBench runs against BF16.
        swe_bench: The SWE-bench summary with its `resolved` difference to BF16.
        swe_bench_flips: The flips of the SWE-bench runs against BF16.

    Returns:
        pd.DataFrame: One row per variant with the columns of `VARIANT_RESULTS_COLUMNS`.
    """
    identities = livecodebench[list(ModelVariant.IDENTITY_COLUMNS)]
    measures = [
        memory.assign(
            full_context_request_gib=memory["loaded_weights_gib"]
            + memory["full_context_cache_gib"]
        )[["variant", "loaded_weights_gib", "full_context_request_gib"]],
        _fidelity_measures(identities=identities, fidelity=fidelity),
        livecodebench.rename(
            columns={
                "pass@1": "lcb_pass@1",
                "pass@5": "lcb_pass@5",
                "pass@1_difference": "lcb_delta",
                "pass@1_difference_low": "lcb_delta_low",
                "pass@1_difference_high": "lcb_delta_high",
                "mean_output_tokens": "lcb_output_tokens",
            }
        ),
        _flip_measures(livecodebench_flips, prefix="lcb"),
        swe_bench.rename(
            columns={
                "resolved_rate": "swe_resolved",
                "resolved_difference": "swe_delta",
                "resolved_difference_low": "swe_delta_low",
                "resolved_difference_high": "swe_delta_high",
                "mean_steps": "swe_steps",
                "mean_malformed_tool_calls": "swe_malformed",
                "mean_repeated_actions": "swe_repeated",
                "mean_output_tokens": "swe_output_tokens",
                "mean_model_s": "swe_model_s",
            }
        ),
        _flip_measures(swe_bench_flips, prefix="swe"),
    ]
    results = identities
    for frame in measures:
        kept = [
            column
            for column in frame.columns
            if column in VARIANT_RESULTS_COLUMNS and column not in identities
        ]
        results = results.merge(frame[["variant", *kept]], on="variant", how="left")
    return results.reindex(columns=list(VARIANT_RESULTS_COLUMNS)).astype(
        VARIANT_RESULTS_COLUMNS
    )


def _fidelity_measures(
    *, identities: pd.DataFrame, fidelity: pd.DataFrame
) -> pd.DataFrame:
    """Return the fidelity measures of every variant, the baseline's perplexity taken from its own fidelity runs."""
    quantized = fidelity.rename(columns={"candidate_perplexity": "perplexity"})[
        ["variant", "perplexity", "kl_divergence", "top1_agreement"]
    ]
    reference_perplexity = fidelity.groupby("base_model")[
        "reference_perplexity"
    ].first()
    baselines = identities[identities["is_baseline"]]
    baseline = pd.DataFrame(
        {
            "variant": baselines["variant"],
            "perplexity": baselines["base_model"].map(reference_perplexity),
        }
    )
    return pd.concat([quantized, baseline], ignore_index=True)


def _flip_measures(flips: pd.DataFrame, *, prefix: str) -> pd.DataFrame:
    """Rename the flip counts and McNemar p-value of each variant under a benchmark's prefix."""
    return flips.rename(
        columns={
            "correct_to_incorrect": f"{prefix}_flips_down",
            "incorrect_to_correct": f"{prefix}_flips_up",
            "mcnemar_p": f"{prefix}_mcnemar_p",
        }
    )
