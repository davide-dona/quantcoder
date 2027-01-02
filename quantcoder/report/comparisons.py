import pandas as pd

from quantcoder import model_variants
from quantcoder.benchmarks import summary


def with_baseline_perplexity(fidelity: pd.DataFrame) -> pd.DataFrame:
    """Add a row per BF16 baseline with the perplexity under it.

    Every quantized variant of a base model reads the same text under the same baseline,
    so the first one's baseline perplexity is the baseline's own.

    Args:
        fidelity: One row per quantized variant, with the identity columns and the fidelity metrics.

    Returns:
        pd.DataFrame: The same rows, then one row per baseline with only its identity and `perplexity`.
    """
    baseline_perplexity = fidelity.groupby("base_model")["baseline_perplexity"].first()
    baselines = pd.DataFrame(
        [
            model_variants.VariantIdentity(
                base_model=base_model,
                quantization_method=model_variants.BASELINE_METHOD,
                bits=None,
                group_size=None,
            ).row()
            | {"perplexity": perplexity}
            for base_model, perplexity in baseline_perplexity.items()
        ]
    )
    return pd.concat([fidelity, baselines], ignore_index=True)


def pair_comparisons(
    *,
    problems: pd.DataFrame,
    tasks: pd.DataFrame,
    memory: pd.DataFrame,
    pairs: list[summary.VariantPair],
    bootstrap: summary.Bootstrap,
) -> pd.DataFrame:
    """Return each pair's memory and paired accuracy differences, as the larger model minus the smaller.

    Args:
        problems: One row per variant, run and problem, with the problem results.
        tasks: One row per variant and task, with the task results.
        memory: One row per variant, with the identity columns and the memory metrics.
        pairs: The variants compared.
        bootstrap: The settings of the intervals.

    Returns:
        pd.DataFrame: One row per pair, in order, with the variant names `larger` and
            `smaller`, `livecodebench_accuracy_difference` and `swe_bench_accuracy_difference`, each with its
            `_low` and `_high` bounds, then each side's identity columns and memory in GiB,
            prefixed `larger_` and `smaller_`. A value is null while a variant it needs has
            no results.
    """
    frame = summary.compare_pairs(
        problems[problems["run_name"] == "sampled"],
        unit_column="question_id",
        value_column="pass@1",
        name="livecodebench_accuracy_difference",
        pairs=pairs,
        bootstrap=bootstrap,
    ).merge(
        summary.compare_pairs(
            tasks,
            unit_column="instance_id",
            value_column="resolved",
            name="swe_bench_accuracy_difference",
            pairs=pairs,
            bootstrap=bootstrap,
        ),
        on=["larger", "smaller"],
        validate="one_to_one",
    )
    # Each side's identity, which names it in the table, and its memory
    variants = memory[
        [*model_variants.VariantIdentity.COLUMNS, "full_context_request_gib"]
    ].rename(columns={"full_context_request_gib": "gib"})
    for side in ("larger", "smaller"):
        frame = frame.merge(
            variants.add_prefix(f"{side}_"),
            left_on=side,
            right_on=f"{side}_variant",
            how="left",
            validate="many_to_one",
        )
    return frame
