import numpy as np
import pandas as pd
from scipy.stats import binomtest

from quantcoder.model_variants import ModelVariant

_IDENTITY_COLUMNS = list(ModelVariant.IDENTITY_COLUMNS)


def differences_to_baseline(
    per_task: pd.DataFrame,
    *,
    task_column: str,
    value_column: str,
    num_resamples: int,
    confidence: float,
    seed: int,
) -> pd.DataFrame:
    """Return each quantized variant's mean per-task difference to its base model's BF16, with a bootstrap interval.

    Args:
        per_task: One row per variant and task, with the variant's identity columns, `task_column`
            and `value_column`.
        task_column: The column that names the task.
        value_column: The per-task score compared, such as `pass@1`, or whether the task was solved.
        num_resamples: The number of bootstrap resamples.
        confidence: The coverage of the interval, such as 0.95.
        seed: The seed of the resamples.

    Returns:
        pd.DataFrame: One row per quantized variant with `variant`, the mean difference and the
            interval's bounds, over the tasks both the variant and its baseline were scored on.
    """
    generator = np.random.default_rng(seed)
    values = per_task.assign(**{value_column: per_task[value_column].astype(float)})
    rows = []
    quantized = values[~values["is_baseline"]]
    for (variant, base_model), frame in quantized.groupby(["variant", "base_model"]):
        baseline = _baseline_of(values, base_model=base_model)
        variant_values, baseline_values = frame.set_index(task_column)[
            value_column
        ].align(baseline.set_index(task_column)[value_column], join="inner")
        differences = (variant_values - baseline_values).to_numpy(dtype=float)
        low, high = paired_bootstrap_interval(
            differences,
            num_resamples=num_resamples,
            confidence=confidence,
            generator=generator,
        )
        rows.append(
            {
                "variant": variant,
                f"{value_column}_difference": differences.mean(),
                f"{value_column}_difference_low": low,
                f"{value_column}_difference_high": high,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "variant",
            f"{value_column}_difference",
            f"{value_column}_difference_low",
            f"{value_column}_difference_high",
        ],
    )


def flips_against_baseline(
    per_task: pd.DataFrame, *, task_column: str, passed_column: str
) -> pd.DataFrame:
    """Count, for each quantized variant, the tasks whose verdict differs from its base model's BF16 run.

    Args:
        per_task: One row per variant and task, with the variant's identity columns, `task_column`
            and `passed_column`.
        task_column: The column that names the task.
        passed_column: The column that says whether the task was solved.

    Returns:
        pd.DataFrame: For each quantized variant, the flips in each direction and their rate over
            the tasks both were scored on, and the exact McNemar p-value.
    """
    rows = []
    quantized = per_task[~per_task["is_baseline"]]
    for values, frame in quantized.groupby(_IDENTITY_COLUMNS, dropna=False):
        identity = dict(zip(_IDENTITY_COLUMNS, values, strict=True))
        baseline = _baseline_of(per_task, base_model=identity["base_model"])
        baseline_passed, variant_passed = baseline.set_index(task_column)[
            passed_column
        ].align(frame.set_index(task_column)[passed_column], join="inner")
        baseline_passed = baseline_passed.to_numpy(dtype=bool)
        variant_passed = variant_passed.to_numpy(dtype=bool)
        correct_to_incorrect = int((baseline_passed & ~variant_passed).sum())
        incorrect_to_correct = int((~baseline_passed & variant_passed).sum())
        rows.append(
            {
                **identity,
                "num_tasks": len(baseline_passed),
                "correct_to_incorrect": correct_to_incorrect,
                "incorrect_to_correct": incorrect_to_correct,
                "flip_rate": (correct_to_incorrect + incorrect_to_correct)
                / len(baseline_passed),
                "mcnemar_p": mcnemar_exact(
                    reference_passed=baseline_passed, candidate_passed=variant_passed
                ),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            *_IDENTITY_COLUMNS,
            "num_tasks",
            "correct_to_incorrect",
            "incorrect_to_correct",
            "flip_rate",
            "mcnemar_p",
        ],
    )


def paired_bootstrap_interval(
    differences: np.ndarray,
    *,
    num_resamples: int,
    confidence: float,
    generator: np.random.Generator,
) -> tuple[float, float]:
    """Return a percentile bootstrap interval for the mean of per-task differences between two models.

    Each task contributes one difference, such as a variant's pass@1 minus its baseline's,
    and tasks are resampled as units, so the pairing between the two models is kept.

    Args:
        differences: One difference per task.
        num_resamples: The number of bootstrap resamples.
        confidence: The coverage of the interval, such as 0.95.
        generator: The random generator of the resamples.

    Returns:
        tuple[float, float]: The lower and upper bounds.
    """
    indices = generator.integers(
        0, len(differences), size=(num_resamples, len(differences))
    )
    tail = (1 - confidence) / 2
    low, high = np.quantile(differences[indices].mean(axis=1), [tail, 1 - tail])
    return float(low), float(high)


def mcnemar_exact(
    *, reference_passed: np.ndarray, candidate_passed: np.ndarray
) -> float:
    """Return the two-sided exact McNemar p-value for two models scored on the same tasks.

    Only tasks that one model passes and the other fails carry information. Under the null
    hypothesis each such task is equally likely to favor either model.

    Args:
        reference_passed: Whether the reference model passed each task.
        candidate_passed: Whether the candidate model passed each task, in the same order.

    Returns:
        float: The p-value.
    """
    only_reference = int((reference_passed & ~candidate_passed).sum())
    only_candidate = int((~reference_passed & candidate_passed).sum())
    if only_reference + only_candidate == 0:
        return 1.0
    return float(binomtest(only_reference, only_reference + only_candidate, 0.5).pvalue)


def _baseline_of(per_task: pd.DataFrame, *, base_model: str) -> pd.DataFrame:
    """Return the rows of a base model's BF16 run."""
    return per_task[per_task["is_baseline"] & (per_task["base_model"] == base_model)]
