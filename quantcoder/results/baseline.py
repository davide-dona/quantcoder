from collections.abc import Iterator

import numpy as np
import pandas as pd
from scipy import stats

from quantcoder.config import BootstrapConfig


def differences_to_baseline(
    per_task: pd.DataFrame,
    *,
    task_column: str,
    value_column: str,
    prefix: str,
    bootstrap: BootstrapConfig,
) -> pd.DataFrame:
    """Return each quantized variant's mean per-task difference to its base model's BF16, with a bootstrap interval.

    Tasks are resampled as units, so the pairing between the two models is kept. Each
    variant's resamples start from the same seed, so its interval depends only on its own data.

    Args:
        per_task: One row per variant and task, with the variant's identity columns, `task_column`
            and `value_column`.
        task_column: The column that names the task.
        value_column: The per-task score compared, such as `pass@1`, or whether the task was solved.
        prefix: The benchmark's prefix of the returned columns, such as `lcb`.
        bootstrap: The number of resamples, the interval's coverage and the seed.

    Returns:
        pd.DataFrame: One row per quantized variant with `variant`, `<prefix>_delta` and the
            interval's bounds `<prefix>_delta_low` and `<prefix>_delta_high`, over the tasks both
            the variant and its baseline were scored on.
    """
    rows = []
    for variant, variant_values, baseline_values in _paired_with_baseline(
        per_task, task_column=task_column, value_column=value_column
    ):
        differences = variant_values.astype(float) - baseline_values.astype(float)
        interval = stats.bootstrap(
            (differences,),
            np.mean,
            n_resamples=bootstrap.num_resamples,
            confidence_level=bootstrap.confidence,
            method="percentile",
            rng=np.random.default_rng(bootstrap.seed),
        ).confidence_interval
        rows.append(
            {
                "variant": variant,
                f"{prefix}_delta": differences.mean(),
                f"{prefix}_delta_low": interval.low,
                f"{prefix}_delta_high": interval.high,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "variant",
            f"{prefix}_delta",
            f"{prefix}_delta_low",
            f"{prefix}_delta_high",
        ],
    )


def flips_against_baseline(
    per_task: pd.DataFrame,
    *,
    task_column: str,
    passed_column: str,
    prefix: str,
    significance_level: float,
) -> pd.DataFrame:
    """Count, for each quantized variant, the tasks whose verdict differs from its base model's BF16 run.

    Args:
        per_task: One row per variant and task, with the variant's identity columns, `task_column`
            and `passed_column`.
        task_column: The column that names the task.
        passed_column: The column that says whether the task was solved.
        prefix: The benchmark's prefix of the returned columns, such as `lcb`.
        significance_level: The McNemar p-value under which the flips are significant.

    Returns:
        pd.DataFrame: One row per quantized variant with `variant`, over the tasks both were
            scored on: the flips from correct to incorrect (`<prefix>_flips_down`) and back
            (`<prefix>_flips_up`), their share of the tasks, the exact McNemar p-value, and
            whether it is significant.
    """
    rows = []
    for variant, variant_passed, baseline_passed in _paired_with_baseline(
        per_task, task_column=task_column, value_column=passed_column
    ):
        variant_passed = variant_passed.astype(bool)
        baseline_passed = baseline_passed.astype(bool)
        flips_down = int((baseline_passed & ~variant_passed).sum())
        flips_up = int((~baseline_passed & variant_passed).sum())
        p_value = mcnemar_exact(
            reference_passed=baseline_passed, candidate_passed=variant_passed
        )
        rows.append(
            {
                "variant": variant,
                f"{prefix}_flips_down": flips_down,
                f"{prefix}_flips_up": flips_up,
                f"{prefix}_flip_rate": (flips_down + flips_up) / len(baseline_passed),
                f"{prefix}_mcnemar_p": p_value,
                f"{prefix}_flips_significant": p_value < significance_level,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "variant",
            f"{prefix}_flips_down",
            f"{prefix}_flips_up",
            f"{prefix}_flip_rate",
            f"{prefix}_mcnemar_p",
            f"{prefix}_flips_significant",
        ],
    )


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
    return float(
        stats.binomtest(only_reference, only_reference + only_candidate, 0.5).pvalue
    )


def _paired_with_baseline(
    per_task: pd.DataFrame, *, task_column: str, value_column: str
) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Yield each quantized variant's name with its values and its BF16 baseline's, on the tasks both were scored on, in the same order.

    A variant whose baseline has no run yet is skipped, so its measures against the baseline stay null.
    """
    baselines = per_task[per_task["is_baseline"]]
    quantized = per_task[~per_task["is_baseline"]]
    for variant, frame in quantized.groupby("variant"):
        baseline = baselines[baselines["base_model"] == frame["base_model"].iloc[0]]
        variant_values, baseline_values = frame.set_index(task_column)[
            value_column
        ].align(baseline.set_index(task_column)[value_column], join="inner")
        if len(variant_values) > 0:
            yield variant, variant_values.to_numpy(), baseline_values.to_numpy()
