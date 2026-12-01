from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from quantcoder.config import BootstrapConfig


@dataclass(frozen=True, slots=True)
class _Interval:
    """The bounds of a confidence interval."""

    low: float
    high: float


def score_intervals(
    per_task: pd.DataFrame,
    *,
    value_column: str,
    score_name: str,
    bootstrap: BootstrapConfig,
) -> pd.DataFrame:
    """Return a bootstrap interval of each variant's mean score over tasks.

    Each variant's resamples start from the same seed, so its interval depends only on its own data.

    Args:
        per_task: One row per variant and task, with `variant` and `value_column`.
        value_column: The per-task score averaged, such as `pass@1`, or whether the task was solved.
        score_name: The name of the score in the returned columns, such as `lcb_pass@1`.
        bootstrap: The number of resamples, the interval's coverage and the seed.

    Returns:
        pd.DataFrame: One row per variant with `variant` and the interval's bounds
            `<score_name>_low` and `<score_name>_high`.
    """
    rows = []
    for variant, frame in per_task.groupby("variant"):
        interval = _mean_interval(
            frame[value_column].to_numpy(dtype=float), bootstrap=bootstrap
        )
        rows.append(
            {
                "variant": variant,
                f"{score_name}_low": interval.low,
                f"{score_name}_high": interval.high,
            }
        )
    return pd.DataFrame(
        rows, columns=["variant", f"{score_name}_low", f"{score_name}_high"]
    )


def differences_from_baseline(
    per_task: pd.DataFrame,
    *,
    task_column: str,
    value_column: str,
    prefix: str,
    bootstrap: BootstrapConfig,
) -> pd.DataFrame:
    """Return each quantized variant's mean per-task difference to its base model's BF16, with a paired bootstrap interval.

    The per-task differences are resampled with tasks as units, so the pairing between the two
    models is kept. A variant differs when the interval of its mean difference excludes zero.

    Args:
        per_task: One row per variant and task, with the variant's identity columns, `task_column`
            and `value_column`.
        task_column: The column that names the task.
        value_column: The per-task score compared, such as `pass@1`, or whether the task was solved.
        prefix: The benchmark's prefix of the returned columns, such as `lcb`.
        bootstrap: The number of resamples, the interval's coverage and the seed.

    Returns:
        pd.DataFrame: One row per quantized variant with `variant`, the mean difference
            `<prefix>_difference`, its interval's bounds `<prefix>_difference_low` and
            `<prefix>_difference_high`, and `<prefix>_differs`, over the tasks both the variant
            and its baseline were scored on.
    """
    rows = []
    for variant, variant_values, baseline_values in _paired_with_baseline(
        per_task, task_column=task_column, value_column=value_column
    ):
        differences = variant_values.astype(float) - baseline_values.astype(float)
        interval = _mean_interval(differences, bootstrap=bootstrap)
        rows.append(
            {
                "variant": variant,
                f"{prefix}_difference": float(differences.mean()),
                f"{prefix}_difference_low": interval.low,
                f"{prefix}_difference_high": interval.high,
                f"{prefix}_differs": bool(interval.low > 0 or interval.high < 0),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "variant",
            f"{prefix}_difference",
            f"{prefix}_difference_low",
            f"{prefix}_difference_high",
            f"{prefix}_differs",
        ],
    )


def _mean_interval(values: np.ndarray, *, bootstrap: BootstrapConfig) -> _Interval:
    """Return the percentile bootstrap interval of the mean of `values`.

    When every value is the same, which leaves scipy nothing to resample, the interval is that
    value at both ends.
    """
    if np.all(values == values[0]):
        return _Interval(low=float(values[0]), high=float(values[0]))
    interval = stats.bootstrap(
        (values,),
        np.mean,
        n_resamples=bootstrap.num_resamples,
        confidence_level=bootstrap.confidence,
        method="percentile",
        rng=np.random.default_rng(bootstrap.seed),
    ).confidence_interval
    return _Interval(low=float(interval.low), high=float(interval.high))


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
