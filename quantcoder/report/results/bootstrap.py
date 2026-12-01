import dataclasses

import numpy as np
import pandas as pd
from scipy import stats

from quantcoder import config_schemas


@dataclasses.dataclass(frozen=True, slots=True)
class _Interval:
    """The bounds of a confidence interval."""

    low: float
    high: float


def bootstrap_scores(
    per_task: pd.DataFrame,
    *,
    task_column: str,
    value_column: str,
    score_name: str,
    bootstrap: config_schemas.BootstrapConfig,
) -> pd.DataFrame:
    """Return each variant's bootstrap interval of its mean score, and each quantized variant's paired difference to its BF16 baseline.

    Every interval's resamples start from the same seed, so an interval depends only on its
    own data. The per-task differences are resampled with tasks as units, so the pairing
    between the two models is kept. A variant differs when the interval of its mean difference
    excludes zero.

    Args:
        per_task: One row per variant and task, with the variant's identity columns,
            `task_column` and `value_column`.
        task_column: The column that names the task.
        value_column: The per-task score, such as `pass@1`, or whether the task was solved.
        score_name: The name of the mean score in the returned columns, such as `resolved_rate`.
        bootstrap: The number of resamples, the interval's coverage and the seed.

    Returns:
        pd.DataFrame: One row per variant with `variant`, the bounds `<score_name>_low` and
            `<score_name>_high` of its mean score, the mean difference `difference` with the
            bounds `difference_low` and `difference_high` of its paired interval, and
            `differs`. The difference columns are over the tasks both the variant and its
            baseline were scored on, and null for a baseline or a variant whose baseline has
            no run yet.
    """
    baselines = per_task[per_task["is_baseline"]]
    rows = []
    for variant, frame in per_task.groupby("variant"):
        interval = _mean_interval(
            frame[value_column].to_numpy(dtype=float), bootstrap=bootstrap
        )
        row = {
            "variant": variant,
            f"{score_name}_low": interval.low,
            f"{score_name}_high": interval.high,
        }
        if not frame["is_baseline"].iloc[0]:
            row |= _paired_difference(
                frame,
                baseline=baselines[
                    baselines["base_model"] == frame["base_model"].iloc[0]
                ],
                task_column=task_column,
                value_column=value_column,
                bootstrap=bootstrap,
            )
        rows.append(row)
    return pd.DataFrame(
        rows,
        columns=[
            "variant",
            f"{score_name}_low",
            f"{score_name}_high",
            "difference",
            "difference_low",
            "difference_high",
            "differs",
        ],
    )


def _paired_difference(
    variant: pd.DataFrame,
    *,
    baseline: pd.DataFrame,
    task_column: str,
    value_column: str,
    bootstrap: config_schemas.BootstrapConfig,
) -> dict[str, float | bool]:
    """Return a variant's mean per-task difference to its baseline, with a paired bootstrap interval.

    Args:
        variant: The variant's rows, one per task.
        baseline: The baseline's rows, one per task, or none when it has no run yet.
        task_column: The column that names the task.
        value_column: The per-task score compared.
        bootstrap: The number of resamples, the interval's coverage and the seed.

    Returns:
        dict[str, float | bool]: `difference`, `difference_low`, `difference_high` and
            `differs`, or nothing when the two share no task.
    """
    variant_values, baseline_values = variant.set_index(task_column)[
        value_column
    ].align(baseline.set_index(task_column)[value_column], join="inner")
    if len(variant_values) == 0:
        return {}
    differences = variant_values.to_numpy().astype(
        float
    ) - baseline_values.to_numpy().astype(float)
    interval = _mean_interval(differences, bootstrap=bootstrap)
    return {
        "difference": float(differences.mean()),
        "difference_low": interval.low,
        "difference_high": interval.high,
        "differs": bool(interval.low > 0 or interval.high < 0),
    }


def _mean_interval(
    values: np.ndarray, *, bootstrap: config_schemas.BootstrapConfig
) -> _Interval:
    """Return the percentile bootstrap interval of the mean of `values`.

    Args:
        values: The values averaged, one per task.
        bootstrap: The number of resamples, the interval's coverage and the seed.

    Returns:
        _Interval: The interval. When every value is the same, which leaves scipy nothing to
            resample, it is that value at both ends.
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
