import dataclasses

import numpy as np
import pandas as pd
from scipy import stats

from quantcoder import config_schemas, model_variants


@dataclasses.dataclass(frozen=True, slots=True)
class Mean:
    """A metric that is the mean of a per-unit measure over the units that have a value.

    Attributes:
        column: The per-unit column averaged. A null unit is left out of the mean.
        name: The metric's column, such as `resolved_rate` for the mean of `resolved`, or
            None to keep `column`.
        compared: Whether the summary adds the bootstrap interval of the mean in
            `<name>_low` and `<name>_high`, and the paired difference to the BF16 baseline in
            `<name>_difference`, `<name>_difference_low` and `<name>_difference_high`.
    """

    column: str
    name: str | None = None
    compared: bool = False

    @property
    def summary_columns(self) -> list[str]:
        """The columns this metric adds to the summary, in order."""
        name = self.name or self.column
        if not self.compared:
            return [name]
        return [
            name,
            f"{name}_low",
            f"{name}_high",
            f"{name}_difference",
            f"{name}_difference_low",
            f"{name}_difference_high",
        ]


@dataclasses.dataclass(frozen=True, slots=True)
class Shares:
    """Metrics that are the share of each category of a per-unit label, over the units that have one.

    Attributes:
        column: The per-unit column whose value is one of `categories`. A null unit is left
            out of every share.
        categories: Every value the column takes.
    """

    column: str
    categories: tuple[str, ...]

    @property
    def summary_columns(self) -> list[str]:
        """The columns these metrics add to the summary, `share_<column>_<category>` in order."""
        return [f"share_{self.column}_{category}" for category in self.categories]


@dataclasses.dataclass(frozen=True, slots=True)
class _Interval:
    """The bounds of a confidence interval."""

    low: float
    high: float


def summarize(
    units: pd.DataFrame,
    *,
    unit_column: str,
    metrics: list[Mean | Shares],
    bootstrap: config_schemas.BootstrapConfig,
) -> pd.DataFrame:
    """Summarize each variant's per-unit measures into one row of metrics.

    Each compared mean's bootstrap resamples the units, problems or tasks, and every interval
    starts from the same seed, so it depends only on its own data. A difference to the
    baseline resamples the per-unit differences over the units both were scored on, so the
    pairing between the two models is kept.

    Args:
        units: One row per variant and unit, with the variant's identity columns,
            `unit_column` and every column the metrics read.
        unit_column: The column that names the unit, such as `instance_id`.
        metrics: The metrics of the summary.
        bootstrap: The number of resamples, the interval's coverage and the seed.

    Returns:
        pd.DataFrame: One row per variant, with the identity columns, then the
            `summary_columns` of every metric. The differences are null for a baseline
            and for a variant whose baseline has no results yet.
    """
    identity_columns = model_variants.ModelVariant.IDENTITY_COLUMNS
    baselines = units[units["is_baseline"]]
    rows = []
    for _, frame in units.groupby("variant"):
        row = frame.iloc[0][list(identity_columns)].to_dict()
        baseline = (
            None
            if row["is_baseline"]
            else baselines[baselines["base_model"] == row["base_model"]]
        )
        for metric in metrics:
            row |= (
                _shares(frame, metric=metric)
                if isinstance(metric, Shares)
                else _mean(
                    frame,
                    metric=metric,
                    baseline=baseline,
                    unit_column=unit_column,
                    bootstrap=bootstrap,
                )
            )
        rows.append(row)
    summary_columns = [
        column for metric in metrics for column in metric.summary_columns
    ]
    return pd.DataFrame(rows, columns=[*identity_columns, *summary_columns]).astype(
        identity_columns | dict.fromkeys(summary_columns, "float64")
    )


def _shares(units: pd.DataFrame, *, metric: Shares) -> dict[str, float]:
    """Return the share of each category of a variant's per-unit label.

    Args:
        units: The variant's rows, one per unit.
        metric: The label and its categories.

    Returns:
        dict[str, float]: The share of each category, keyed by its summary column.
    """
    labels = units[metric.column].dropna()
    return {
        column: (labels == category).mean()
        for column, category in zip(
            metric.summary_columns, metric.categories, strict=True
        )
    }


def _mean(
    units: pd.DataFrame,
    *,
    metric: Mean,
    baseline: pd.DataFrame | None,
    unit_column: str,
    bootstrap: config_schemas.BootstrapConfig,
) -> dict[str, float]:
    """Return the mean of a variant's per-unit measure, with its interval and difference to the baseline when it is compared.

    Args:
        units: The variant's rows, one per unit.
        metric: The mean computed.
        baseline: The baseline's rows, one per unit, or None when the variant is a baseline.
        unit_column: The column that names the unit.
        bootstrap: The number of resamples, the interval's coverage and the seed.

    Returns:
        dict[str, float]: The metric's summary columns that apply to the variant.
    """
    values = units[metric.column].astype("float64").dropna().to_numpy()
    name, *_ = metric.summary_columns
    summary = {name: values.mean() if len(values) else np.nan}
    if not metric.compared:
        return summary
    interval = _mean_interval(values, bootstrap=bootstrap)
    summary |= {f"{name}_low": interval.low, f"{name}_high": interval.high}
    if baseline is not None:
        summary |= _paired_difference(
            units,
            baseline=baseline,
            unit_column=unit_column,
            value_column=metric.column,
            name=name,
            bootstrap=bootstrap,
        )
    return summary


def _paired_difference(
    variant: pd.DataFrame,
    *,
    baseline: pd.DataFrame,
    unit_column: str,
    value_column: str,
    name: str,
    bootstrap: config_schemas.BootstrapConfig,
) -> dict[str, float]:
    """Return a variant's mean per-unit difference to its baseline, with a paired bootstrap interval.

    Args:
        variant: The variant's rows, one per unit.
        baseline: The baseline's rows, one per unit, or none when it has no results yet.
        unit_column: The column that names the unit.
        value_column: The per-unit measure compared.
        name: The summary's name of the mean compared, which prefixes the returned keys.
        bootstrap: The number of resamples, the interval's coverage and the seed.

    Returns:
        dict[str, float]: `<name>_difference`, `<name>_difference_low` and
            `<name>_difference_high`, or nothing when the two share no unit with a value.
    """
    variant_values, baseline_values = (
        variant.set_index(unit_column)[value_column]
        .astype("float64")
        .align(
            baseline.set_index(unit_column)[value_column].astype("float64"),
            join="inner",
        )
    )
    differences = (variant_values - baseline_values).dropna().to_numpy()
    if len(differences) == 0:
        return {}
    interval = _mean_interval(differences, bootstrap=bootstrap)
    return {
        f"{name}_difference": float(differences.mean()),
        f"{name}_difference_low": interval.low,
        f"{name}_difference_high": interval.high,
    }


def _mean_interval(
    values: np.ndarray, *, bootstrap: config_schemas.BootstrapConfig
) -> _Interval:
    """Return the percentile bootstrap interval of the mean of `values`.

    Args:
        values: The values averaged, one per unit.
        bootstrap: The number of resamples, the interval's coverage and the seed.

    Returns:
        _Interval: The interval. When every value is the same, which leaves scipy nothing to
            resample, it is that value at both ends, and when there is no value it is null.
    """
    if len(values) == 0:
        return _Interval(low=np.nan, high=np.nan)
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
