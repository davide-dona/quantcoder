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
        name: The metric's column, such as `accuracy` for the mean of `resolved`, or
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
class Count:
    """A metric that is the number of units for which a per-unit condition holds.

    Attributes:
        column: The per-unit condition, true or false, or a per-unit label when `category`
            is set. A null unit is not counted.
        name: The metric's column, such as `num_resolved` for the count of `resolved`.
        category: The label counted, or None when `column` is already a condition.
    """

    column: str
    name: str
    category: str | None = None

    @property
    def summary_columns(self) -> list[str]:
        """The column this metric adds to the summary."""
        return [self.name]


@dataclasses.dataclass(frozen=True, slots=True)
class Flips:
    """Metrics that are the share of units whose verdict flips from the BF16 baseline's, in each direction.

    A flip describes how a variant's answers moved and carries no interval: the paired
    difference of the score already says whether the net change is real.

    Attributes:
        column: The per-unit verdict, 1 or true when the unit passes and 0 or false when it
            fails. A unit null in the variant or its baseline is left out.
    """

    column: str

    @property
    def summary_columns(self) -> list[str]:
        """The columns these metrics add to the summary: the share of units that pass under the baseline and fail under the variant, then the reverse."""
        return ["flip_to_fail_rate", "flip_to_pass_rate"]


@dataclasses.dataclass(frozen=True, slots=True)
class _Interval:
    """The bounds of a confidence interval."""

    low: float
    high: float


@dataclasses.dataclass(frozen=True, slots=True)
class _Difference:
    """The mean per-unit difference between two variants and its confidence interval."""

    value: float
    interval: _Interval


@dataclasses.dataclass(frozen=True, slots=True)
class _PairedValues:
    """A per-unit measure of a variant and of its baseline, over the units both have a value for, in the same unit order."""

    variant: np.ndarray
    baseline: np.ndarray


def summarize(
    units: pd.DataFrame,
    *,
    unit_column: str,
    metrics: list[Mean | Shares | Count | Flips],
    bootstrap: config_schemas.BootstrapConfig,
) -> pd.DataFrame:
    """Summarize each variant's per-unit measures into one row of metrics.

    Each compared mean's bootstrap resamples the units, problems or tasks, and every interval
    starts from the same seed, so it depends only on its own data. A difference to the
    baseline resamples the per-unit differences over the units both were scored on, so the
    pairing between the two models is kept. Flips compare the same pairs of units.

    Args:
        units: One row per variant and unit, with the variant's identity columns,
            `unit_column` and every column the metrics read.
        unit_column: The column that names the unit, such as `instance_id`.
        metrics: The metrics of the summary.
        bootstrap: The number of resamples, the interval's coverage and the seed.

    Returns:
        pd.DataFrame: One row per variant, with the identity columns, then the
            `summary_columns` of every metric. The differences and flips are null for a
            baseline and for a variant whose baseline has no results yet.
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
            if isinstance(metric, Shares):
                row |= _shares(frame, metric=metric)
            elif isinstance(metric, Count):
                values = frame[metric.column]
                if metric.category is not None:
                    values = values == metric.category
                row[metric.name] = values.sum()
            elif isinstance(metric, Flips):
                row |= _flips(
                    frame, metric=metric, baseline=baseline, unit_column=unit_column
                )
            else:
                row |= _mean(
                    frame,
                    metric=metric,
                    baseline=baseline,
                    unit_column=unit_column,
                    bootstrap=bootstrap,
                )
        rows.append(row)
    summary_columns = [
        column for metric in metrics for column in metric.summary_columns
    ]
    return pd.DataFrame(rows, columns=[*identity_columns, *summary_columns]).astype(
        identity_columns | dict.fromkeys(summary_columns, "float64")
    )


def compare_pairs(
    units: pd.DataFrame,
    *,
    unit_column: str,
    value_column: str,
    pairs: list[config_schemas.VariantPairConfig],
    bootstrap: config_schemas.BootstrapConfig,
) -> pd.DataFrame:
    """Compare the two variants of each pair on a per-unit measure, as the larger model minus the smaller.

    The difference resamples the per-unit differences over the units both were scored on, so
    the pairing between the two models is kept, as for a difference to the BF16 baseline.

    Args:
        units: One row per variant and unit, with `variant`, `unit_column` and
            `value_column`.
        unit_column: The column that names the unit, such as `instance_id`.
        value_column: The per-unit measure compared, such as `resolved`.
        pairs: The variants compared, by name.
        bootstrap: The number of resamples, the interval's coverage and the seed.

    Returns:
        pd.DataFrame: One row per pair, in order, with `larger`, `smaller`, `difference`,
            `difference_low` and `difference_high`. The difference is null when either
            variant has no results yet or the two share no unit with a value.
    """
    rows = []
    for pair in pairs:
        row = {"larger": pair.larger, "smaller": pair.smaller}
        difference = _paired_difference(
            units[units["variant"] == pair.larger],
            baseline=units[units["variant"] == pair.smaller],
            unit_column=unit_column,
            value_column=value_column,
            bootstrap=bootstrap,
        )
        if difference is not None:
            row |= {
                "difference": difference.value,
                "difference_low": difference.interval.low,
                "difference_high": difference.interval.high,
            }
        rows.append(row)
    columns = ["difference", "difference_low", "difference_high"]
    return pd.DataFrame(rows, columns=["larger", "smaller", *columns]).astype(
        {"larger": "string", "smaller": "string"} | dict.fromkeys(columns, "float64")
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


def _flips(
    units: pd.DataFrame,
    *,
    metric: Flips,
    baseline: pd.DataFrame | None,
    unit_column: str,
) -> dict[str, float]:
    """Return the share of a variant's units whose verdict flips from its baseline's, in each direction.

    Args:
        units: The variant's rows, one per unit.
        metric: The verdict compared.
        baseline: The baseline's rows, one per unit, or None when the variant is a baseline.
        unit_column: The column that names the unit.

    Returns:
        dict[str, float]: The share of each direction, keyed by its summary column, over the
            units both were judged on, or nothing when the variant is a baseline or the two
            share no judged unit.

    Raises:
        ValueError: If a verdict is neither a pass nor a fail.
    """
    if baseline is None:
        return {}
    paired = _paired_values(
        units, baseline=baseline, unit_column=unit_column, value_column=metric.column
    )
    if len(paired.variant) == 0:
        return {}
    for values in (paired.variant, paired.baseline):
        if not np.isin(values, [0.0, 1.0]).all():
            raise ValueError(
                f"{metric.column} has values other than pass and fail, so it has no flips"
            )
    to_fail_rate, to_pass_rate = metric.summary_columns
    return {
        to_fail_rate: float(np.mean((paired.baseline == 1) & (paired.variant == 0))),
        to_pass_rate: float(np.mean((paired.baseline == 0) & (paired.variant == 1))),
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
        difference = _paired_difference(
            units,
            baseline=baseline,
            unit_column=unit_column,
            value_column=metric.column,
            bootstrap=bootstrap,
        )
        if difference is not None:
            summary |= {
                f"{name}_difference": difference.value,
                f"{name}_difference_low": difference.interval.low,
                f"{name}_difference_high": difference.interval.high,
            }
    return summary


def _paired_difference(
    variant: pd.DataFrame,
    *,
    baseline: pd.DataFrame,
    unit_column: str,
    value_column: str,
    bootstrap: config_schemas.BootstrapConfig,
) -> _Difference | None:
    """Return a variant's mean per-unit difference to another variant, with a paired bootstrap interval.

    Args:
        variant: The variant's rows, one per unit.
        baseline: The rows of the variant subtracted, one per unit, or none when it has no
            results yet.
        unit_column: The column that names the unit.
        value_column: The per-unit measure compared.
        bootstrap: The number of resamples, the interval's coverage and the seed.

    Returns:
        _Difference | None: The difference and its interval, or None when the two share no
            unit with a value.
    """
    paired = _paired_values(
        variant, baseline=baseline, unit_column=unit_column, value_column=value_column
    )
    if len(paired.variant) == 0:
        return None
    differences = paired.variant - paired.baseline
    return _Difference(
        value=float(differences.mean()),
        interval=_mean_interval(differences, bootstrap=bootstrap),
    )


def _paired_values(
    variant: pd.DataFrame,
    *,
    baseline: pd.DataFrame,
    unit_column: str,
    value_column: str,
) -> _PairedValues:
    """Pair a variant's per-unit measure with its baseline's, unit by unit.

    Args:
        variant: The variant's rows, one per unit.
        baseline: The baseline's rows, one per unit, or none when it has no results yet.
        unit_column: The column that names the unit.
        value_column: The per-unit measure paired.

    Returns:
        _PairedValues: The two measures as floats, over the units where neither is null.
    """
    variant_values, baseline_values = (
        variant.set_index(unit_column)[value_column]
        .astype("float64")
        .align(
            baseline.set_index(unit_column)[value_column].astype("float64"),
            join="inner",
        )
    )
    both = variant_values.notna() & baseline_values.notna()
    return _PairedValues(
        variant=variant_values[both].to_numpy(),
        baseline=baseline_values[both].to_numpy(),
    )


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
