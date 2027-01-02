import abc
import dataclasses

import numpy as np
import pandas as pd
from scipy import stats

from quantcoder import model_variants


@dataclasses.dataclass
class Bootstrap:
    """The settings of every bootstrap interval.

    Attributes:
        num_resamples: The number of resamples.
        confidence: The coverage of the interval, a share.
        seed: The seed every interval starts from, so each depends only on its own data.
    """

    num_resamples: int
    confidence: float
    seed: int


@dataclasses.dataclass
class VariantPair:
    """Two variants compared with each other, by name."""

    larger: str
    smaller: str


class Metric(abc.ABC):
    """A metric that summarizes a per-unit result, a unit being a problem or a task."""

    @property
    @abc.abstractmethod
    def summary_columns(self) -> list[str]:
        """The columns the metric adds to the summary, in order."""

    @abc.abstractmethod
    def summarize(
        self, units: pd.DataFrame, *, baseline: pd.DataFrame, bootstrap: Bootstrap
    ) -> dict[str, float]:
        """Summarize one variant.

        Args:
            units: The variant's rows, indexed by unit.
            baseline: The rows of its BF16 baseline, indexed by unit, or no row when the
                variant is a baseline or its baseline has no results yet.
            bootstrap: The settings of the intervals.

        Returns:
            dict[str, float]: The `summary_columns` that apply to the variant.
        """


@dataclasses.dataclass(frozen=True, slots=True)
class Mean(Metric):
    """The mean of a per-unit result over the units that have a value.

    Attributes:
        column: The per-unit column averaged.
        name: The metric's column, such as `accuracy` for the mean of `resolved`, or None to
            keep `column`.
        compared: Whether the summary adds the bootstrap interval of the mean in `<name>_low`
            and `<name>_high`, and the paired difference to the BF16 baseline in
            `<name>_difference`, `<name>_difference_low` and `<name>_difference_high`.
    """

    column: str
    name: str | None = None
    compared: bool = False

    @property
    def summary_columns(self) -> list[str]:
        """The columns the metric adds to the summary, in order."""
        name = self.name or self.column
        if not self.compared:
            return [name]
        return [*_interval_columns(name), *_interval_columns(f"{name}_difference")]

    def summarize(
        self, units: pd.DataFrame, *, baseline: pd.DataFrame, bootstrap: Bootstrap
    ) -> dict[str, float]:
        """Average the result, with its interval and difference to the baseline when it is compared.

        Args:
            units: The variant's rows, indexed by unit.
            baseline: The baseline's rows, indexed by unit.
            bootstrap: The settings of the intervals.

        Returns:
            dict[str, float]: The mean, and what `compared` adds.
        """
        name = self.name or self.column
        values = units[self.column].astype("float64").dropna()
        if not self.compared:
            return {name: values.mean()}
        return _mean_with_interval(
            values, name=name, bootstrap=bootstrap
        ) | _mean_with_interval(
            _paired_differences(units[self.column], reference=baseline[self.column]),
            name=f"{name}_difference",
            bootstrap=bootstrap,
        )


@dataclasses.dataclass(frozen=True, slots=True)
class Count(Metric):
    """The number of units for which a per-unit condition holds. A null unit is not counted.

    Attributes:
        column: The per-unit condition, true or false.
        name: The metric's column, such as `num_resolved` for the count of `resolved`.
    """

    column: str
    name: str

    @property
    def summary_columns(self) -> list[str]:
        """The column the metric adds to the summary."""
        return [self.name]

    def summarize(
        self, units: pd.DataFrame, *, baseline: pd.DataFrame, bootstrap: Bootstrap
    ) -> dict[str, float]:
        """Count the units.

        Args:
            units: The variant's rows, indexed by unit.
            baseline: Not used, as a count is not compared.
            bootstrap: Not used, as a count has no interval.

        Returns:
            dict[str, float]: The count.
        """
        return {self.name: units[self.column].sum()}


@dataclasses.dataclass(frozen=True, slots=True)
class Flips(Metric):
    """The share of units whose verdict flips from the BF16 baseline's, in each direction.

    A flip describes how a variant's answers moved and carries no interval: the paired
    difference of the accuracy already says whether the net change is real.

    Attributes:
        column: The per-unit verdict, 1 or true when the unit passes and 0 or false when it fails.
    """

    column: str

    @property
    def summary_columns(self) -> list[str]:
        """The share of units that only the baseline passes, then of those only the variant passes."""
        return ["flip_to_fail_rate", "flip_to_pass_rate"]

    def summarize(
        self, units: pd.DataFrame, *, baseline: pd.DataFrame, bootstrap: Bootstrap
    ) -> dict[str, float]:
        """Return the share of each direction, over the units both were judged on.

        Args:
            units: The variant's rows, indexed by unit.
            baseline: The baseline's rows, indexed by unit.
            bootstrap: Not used, as a flip rate has no interval.

        Returns:
            dict[str, float]: The two shares, null when the two share no judged unit.
        """
        # A verdict is 0 or 1, so a difference of -1 is a pass that became a fail
        differences = _paired_differences(
            units[self.column], reference=baseline[self.column]
        )
        if differences.empty:
            return {}
        return {
            "flip_to_fail_rate": (differences == -1).mean(),
            "flip_to_pass_rate": (differences == 1).mean(),
        }


def summarize(
    units: pd.DataFrame,
    *,
    unit_column: str,
    metrics: list[Metric],
    bootstrap: Bootstrap,
) -> pd.DataFrame:
    """Summarize each variant's per-unit results into one row of metrics.

    A bootstrap resamples the units. A difference to the baseline resamples the per-unit
    differences over the units both were scored on, so the pairing between the two models is kept.

    Args:
        units: One row per variant and unit, with the variant's identity columns,
            `unit_column` and every column the metrics read.
        unit_column: The column that names the unit, such as `instance_id`.
        metrics: The metrics of the summary.
        bootstrap: The settings of the intervals.

    Returns:
        pd.DataFrame: One row per variant, with the identity columns, then the
            `summary_columns` of every metric. The differences and flips are null for a
            baseline and for a variant whose baseline has no results yet.
    """
    identity_columns = model_variants.VariantIdentity.COLUMNS
    units = units.set_index(unit_column)
    rows = []
    for _, variant_units in units.groupby("variant"):
        row = variant_units.iloc[0][list(identity_columns)].to_dict()
        baseline = units[
            units["is_baseline"]
            & (units["base_model"] == row["base_model"])
            & (not row["is_baseline"])
        ]
        for metric in metrics:
            row |= metric.summarize(
                variant_units, baseline=baseline, bootstrap=bootstrap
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
    name: str,
    pairs: list[VariantPair],
    bootstrap: Bootstrap,
) -> pd.DataFrame:
    """Compare the two variants of each pair on a per-unit result, as the larger model minus the smaller.

    Args:
        units: One row per variant and unit, with `variant`, `unit_column` and `value_column`.
        unit_column: The column that names the unit, such as `instance_id`.
        value_column: The per-unit result compared, such as `resolved`.
        name: The column the difference is returned in.
        pairs: The variants compared.
        bootstrap: The settings of the intervals.

    Returns:
        pd.DataFrame: One row per pair, in order, with `larger`, `smaller`, `name`, and its
            interval in `<name>_low` and `<name>_high`. The difference is null when the two
            share no unit with a value.
    """
    units = units.set_index(unit_column)
    rows = []
    for pair in pairs:
        differences = _paired_differences(
            units.loc[units["variant"] == pair.larger, value_column],
            reference=units.loc[units["variant"] == pair.smaller, value_column],
        )
        rows.append(
            dataclasses.asdict(pair)
            | _mean_with_interval(differences, name=name, bootstrap=bootstrap)
        )
    return pd.DataFrame(rows, columns=["larger", "smaller", *_interval_columns(name)])


def _interval_columns(name: str) -> list[str]:
    """Return the columns of a value and of the bounds of its interval."""
    return [name, f"{name}_low", f"{name}_high"]


def _paired_differences(values: pd.Series, *, reference: pd.Series) -> pd.Series:
    """Subtract a reference variant's results from another variant's, unit by unit.

    Args:
        values: The variant's results, indexed by unit.
        reference: The results subtracted from them, indexed by unit.

    Returns:
        pd.Series: The differences, over the units where neither is null.
    """
    values, reference = values.astype("float64").align(
        reference.astype("float64"), join="inner"
    )
    return (values - reference).dropna()


def _mean_with_interval(
    values: pd.Series, *, name: str, bootstrap: Bootstrap
) -> dict[str, float]:
    """Return the mean of `values` and its percentile bootstrap interval.

    Args:
        values: The values averaged, one per unit, none of them null.
        name: The name of the mean.
        bootstrap: The settings of the interval.

    Returns:
        dict[str, float]: The mean and its bounds, keyed by `_interval_columns`, or nothing
            when there is no value.
    """
    if values.empty:
        return {}
    low = high = values.iloc[0]
    # When every value is the same, scipy has nothing to resample
    if values.nunique() > 1:
        low, high = stats.bootstrap(
            (values.to_numpy(),),
            np.mean,
            n_resamples=bootstrap.num_resamples,
            confidence_level=bootstrap.confidence,
            method="percentile",
            rng=np.random.default_rng(bootstrap.seed),
        ).confidence_interval
    return dict(zip(_interval_columns(name), (values.mean(), low, high), strict=True))
