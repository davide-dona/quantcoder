import dataclasses

import numpy as np
import pandas as pd
from scipy import stats


@dataclasses.dataclass(frozen=True, slots=True)
class Estimate:
    """A mean with the bounds of its bootstrap interval, all NaN when there was nothing to average."""

    value: float
    low: float
    high: float


@dataclasses.dataclass
class Bootstrap:
    """Estimates means with percentile bootstrap intervals, which resample the units.

    Attributes:
        num_resamples: The number of resamples.
        confidence: The coverage of the interval, a share.
        seed: The seed every interval starts from, so each depends only on its own data.
    """

    num_resamples: int
    confidence: float
    seed: int

    def mean(self, values: pd.Series) -> Estimate:
        """Estimate a mean.

        Args:
            values: The values averaged, one per unit, such as a problem or a task. Nulls are
                left out.

        Returns:
            Estimate: The estimate.
        """
        values = values.astype("float64").dropna()
        low, high = values.min(), values.max()
        # When every value is the same, scipy has nothing to resample
        if values.nunique() > 1:
            low, high = stats.bootstrap(
                (values.to_numpy(),),
                np.mean,
                n_resamples=self.num_resamples,
                confidence_level=self.confidence,
                method="percentile",
                rng=np.random.default_rng(self.seed),
            ).confidence_interval
        return Estimate(value=values.mean(), low=low, high=high)

    def mean_difference(self, values: pd.Series, *, reference: pd.Series) -> Estimate:
        """Estimate the mean difference between two variants, paired over the units both have a value for.

        Args:
            values: The variant's results, indexed by unit.
            reference: The results subtracted from them, indexed by unit.

        Returns:
            Estimate: The estimate.
        """
        return self.mean(_paired_differences(values, reference=reference))


@dataclasses.dataclass(frozen=True, slots=True)
class Flips:
    """The share of units whose verdict flips from a reference's, in each direction.

    Flips describe how a variant's answers moved and carry no interval: the paired difference
    of the accuracy already says whether the net change is real.

    Attributes:
        to_fail: The share of units that only the reference passes.
        to_pass: The share of units that only the variant passes.
    """

    to_fail: float
    to_pass: float

    @classmethod
    def of_verdicts(cls, verdicts: pd.Series, *, reference: pd.Series) -> "Flips":
        """Measure the flips over the units both were judged on.

        Args:
            verdicts: The variant's verdicts, 1 or true for a pass, indexed by unit.
            reference: The verdicts they are compared with, indexed by unit.

        Returns:
            Flips: The two shares.
        """
        # A verdict is 0 or 1, so a difference of -1 is a pass that became a fail
        differences = _paired_differences(verdicts, reference=reference)
        return cls(
            to_fail=(differences == -1).mean(), to_pass=(differences == 1).mean()
        )


def _paired_differences(values: pd.Series, *, reference: pd.Series) -> pd.Series:
    """Subtract a reference variant's results from another variant's, over the units where neither is null."""
    values, reference = values.astype("float64").align(
        reference.astype("float64"), join="inner"
    )
    return (values - reference).dropna()
