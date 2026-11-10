import numpy as np
from scipy.stats import binomtest


def bootstrap_mean_interval(
    values: np.ndarray, *, num_resamples: int, confidence: float, generator: np.random.Generator
) -> tuple[float, float]:
    """Return a percentile bootstrap interval for the mean of per-example values."""
    indices = generator.integers(0, len(values), size=(num_resamples, len(values)))
    return _percentile_interval(values[indices].mean(axis=1), confidence=confidence)


def bootstrap_ratio_interval(
    numerators: np.ndarray,
    denominators: np.ndarray,
    *,
    num_resamples: int,
    confidence: float,
    generator: np.random.Generator,
) -> tuple[float, float]:
    """Return a percentile bootstrap interval for sum(numerators) / sum(denominators).

    Each example contributes one numerator and one denominator, such as a summed loss
    and a token count, and examples are resampled as units.
    """
    indices = generator.integers(0, len(numerators), size=(num_resamples, len(numerators)))
    ratios = numerators[indices].sum(axis=1) / denominators[indices].sum(axis=1)
    return _percentile_interval(ratios, confidence=confidence)


def mcnemar_exact(*, reference_passed: np.ndarray, candidate_passed: np.ndarray) -> float:
    """Return the two-sided exact McNemar p-value for two models scored on the same tasks.

    Only tasks that one model passes and the other fails carry information. Under the
    null hypothesis each such task is equally likely to favor either model.
    """
    only_reference = int((reference_passed & ~candidate_passed).sum())
    only_candidate = int((~reference_passed & candidate_passed).sum())
    if only_reference + only_candidate == 0:
        return 1.0
    return float(binomtest(only_reference, only_reference + only_candidate, 0.5).pvalue)


def _percentile_interval(statistics: np.ndarray, *, confidence: float) -> tuple[float, float]:
    tail = (1 - confidence) / 2
    low, high = np.quantile(statistics, [tail, 1 - tail])
    return float(low), float(high)
