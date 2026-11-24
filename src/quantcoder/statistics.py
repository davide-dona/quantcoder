import numpy as np
from scipy.stats import binomtest


def paired_bootstrap_interval(
    differences: np.ndarray, *, num_resamples: int, confidence: float, generator: np.random.Generator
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
    indices = generator.integers(0, len(differences), size=(num_resamples, len(differences)))
    tail = (1 - confidence) / 2
    low, high = np.quantile(differences[indices].mean(axis=1), [tail, 1 - tail])
    return float(low), float(high)


def mcnemar_exact(*, reference_passed: np.ndarray, candidate_passed: np.ndarray) -> float:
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
