from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class Flips:
    """How a variant's answers changed against its baseline's on the same tasks."""

    num_tasks: int
    correct_to_incorrect: int
    incorrect_to_correct: int

    @property
    def rate(self) -> float:
        """The share of tasks whose verdict changed in either direction."""
        return (self.correct_to_incorrect + self.incorrect_to_correct) / self.num_tasks


def pass_at_k(*, num_samples: np.ndarray, num_correct: np.ndarray, k: int) -> np.ndarray:
    """Return the unbiased pass@k estimate of each problem.

    The estimate is 1 - C(n - c, k) / C(n, k), the chance that at least one of k answers
    drawn without replacement from the n sampled ones is correct.

    Args:
        num_samples: The number of sampled answers n of each problem.
        num_correct: The number of correct answers c of each problem.
        k: The number of answers drawn.

    Returns:
        np.ndarray: The estimate of each problem.
    """
    estimates = np.ones(len(num_samples))
    for index, (n, c) in enumerate(zip(num_samples, num_correct, strict=True)):
        if n - c >= k:
            estimates[index] = 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))
    return estimates


def count_flips(*, baseline_passed: pd.Series, variant_passed: pd.Series) -> Flips:
    """Count the tasks whose verdict differs between a variant and its baseline.

    Args:
        baseline_passed: Whether the baseline passed each task, indexed by task id.
        variant_passed: Whether the variant passed each task, indexed by task id.

    Returns:
        Flips: The counts over the tasks both were scored on.
    """
    baseline, variant = baseline_passed.align(variant_passed, join='inner')
    baseline = baseline.to_numpy(dtype=bool)
    variant = variant.to_numpy(dtype=bool)
    return Flips(
        num_tasks=len(baseline),
        correct_to_incorrect=int((baseline & ~variant).sum()),
        incorrect_to_correct=int((~baseline & variant).sum()),
    )
