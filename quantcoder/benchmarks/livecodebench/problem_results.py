from typing import TYPE_CHECKING, Self

import numpy as np

from quantcoder import tables
from quantcoder.benchmarks.livecodebench import outcomes

# These modules import lcb_runner, which the environment of the report does not have
if TYPE_CHECKING:
    from quantcoder.benchmarks.livecodebench import generation, grading

# The k of each pass@k reported.
PASS_AT_KS = (1, 5, 10)


class ProblemResults(tables.Table):
    """One row per LiveCodeBench problem of one variant and setup."""

    FILE_NAME = "problem_results.jsonl"
    COLUMNS = {
        "question_id": "string",
        "num_generations": "int64",
        "num_passed": "int64",
        **{f"pass@{k}": "float64" for k in PASS_AT_KS},
        "output_tokens": "float64",  # mean over the problem's generations
        "output_chars": "float64",  # mean over the problem's generations
        **{f"share_outcome_{outcome}": "float64" for outcome in outcomes.OUTCOMES},
    }

    @classmethod
    def of(
        cls,
        *,
        generations: "generation.Generations",
        grades: "grading.GenerationGrades",
    ) -> Self:
        """Measure every problem from its generations and their grades.

        Args:
            generations: The generations of one variant and setup.
            grades: The grade of every generation.

        Returns:
            Self: One row per problem.
        """
        frame = generations.frame.merge(
            grades.frame,
            on=["question_id", "generation_index"],
            how="inner",
            validate="one_to_one",
        )
        frame = frame.assign(
            output_chars=frame["output"].str.len(),
            **{
                f"share_outcome_{outcome}": frame["outcome"] == outcome
                for outcome in outcomes.OUTCOMES
            },
        )
        problems = (
            frame.groupby("question_id")
            .agg(
                num_generations=("passed", "size"),
                num_passed=("passed", "sum"),
                output_tokens=("completion_tokens", "mean"),
                output_chars=("output_chars", "mean"),
                **{
                    f"share_outcome_{outcome}": (f"share_outcome_{outcome}", "mean")
                    for outcome in outcomes.OUTCOMES
                },
            )
            .reset_index()
        )
        for k in PASS_AT_KS:
            problems[f"pass@{k}"] = _pass_at_k(
                num_generations=problems["num_generations"].to_numpy(),
                num_passed=problems["num_passed"].to_numpy(),
                k=k,
            )
        return cls(problems)


def _pass_at_k(
    *, num_generations: np.ndarray, num_passed: np.ndarray, k: int
) -> np.ndarray:
    """Return the unbiased pass@k estimate of each problem.

    The estimate is 1 - C(n - c, k) / C(n, k), the chance that at least one of k generations
    drawn without replacement from the n generated ones passes.

    Args:
        num_generations: The number of generations n of each problem.
        num_passed: The number of passing generations c of each problem.
        k: The number of generations drawn.

    Returns:
        np.ndarray: The estimate of each problem, null when it has fewer than k generations.
    """
    estimates = np.ones(len(num_generations))
    for index, (n, c) in enumerate(zip(num_generations, num_passed, strict=True)):
        if n < k:
            estimates[index] = np.nan
        elif n - c >= k:
            estimates[index] = 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))
    return estimates
