from typing import Self

import numpy as np

from quantcoder import tables
from quantcoder.benchmarks.livecodebench import response_grades
from quantcoder.benchmarks.livecodebench import responses as livecodebench_responses

# The k of each pass@k reported.
PASS_AT_KS = (1, 5, 10)


class ProblemMeasures(tables.Table):
    """One row per LiveCodeBench problem of one run: its pass@k and how its responses look and fail.

    Every measure is of the problem's own responses, so a mean over problems weighs every
    problem alike. Shares are fractions. A response without an outcome counts in no outcome
    share, so the shares of its problem sum to less than one.
    """

    FILE_NAME = "problem_measures.jsonl"
    COLUMNS = {
        "question_id": "string",
        "num_responses": "int64",
        "num_passed": "int64",
        **{f"pass@{k}": "float64" for k in PASS_AT_KS},
        "output_tokens": "float64",  # mean over the problem's responses
        "output_chars": "float64",  # mean over the problem's responses
        **{
            f"share_outcome_{outcome}": "float64"
            for outcome in response_grades.OUTCOMES
        },
    }

    @classmethod
    def of(
        cls,
        *,
        responses: livecodebench_responses.Responses,
        grades: response_grades.ResponseGrades,
    ) -> Self:
        """Measure every problem from its responses and their grades.

        Args:
            responses: The responses of one run.
            grades: The grade of every response.

        Returns:
            Self: One row per problem.
        """
        frame = responses.frame.merge(
            grades.frame,
            on=["question_id", "response_index"],
            how="inner",
            validate="one_to_one",
        )
        frame = frame.assign(
            output_chars=frame["output"].str.len(),
            **{
                f"share_outcome_{outcome}": frame["outcome"] == outcome
                for outcome in response_grades.OUTCOMES
            },
        )
        problems = (
            frame.groupby("question_id")
            .agg(
                num_responses=("passed", "size"),
                num_passed=("passed", "sum"),
                output_tokens=("completion_tokens", "mean"),
                output_chars=("output_chars", "mean"),
                **{
                    f"share_outcome_{outcome}": (f"share_outcome_{outcome}", "mean")
                    for outcome in response_grades.OUTCOMES
                },
            )
            .reset_index()
        )
        for k in PASS_AT_KS:
            problems[f"pass@{k}"] = _pass_at_k(
                num_responses=problems["num_responses"].to_numpy(),
                num_passed=problems["num_passed"].to_numpy(),
                k=k,
            )
        return cls(problems)


def _pass_at_k(
    *, num_responses: np.ndarray, num_passed: np.ndarray, k: int
) -> np.ndarray:
    """Return the unbiased pass@k estimate of each problem.

    The estimate is 1 - C(n - c, k) / C(n, k), the chance that at least one of k responses
    drawn without replacement from the n generated ones passes.

    Args:
        num_responses: The number of responses n of each problem.
        num_passed: The number of passing responses c of each problem.
        k: The number of responses drawn.

    Returns:
        np.ndarray: The estimate of each problem, null when it has fewer than k responses.
    """
    estimates = np.ones(len(num_responses))
    for index, (n, c) in enumerate(zip(num_responses, num_passed, strict=True)):
        if n < k:
            estimates[index] = np.nan
        elif n - c >= k:
            estimates[index] = 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))
    return estimates
