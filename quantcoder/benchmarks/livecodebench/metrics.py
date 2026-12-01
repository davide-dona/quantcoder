from typing import Self

import numpy as np

from quantcoder import tables
from quantcoder.benchmarks.livecodebench import answers as livecodebench_answers

# The k of each pass@k reported.
PASS_AT_KS = (1, 5)


class ProblemScores(tables.ParquetTable):
    """The pass@k of one run on each problem."""

    FILE_NAME = "problem_scores.parquet"
    COLUMNS = {
        "question_id": "string",
        "num_samples": "int64",
        "num_correct": "int64",
        **{f"pass@{k}": "float64" for k in PASS_AT_KS},
    }

    @classmethod
    def of(cls, answers: livecodebench_answers.Answers) -> Self:
        """Score every problem from its tested answers.

        Args:
            answers: The tested answers of one run.

        Returns:
            Self: One row per problem.
        """
        per_problem = (
            answers.frame.groupby("question_id")
            .agg(num_samples=("passed", "size"), num_correct=("passed", "sum"))
            .reset_index()
        )
        for k in PASS_AT_KS:
            per_problem[f"pass@{k}"] = _pass_at_k(
                num_samples=per_problem["num_samples"].to_numpy(),
                num_correct=per_problem["num_correct"].to_numpy(),
                k=k,
            )
        return cls(per_problem)


class LiveCodeBenchMetrics(tables.JsonRowTable):
    """The metrics of one run. Shares are fractions."""

    FILE_NAME = "metrics.json"
    COLUMNS = {
        **{f"pass@{k}": "float64" for k in PASS_AT_KS},  # means over problems
        "output_tokens": "float64",  # means over answers
        "output_chars": "float64",
        **{
            f"share_{failure_type}": "float64"
            for failure_type in livecodebench_answers.FAILURE_TYPES
        },
    }

    @classmethod
    def of(
        cls, *, answers: livecodebench_answers.Answers, problem_scores: ProblemScores
    ) -> Self:
        """Summarize one run.

        Args:
            answers: The tested answers of the run.
            problem_scores: The pass@k of the run on each problem.

        Returns:
            Self: The mean pass@k over problems, the mean output tokens and characters per
                answer, and the share of answers of each failure type.
        """
        answer_frame = answers.frame
        return cls.from_rows(
            [
                {
                    **{
                        f"pass@{k}": problem_scores.frame[f"pass@{k}"].mean()
                        for k in PASS_AT_KS
                    },
                    "output_tokens": answer_frame["completion_tokens"].mean(),
                    "output_chars": answer_frame["output"].str.len().mean(),
                    **{
                        f"share_{failure_type}": (
                            answer_frame["failure_type"] == failure_type
                        ).mean()
                        for failure_type in livecodebench_answers.FAILURE_TYPES
                    },
                }
            ]
        )


def _pass_at_k(
    *, num_samples: np.ndarray, num_correct: np.ndarray, k: int
) -> np.ndarray:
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
