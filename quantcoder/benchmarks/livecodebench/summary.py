import numpy as np
import pandas as pd

from quantcoder.benchmarks.livecodebench.answers import FAILURE_TYPES
from quantcoder.model_variants import ModelVariant

# The k of each pass@k reported.
PASS_AT_KS = (1, 5)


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


def problem_scores(answers: pd.DataFrame) -> pd.DataFrame:
    """Return the pass@k of every variant on every problem.

    Args:
        answers: The sampled answers of every variant, with the variant's identity columns.

    Returns:
        pd.DataFrame: One row per variant and problem, with the identity columns, `question_id`,
            `num_samples`, `num_correct` and one `pass@k` column per k of `PASS_AT_KS`.
    """
    per_problem = (
        answers.groupby([*ModelVariant.IDENTITY_COLUMNS, "question_id"], dropna=False)
        .agg(num_samples=("passed", "size"), num_correct=("passed", "sum"))
        .reset_index()
    )
    for k in PASS_AT_KS:
        per_problem[f"pass@{k}"] = _pass_at_k(
            num_samples=per_problem["num_samples"].to_numpy(),
            num_correct=per_problem["num_correct"].to_numpy(),
            k=k,
        )
    return per_problem


def summarize(answers: pd.DataFrame) -> pd.DataFrame:
    """Summarize the sampled LiveCodeBench runs, one row per variant.

    Args:
        answers: The sampled answers of every variant, with the variant's identity columns.

    Returns:
        pd.DataFrame: For each variant, its identity, the mean pass@k over problems, the mean
            output tokens and characters per answer, and the share of answers of each failure type.
    """
    identity_columns = list(ModelVariant.IDENTITY_COLUMNS)
    scores = (
        problem_scores(answers)
        .groupby(identity_columns, dropna=False)[[f"pass@{k}" for k in PASS_AT_KS]]
        .mean()
        .add_prefix("lcb_")
        .reset_index()
    )
    per_answer = (
        answers.assign(
            lcb_output_tokens=answers["completion_tokens"].astype(float),
            lcb_output_chars=answers["output"].str.len().astype(float),
            **{
                f"lcb_share_{failure_type}": (
                    answers["failure_type"] == failure_type
                ).astype(float)
                for failure_type in FAILURE_TYPES
            },
        )
        .groupby(identity_columns, dropna=False)[
            [
                "lcb_output_tokens",
                "lcb_output_chars",
                *(f"lcb_share_{failure_type}" for failure_type in FAILURE_TYPES),
            ]
        ]
        .mean()
        .reset_index()
    )
    return scores.merge(per_answer, on=identity_columns)
