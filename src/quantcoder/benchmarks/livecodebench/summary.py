import numpy as np
import pandas as pd

from quantcoder.model_variants import ModelVariant

_IDENTITY_COLUMNS = list(ModelVariant.IDENTITY_COLUMNS)


def pass_at_k(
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


def problem_scores(generations: pd.DataFrame, *, ks: list[int]) -> pd.DataFrame:
    """Return the pass@k of every variant on every problem.

    Args:
        generations: The sampled answers of every variant, with the variant's identity columns.
        ks: The k of each pass@k.

    Returns:
        pd.DataFrame: One row per variant and problem, with the identity columns, `question_id`,
            `num_samples`, `num_correct` and one `pass@k` column per k.
    """
    per_problem = (
        generations.groupby([*_IDENTITY_COLUMNS, "question_id"], dropna=False)
        .agg(num_samples=("passed", "size"), num_correct=("passed", "sum"))
        .reset_index()
    )
    for k in ks:
        per_problem[f"pass@{k}"] = pass_at_k(
            num_samples=per_problem["num_samples"].to_numpy(),
            num_correct=per_problem["num_correct"].to_numpy(),
            k=k,
        )
    return per_problem


def summarize(generations: pd.DataFrame, *, ks: list[int]) -> pd.DataFrame:
    """Summarize the sampled LiveCodeBench runs, one row per variant.

    Args:
        generations: The sampled answers of every variant, with the variant's identity columns.
        ks: The k of each pass@k.

    Returns:
        pd.DataFrame: For each variant, the mean pass@k over problems, the mean output tokens and
            characters, and the share of each failure type.
    """
    scores = (
        problem_scores(generations, ks=ks)
        .groupby(_IDENTITY_COLUMNS, dropna=False)[[f"pass@{k}" for k in ks]]
        .mean()
        .reset_index()
    )
    answers = (
        generations.groupby(_IDENTITY_COLUMNS, dropna=False)
        .agg(
            mean_output_tokens=("completion_tokens", "mean"),
            mean_output_chars=("output", lambda s: s.str.len().mean()),
        )
        .reset_index()
    )
    failures = (
        pd.crosstab(
            [generations[column] for column in _IDENTITY_COLUMNS],
            generations["failure_type"],
            normalize="index",
            dropna=False,
        )
        .add_prefix("share_")
        .reset_index()
    )
    return scores.merge(answers, on=_IDENTITY_COLUMNS).merge(
        failures, on=_IDENTITY_COLUMNS
    )
