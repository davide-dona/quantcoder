import pandas as pd

from quantcoder import model_variants
from quantcoder.benchmarks import summaries
from quantcoder.benchmarks.livecodebench import outcomes, problem_results


def summarize_problems(
    problems: pd.DataFrame, *, bootstrap: summaries.Bootstrap
) -> pd.DataFrame:
    """Return each variant's LiveCodeBench metrics: means over problems on the sampled runs, and flips on the greedy runs.

    Args:
        problems: One row per variant, run and problem, with the identity columns, the
            `run_name` and the problem results.
        bootstrap: The settings of the intervals.

    Returns:
        pd.DataFrame: One row per variant, with the identity columns, the accuracy, which
            is the mean pass@1, the mean of every other pass@k, output tokens, output
            characters and share of each outcome, the interval and difference to BF16 of the
            accuracy and of every pass@k, and the share of problems that flip from BF16's
            greedy verdict in each direction. A variant with only one kind of run has nulls
            for the other's metrics.
    """
    sampled = summaries.summarize(
        problems[problems["run_name"] == "sampled"],
        unit_column="question_id",
        metrics=[
            summaries.Mean(column="pass@1", name="accuracy", compared=True),
            *(
                summaries.Mean(column=f"pass@{k}", compared=True)
                for k in problem_results.PASS_AT_KS
                if k != 1
            ),
            summaries.Mean("output_tokens"),
            summaries.Mean("output_chars"),
            *(
                summaries.Mean(f"share_outcome_{outcome}")
                for outcome in outcomes.OUTCOMES
            ),
        ],
        bootstrap=bootstrap,
    )
    # With one generation per problem, pass@1 is the problem's pass or fail verdict
    greedy = summaries.summarize(
        problems[problems["run_name"] == "greedy"],
        unit_column="question_id",
        metrics=[summaries.Flips("pass@1")],
        bootstrap=bootstrap,
    )
    return sampled.merge(
        greedy,
        on=list(model_variants.ModelVariant.IDENTITY_COLUMNS),
        how="outer",
        validate="one_to_one",
    )
