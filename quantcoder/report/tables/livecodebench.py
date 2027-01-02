import functools
import pathlib

from quantcoder.benchmarks.livecodebench import problem_results
from quantcoder.report import names, results, statistics
from quantcoder.report.tables import latex, variants_table


def write_scores_table(
    variant_results: list[results.VariantResults],
    *,
    bootstrap: statistics.Bootstrap,
    path: pathlib.Path,
) -> None:
    """Write the LiveCodeBench pass@k and output length of the sampled setup, and the accuracy and flips from BF16 of the greedy one.

    Args:
        variant_results: The variants of the rows.
        bootstrap: Estimates the intervals.
        path: The `.tex` file written.
    """
    variants_table.write_variants_table(
        variant_results,
        cells=functools.partial(_score_cells, bootstrap=bootstrap),
        path=path,
    )


def write_outcomes_table(
    variant_results: list[results.VariantResults], *, path: pathlib.Path
) -> None:
    """Write the share of the sampled LiveCodeBench generations that pass, and of each error.

    Args:
        variant_results: The variants of the rows.
        path: The `.tex` file written.
    """
    variants_table.write_variants_table(
        variant_results, cells=_outcome_cells, path=path
    )


def _score_cells(
    result: results.VariantResults, *, bootstrap: statistics.Bootstrap
) -> dict[latex.Header, str]:
    """Write the pass@k, greedy accuracy, flips and output length of one variant."""
    return {
        **{
            latex.Header(name=f"pass@{k}", group="Sampled (\\%)"): latex.percent(
                bootstrap.mean(result.sampled_problems[f"pass@{k}"])
            )
            for k in problem_results.PASS_AT_KS
        },
        latex.Header(name="pass@1", group="Greedy (\\%)"): latex.percent(
            result.greedy_problems["pass@1"].mean()
        ),
        # With one greedy generation per problem, pass@1 is the problem's pass or fail verdict
        **variants_table.flip_cells(
            result,
            verdicts=lambda result: result.greedy_problems["pass@1"],
            group="Greedy (\\%)",
        ),
        latex.Header("Output\ntokens (k)"): latex.number(
            result.sampled_problems["output_tokens"].mean(), digits=1, factor=1e-3
        ),
    }


def _outcome_cells(result: results.VariantResults) -> dict[latex.Header, str]:
    """Write the share that passes and the share of each error of one variant."""
    return {
        latex.Header("Passed\n(\\%)"): latex.percent(
            result.sampled_problems["share_outcome_passed"].mean()
        ),
        **{
            latex.Header(
                name=name.replace(" ", "\n"), group="Errors (\\%)"
            ): latex.percent(result.sampled_problems[f"share_outcome_{outcome}"].mean())
            for outcome, name in names.ERROR_NAMES.items()
        },
    }
