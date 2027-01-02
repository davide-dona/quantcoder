import functools
import pathlib

from quantcoder.report import names, results, statistics
from quantcoder.report.tables import latex, variants_table


def write_accuracy_differences_table(
    variant_results: list[results.VariantResults],
    *,
    bootstrap: statistics.Bootstrap,
    path: pathlib.Path,
) -> None:
    """Write the accuracy's difference to BF16 on each benchmark, with its paired interval.

    Args:
        variant_results: The variants of the rows.
        bootstrap: Estimates the intervals.
        path: The `.tex` file written.
    """
    variants_table.write_variants_table(
        variant_results,
        cells=functools.partial(_difference_cells, bootstrap=bootstrap),
        path=path,
    )


def _difference_cells(
    result: results.VariantResults, *, bootstrap: statistics.Bootstrap
) -> dict[latex.Header, str]:
    """Write the differences of one variant, empty for the baseline itself."""
    return {
        latex.Header(name=benchmark_name, group="$\\Delta$ accuracy (pp)"): latex.EMPTY
        if result.baseline is None
        else latex.percent(
            bootstrap.mean_difference(
                result.accuracy[benchmark],
                reference=result.baseline.accuracy[benchmark],
            )
        )
        for benchmark, benchmark_name in names.BENCHMARK_NAMES.items()
    }
