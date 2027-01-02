import dataclasses
import pathlib

from quantcoder.report import names, results, statistics
from quantcoder.report.tables import latex


@dataclasses.dataclass
class VariantPair:
    """Two variants compared with each other, by name."""

    larger: str
    smaller: str


def write_pairs_table(
    variant_results: list[results.VariantResults],
    *,
    pairs: list[VariantPair],
    bootstrap: statistics.Bootstrap,
    path: pathlib.Path,
) -> None:
    """Write the memory of each pair of variants, and their paired accuracy differences, the larger minus the smaller.

    Args:
        variant_results: The results of every variant.
        pairs: The variants compared, in the order of the rows.
        bootstrap: Estimates the intervals.
        path: The `.tex` file written.

    Raises:
        ValueError: If a pair names a variant without results.
    """
    results_by_name = {result.variant.name: result for result in variant_results}
    unknown_names = {
        name for pair in pairs for name in (pair.larger, pair.smaller)
    } - results_by_name.keys()
    if unknown_names:
        raise ValueError(
            f"No results for these variants of the pairs: {', '.join(sorted(unknown_names))}"
        )
    latex.write_table(
        path=path,
        label_headers=["Larger", "Smaller"],
        blocks=[
            [
                _pair_row(
                    larger=results_by_name[pair.larger],
                    smaller=results_by_name[pair.smaller],
                    bootstrap=bootstrap,
                )
                for pair in pairs
            ]
        ],
    )


def _pair_row(
    *,
    larger: results.VariantResults,
    smaller: results.VariantResults,
    bootstrap: statistics.Bootstrap,
) -> latex.Row:
    """Write the row of one pair."""
    return latex.Row(
        labels=[
            names.variant_name(larger.variant),
            names.variant_name(smaller.variant),
        ],
        cells={
            latex.Header(name="Larger", group="Memory (GiB)"): latex.number(
                larger.memory_gib, digits=1
            ),
            latex.Header(name="Smaller", group="Memory (GiB)"): latex.number(
                smaller.memory_gib, digits=1
            ),
            **{
                latex.Header(
                    name=benchmark_name, group="$\\Delta$ accuracy (pp)"
                ): latex.percent(
                    bootstrap.mean_difference(
                        larger.accuracy[benchmark],
                        reference=smaller.accuracy[benchmark],
                    )
                )
                for benchmark, benchmark_name in names.BENCHMARK_NAMES.items()
            },
        },
    )
