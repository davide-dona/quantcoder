import pathlib

from quantcoder.report import names, results
from quantcoder.report.tables import latex, variants_table


def write_memory_fidelity_table(
    variant_results: list[results.VariantResults], *, path: pathlib.Path
) -> None:
    """Write the memory each variant needs at its full context, and its fidelity to BF16 on the held-out text.

    Args:
        variant_results: The variants of the rows.
        path: The `.tex` file written.
    """
    variants_table.write_variants_table(
        variant_results, cells=_memory_fidelity_cells, path=path
    )


def _memory_fidelity_cells(result: results.VariantResults) -> dict[latex.Header, str]:
    """Write the cells of one variant."""
    return {
        **{
            latex.Header(name=name, group="Memory (GiB)"): latex.number(
                result.memory[column], digits=1
            )
            for name, column in [
                ("Weights", "loaded_weights_gib"),
                ("Cache", "full_context_cache_gib"),
                ("Total", "full_context_request_gib"),
            ]
        },
        latex.Header(names.METRIC_NAMES["perplexity"]): latex.number(
            result.fidelity["perplexity"], digits=3
        ),
        latex.Header(
            f"{names.METRIC_NAMES['kl_divergence']}\n($10^{{-3}}$ nats)"
        ): latex.number(
            result.fidelity["kl_divergence"],
            digits=1,
            factor=names.KL_DIVERGENCE_FACTOR,
        ),
        latex.Header(f"{names.METRIC_NAMES['token_flip_rate']}\n(\\%)"): latex.percent(
            result.fidelity["token_flip_rate"]
        ),
    }
