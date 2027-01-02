import pathlib
from collections.abc import Callable

import pandas as pd

from quantcoder.report import names, results, statistics
from quantcoder.report.tables import latex


def write_variants_table(
    variant_results: list[results.VariantResults],
    *,
    cells: Callable[[results.VariantResults], dict[latex.Header, str]],
    path: pathlib.Path,
    with_model: bool = True,
) -> None:
    """Write a table with one row per variant and one block of rows per base model.

    Within a block the baseline comes first, then the variants from most to fewest bits.

    Args:
        variant_results: The variants, in any order.
        cells: Writes the cells of one variant's row.
        path: The `.tex` file written.
        with_model: Whether the table names each row's base model. A table of a single base
            model can leave it to its caption.
    """
    base_models = sorted(
        {result.variant.base_model.name for result in variant_results},
        key=list(names.MODEL_NAMES).index,
    )
    blocks = []
    for base_model in base_models:
        block_results = sorted(
            (
                result
                for result in variant_results
                if result.variant.base_model.name == base_model
            ),
            key=_row_rank,
        )
        # `\multirow` needs the `multirow` package, and centers the name on its block.
        model_cell = rf"\multirow{{{len(block_results)}}}{{*}}{{{names.MODEL_NAMES[base_model]}}}"
        blocks.append(
            [
                latex.Row(
                    labels=[
                        *([model_cell if index == 0 else ""] if with_model else []),
                        *_precision_labels(result),
                    ],
                    cells=cells(result),
                )
                for index, result in enumerate(block_results)
            ]
        )
    latex.write_table(
        path=path,
        label_headers=[*(["Model"] if with_model else []), "Precision", "Method"],
        blocks=blocks,
    )


def flip_cells(
    result: results.VariantResults,
    *,
    verdicts: Callable[[results.VariantResults], pd.Series],
    group: str,
) -> dict[latex.Header, str]:
    """Write the share of verdicts that flip from the baseline's, in each direction.

    Args:
        result: The variant of the row.
        verdicts: Gives a variant's verdicts, indexed by problem or task.
        group: The header the two columns share.

    Returns:
        dict[latex.Header, str]: The two cells, empty for the baseline itself.
    """
    to_fail = to_pass = latex.EMPTY
    if result.baseline is not None:
        flips = statistics.Flips.of_verdicts(
            verdicts(result), reference=verdicts(result.baseline)
        )
        to_fail, to_pass = latex.percent(flips.to_fail), latex.percent(flips.to_pass)
    return {
        latex.Header(name="To fail", group=group): to_fail,
        latex.Header(name="To pass", group=group): to_pass,
    }


def _row_rank(result: results.VariantResults) -> tuple[int, int]:
    """Return the sort key of a variant's row inside its block."""
    quantization = result.variant.quantization
    # The baseline is the only variant at 16 bits
    bits = 16 if result.variant.is_baseline else quantization.bits
    return -bits, list(names.METHOD_NAMES).index(quantization.method)


def _precision_labels(result: results.VariantResults) -> list[str]:
    """Return the precision and method of a variant, such as `W4` and `GPTQ`."""
    quantization = result.variant.quantization
    method = names.METHOD_NAMES[quantization.method]
    if result.variant.is_baseline:
        return [method, latex.EMPTY]
    return [names.precision_name(quantization.bits), method]
