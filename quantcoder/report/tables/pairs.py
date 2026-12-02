import pathlib

import pandas as pd

from quantcoder import model_variants
from quantcoder.report import names
from quantcoder.report.tables import layout

# Each pair's weight memory, then its paired score differences, the larger model minus the smaller.
_COLUMNS = [
    layout.ColumnGroup(
        header="Memory (GiB)",
        columns=[
            layout.Column(header="Larger", column="larger_gib", digits=1),
            layout.Column(header="Smaller", column="smaller_gib", digits=1),
        ],
    ),
    layout.ColumnGroup(
        header="$\\Delta$ (pp)",
        columns=[
            layout.Column.percent("pass@1", "pass@1_difference", with_interval=True),
            layout.Column.percent(
                "Resolved", "resolved_rate_difference", with_interval=True
            ),
        ],
    ),
]


def write_pairs_table(frame: pd.DataFrame, *, path: pathlib.Path) -> None:
    """Write the table of the RQ2 pairs, one row per pair with its two variants on the left.

    Args:
        frame: One row per pair, as `metrics.pair_comparisons` returns it.
        path: The `.tex` file written.
    """
    columns = [column for group in _COLUMNS for column in group.columns]
    group_cells, rules, start = ["", ""], [], 3
    for group in _COLUMNS:
        width = len(group.columns)
        group_cells.append(rf"\multicolumn{{{width}}}{{c}}{{{group.header}}}")
        rules.append(rf"\cmidrule(lr){{{start}-{start + width - 1}}}")
        start += width
    lines = [
        r"\begin{tabular}{@{}ll" + "r" * len(columns) + "@{}}",
        r"\toprule",
        layout.latex_row(group_cells),
        " ".join(rules),
        layout.latex_row(["Larger", "Smaller", *(column.header for column in columns)]),
        r"\midrule",
    ]
    for _, row in frame.iterrows():
        lines.append(
            layout.latex_row(
                [
                    _variant_name(row, side="larger"),
                    _variant_name(row, side="smaller"),
                    *(column.cell(row) for column in columns),
                ]
            )
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def _variant_name(row: pd.Series, *, side: str) -> str:
    """Name one side of a pair as the paper does, such as `Qwen3.5-27B GPTQ W4`.

    Args:
        row: The pair's row, with the side's identity columns prefixed by `side`.
        side: `larger` or `smaller`.

    Returns:
        str: The display name, or the variant's own name while it has no served identity.
    """
    base_model = row[f"{side}_base_model"]
    if pd.isna(base_model):
        return row[side]
    method = row[f"{side}_quantization_method"]
    name = f"{names.MODEL_NAMES[base_model]} {names.METHOD_NAMES[method]}"
    if method == model_variants.BASELINE_METHOD:
        return name
    return f"{name} {names.precision_name(int(row[f'{side}_bits']))}"
