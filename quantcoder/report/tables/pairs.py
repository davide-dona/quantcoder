import pathlib

import pandas as pd

from quantcoder import model_variants
from quantcoder.report import names
from quantcoder.report.tables import layout

# Each pair's memory, then its paired accuracy differences, the larger model minus the smaller.
_COLUMNS = [
    layout.ColumnGroup(
        header="Memory (GiB)",
        columns=[
            layout.Column(header="Larger", column="larger_gib", digits=1),
            layout.Column(header="Smaller", column="smaller_gib", digits=1),
        ],
    ),
    layout.ColumnGroup(
        header="$\\Delta$ accuracy (pp)",
        columns=[
            layout.Column.percent(
                header=name,
                column=f"{benchmark}_accuracy_difference",
                with_interval=True,
            )
            for benchmark, name in names.BENCHMARK_NAMES.items()
        ],
    ),
]


def write_pairs_table(frame: pd.DataFrame, *, path: pathlib.Path) -> None:
    """Write the table of the RQ2 pairs, one row per pair with its two variants on the left.

    Args:
        frame: One row per pair, as `comparisons.pair_comparisons` returns it.
        path: The `.tex` file written.
    """
    layout.write_table(
        path=path,
        identity_headers=["Larger", "Smaller"],
        columns=_COLUMNS,
        blocks=[
            [
                layout.Row(
                    identity=[
                        _variant_name(row, side="larger"),
                        _variant_name(row, side="smaller"),
                    ],
                    values=row,
                )
                for _, row in frame.iterrows()
            ]
        ],
    )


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
