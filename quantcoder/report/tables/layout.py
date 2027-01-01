import dataclasses
import pathlib
from typing import Self

import pandas as pd

from quantcoder.report import names

# A cell with no value, as for a measure relative to the baseline on the baseline's own row.
_EMPTY = "-"


@dataclasses.dataclass(frozen=True, slots=True)
class Column:
    """A column of a table, which writes one number per row.

    Attributes:
        header: The column's header.
        column: The column of the written frame.
        digits: The number of decimals.
        factor: The factor the value is written in, such as 100 for a share in percent.
        with_interval: Whether the cell adds the half-width of the interval in `<column>_low`
            and `<column>_high`.
    """

    header: str
    column: str
    digits: int
    factor: float = 1.0
    with_interval: bool = False

    @classmethod
    def percent(cls, *, header: str, column: str, with_interval: bool = False) -> Self:
        """Return a column that writes a share in percent with one decimal.

        Args:
            header: The column's header.
            column: The column of the written frame, a share.
            with_interval: Whether the cell adds the half-width of the share's interval.

        Returns:
            Self: The column.
        """
        return cls(
            header=header,
            column=column,
            digits=1,
            factor=100,
            with_interval=with_interval,
        )

    def cell(self, row: pd.Series) -> str:
        """Write a row's value, with the half-width of its interval when the column has one.

        Args:
            row: The row of the written frame.

        Returns:
            str: The cell's LaTeX, `_EMPTY` when the value is missing.
        """
        cell = _fixed(row[self.column] * self.factor, digits=self.digits)
        if self.with_interval:
            low, high = row[f"{self.column}_low"], row[f"{self.column}_high"]
            if pd.notna(low):
                half_width = (high - low) / 2 * self.factor
                cell += rf" $\pm$ {_fixed(half_width, digits=self.digits)}"
        return cell


@dataclasses.dataclass(frozen=True, slots=True)
class ColumnGroup:
    """Neighboring columns that sit under one shared header."""

    header: str
    columns: list[Column]


@dataclasses.dataclass(frozen=True, slots=True)
class Row:
    """A row of a table: the cells that say what it is, and the values its columns write."""

    identity: list[str]
    values: pd.Series


def write_table(
    *,
    path: pathlib.Path,
    identity_headers: list[str],
    columns: list[Column | ColumnGroup],
    blocks: list[list[Row]],
) -> None:
    """Write a LaTeX `tabular`.

    Args:
        path: The `.tex` file written.
        identity_headers: The headers of the left columns, which say what a row is.
        columns: The columns right of them, from left to right.
        blocks: The rows, in blocks set apart by a rule.
    """
    groups = [
        column
        if isinstance(column, ColumnGroup)
        else ColumnGroup(header="", columns=[column])
        for column in columns
    ]
    flat_columns = [column for group in groups for column in group.columns]
    lines = [
        r"\begin{tabular}{@{}"
        + "l" * len(identity_headers)
        + "r" * len(flat_columns)
        + "@{}}",
        r"\toprule",
    ]
    if any(group.header for group in groups):
        lines += _group_header(groups, num_identity_columns=len(identity_headers))
    lines.append(
        _latex_row([*identity_headers, *(column.header for column in flat_columns)])
    )
    for block in blocks:
        lines.append(r"\midrule")
        lines += [
            _latex_row(
                [*row.identity, *(column.cell(row.values) for column in flat_columns)]
            )
            for row in block
        ]
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def write_variants_table(
    frame: pd.DataFrame,
    *,
    columns: list[Column | ColumnGroup],
    path: pathlib.Path,
    with_model: bool = True,
) -> None:
    """Write a table with one row per variant and one block of rows per base model.

    Args:
        frame: One row per variant, with the identity columns and every column written.
        columns: The columns right of the variant's model, precision and method.
        path: The `.tex` file written.
        with_model: Whether the table names each row's base model. A table of a single base
            model can leave it to its caption.
    """
    variants = _sorted_variants(frame)
    blocks = []
    for base_model, model_name in names.MODEL_NAMES.items():
        model_variants = variants[variants["base_model"] == base_model]
        if model_variants.empty:
            continue
        block = []
        for index, (_, variant) in enumerate(model_variants.iterrows()):
            method = names.METHOD_NAMES[variant["quantization_method"]]
            identity = (
                [method, _EMPTY]
                if variant["is_baseline"]
                else [names.precision_name(int(variant["bits"])), method]
            )
            if with_model:
                # `\multirow` needs the `multirow` package, and centers the name on its block.
                model_cell = rf"\multirow{{{len(model_variants)}}}{{*}}{{{model_name}}}"
                identity.insert(0, model_cell if index == 0 else "")
            block.append(Row(identity=identity, values=variant))
        blocks.append(block)
    identity_headers = ["Precision", "Method"]
    write_table(
        path=path,
        identity_headers=["Model", *identity_headers]
        if with_model
        else identity_headers,
        columns=columns,
        blocks=blocks,
    )


def _group_header(groups: list[ColumnGroup], *, num_identity_columns: int) -> list[str]:
    """Write the header row of the column groups and the rules under them.

    Args:
        groups: Every column of the table, in groups, the ungrouped ones in a group without a header.
        num_identity_columns: The number of columns left of the groups, which say what a row is.

    Returns:
        list[str]: The LaTeX lines of the header row and of its rules.
    """
    cells, rules, start = [""] * num_identity_columns, [], num_identity_columns + 1
    for group in groups:
        width = len(group.columns)
        if group.header:
            cells.append(rf"\multicolumn{{{width}}}{{c}}{{{group.header}}}")
            rules.append(rf"\cmidrule(lr){{{start}-{start + width - 1}}}")
        else:
            cells += [""] * width
        start += width
    return [_latex_row(cells), " ".join(rules)]


def _latex_row(cells: list[str]) -> str:
    """Join cells into one LaTeX row.

    Args:
        cells: The cells' LaTeX, from left to right.

    Returns:
        str: The row's LaTeX.
    """
    return " & ".join(cells) + r" \\"


def _sorted_variants(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort variants with the baseline first, then by bit width from most to fewest, then by method.

    Args:
        frame: One row per variant, with the identity columns.

    Returns:
        pd.DataFrame: The same rows, sorted.
    """
    method_rank = {method: rank for rank, method in enumerate(names.METHOD_NAMES)}
    return (
        frame.assign(
            _bits=frame["bits"].fillna(0).astype(int),
            _method=frame["quantization_method"].map(method_rank),
        )
        .sort_values(
            ["is_baseline", "_bits", "_method"], ascending=[False, False, True]
        )
        .drop(columns=["_bits", "_method"])
    )


def _fixed(value: float, *, digits: int) -> str:
    """Write a number with a fixed number of decimals and a typeset minus sign.

    Args:
        value: The number, possibly missing.
        digits: The number of decimals.

    Returns:
        str: The number's LaTeX, `_EMPTY` when it is missing.
    """
    if pd.isna(value):
        return _EMPTY
    return f"{value:.{digits}f}".replace("-", "$-$")
