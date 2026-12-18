import abc
import dataclasses
import pathlib
from typing import Self

import pandas as pd

from quantcoder.report import names

# The headers of the columns on the left of every table, which say which variant a row is.
_IDENTITY = ["Model", "Precision", "Method"]
# A cell with no value, as for a measure relative to the baseline on the baseline's own row.
_EMPTY = "-"


@dataclasses.dataclass(frozen=True, slots=True)
class Column(abc.ABC):
    """One column of a table and how it writes a variant's cell."""

    header: str

    @abc.abstractmethod
    def cell(self, row: pd.Series) -> str:
        """Write a variant's cell.

        Args:
            row: One variant's row of the written frame.

        Returns:
            str: The cell's LaTeX, `_EMPTY` when there is nothing to write.
        """


@dataclasses.dataclass(frozen=True, slots=True)
class ValueColumn(Column):
    """A column that writes one number per variant."""

    # The column of the written frame.
    column: str
    digits: int
    # The factor the value is written in, such as 100 for a share in percent.
    factor: float = 1.0
    # Whether the cell adds the half-width of the interval in `<column>_low` and `<column>_high`.
    with_interval: bool = False

    @classmethod
    def percent(cls, header: str, column: str, *, with_interval: bool = False) -> Self:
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
        """Write a variant's value, with the half-width of its interval when the column has one.

        Args:
            row: One variant's row of the written frame.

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
class FractionColumn(Column):
    """A column that writes one count out of another, such as `16/21`."""

    # The columns of the written frame that hold the two counts.
    numerator: str
    denominator: str

    def cell(self, row: pd.Series) -> str:
        """Write a variant's two counts.

        Args:
            row: One variant's row of the written frame.

        Returns:
            str: The cell's LaTeX, `_EMPTY` when the denominator is zero or missing.
        """
        numerator, denominator = row[self.numerator], row[self.denominator]
        if pd.isna(denominator) or denominator == 0:
            return _EMPTY
        return f"{_fixed(numerator, digits=0)}/{_fixed(denominator, digits=0)}"


@dataclasses.dataclass(frozen=True, slots=True)
class ColumnGroup:
    """Neighboring columns that sit under one shared header."""

    header: str
    columns: list[Column]


@dataclasses.dataclass(frozen=True, slots=True)
class TableLayout:
    """A LaTeX `tabular` of every variant, one block of rows per base model, with the model, precision and method on the left."""

    # The columns, right of the variant's identity, from left to right.
    columns: list[Column | ColumnGroup]

    def write(self, frame: pd.DataFrame, *, path: pathlib.Path) -> None:
        """Write the table of every variant in `frame`.

        Args:
            frame: One row per variant, with the identity columns and every column written.
            path: The `.tex` file written.
        """
        groups = [
            column
            if isinstance(column, ColumnGroup)
            else ColumnGroup(header="", columns=[column])
            for column in self.columns
        ]
        columns = [column for group in groups for column in group.columns]
        lines = [
            r"\begin{tabular}{@{}" + "l" * len(_IDENTITY) + "r" * len(columns) + "@{}}",
            r"\toprule",
        ]
        if any(group.header for group in groups):
            lines += _group_header(groups)
        lines.append(latex_row([*_IDENTITY, *(column.header for column in columns)]))
        variants = _sorted_variants(frame)
        for base_model, model_name in names.MODEL_NAMES.items():
            rows = variants[variants["base_model"] == base_model]
            if len(rows) == 0:
                continue
            lines.append(r"\midrule")
            for index, (_, row) in enumerate(rows.iterrows()):
                method = names.METHOD_NAMES[row["quantization_method"]]
                precision_and_method = (
                    [method, _EMPTY]
                    if row["is_baseline"]
                    else [names.precision_name(int(row["bits"])), method]
                )
                # `\multirow` needs the `multirow` package, and centers the name on its block.
                model_cell = (
                    rf"\multirow{{{len(rows)}}}{{*}}{{{model_name}}}"
                    if index == 0
                    else ""
                )
                lines.append(
                    latex_row(
                        [
                            model_cell,
                            *precision_and_method,
                            *(column.cell(row) for column in columns),
                        ]
                    )
                )
        lines += [r"\bottomrule", r"\end{tabular}"]
        path.write_text("\n".join(lines) + "\n")


def _group_header(groups: list[ColumnGroup]) -> list[str]:
    """Write the header row of the column groups and the rules under them.

    Args:
        groups: Every column of the table, in groups, the ungrouped ones in a group without a header.

    Returns:
        list[str]: The LaTeX lines of the header row and of its rules.
    """
    cells, rules, start = [""] * len(_IDENTITY), [], len(_IDENTITY) + 1
    for group in groups:
        width = len(group.columns)
        if group.header:
            cells.append(rf"\multicolumn{{{width}}}{{c}}{{{group.header}}}")
            rules.append(rf"\cmidrule(lr){{{start}-{start + width - 1}}}")
        else:
            cells += [""] * width
        start += width
    return [latex_row(cells), " ".join(rules)]


def latex_row(cells: list[str]) -> str:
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
