import dataclasses
import pathlib
from collections.abc import Callable

from quantcoder.report import statistics

# A cell with no value, as for a metric relative to the baseline on the baseline's own row.
EMPTY = "-"


@dataclasses.dataclass(frozen=True, slots=True)
class Column[Item]:
    """A column of numbers.

    Attributes:
        header: The column's header.
        cell: Writes the cell of the item a row shows.
    """

    header: str
    cell: Callable[[Item], str]


@dataclasses.dataclass(frozen=True, slots=True)
class ColumnGroup[Item]:
    """Neighboring columns that sit under one shared header."""

    header: str
    columns: list[Column[Item]]


@dataclasses.dataclass(frozen=True, slots=True)
class Row[Item]:
    """A row of a table: the labels that say what it is, and the item its columns write."""

    labels: list[str]
    item: Item


def write_table[Item](
    *,
    path: pathlib.Path,
    label_headers: list[str],
    columns: list[Column[Item] | ColumnGroup[Item]],
    blocks: list[list[Row[Item]]],
) -> None:
    """Write a LaTeX `tabular`.

    Args:
        path: The `.tex` file written.
        label_headers: The headers of the left columns, which hold the rows' labels.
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
        + "l" * len(label_headers)
        + "r" * len(flat_columns)
        + "@{}}",
        r"\toprule",
    ]
    if any(group.header for group in groups):
        lines += _group_header(groups, num_label_columns=len(label_headers))
    lines.append(
        _latex_row([*label_headers, *(column.header for column in flat_columns)])
    )
    for block in blocks:
        lines.append(r"\midrule")
        lines += [
            _latex_row(
                [*row.labels, *(column.cell(row.item) for column in flat_columns)]
            )
            for row in block
        ]
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def number(value: float | None, *, digits: int, factor: float = 1.0) -> str:
    """Write a number with a fixed number of decimals and a typeset minus sign.

    Args:
        value: The number, or None when there is none.
        digits: The number of decimals.
        factor: The factor the number is written in, such as 100 for a share in percent.

    Returns:
        str: The number's LaTeX, `EMPTY` for None.
    """
    if value is None:
        return EMPTY
    return f"{value * factor:.{digits}f}".replace("-", "$-$")


def estimate(
    value: statistics.Estimate | None, *, digits: int, factor: float = 1.0
) -> str:
    """Write an estimate with the half-width of its interval.

    Args:
        value: The estimate, or None when there is none.
        digits: The number of decimals.
        factor: The factor the estimate is written in.

    Returns:
        str: The estimate's LaTeX, `EMPTY` for None.
    """
    if value is None:
        return EMPTY
    center = number(value.value, digits=digits, factor=factor)
    half_width = number((value.high - value.low) / 2, digits=digits, factor=factor)
    return rf"{center} $\pm$ {half_width}"


def percent(share: float | statistics.Estimate | None) -> str:
    """Write a share in percent with one decimal, and its half-width when it is an estimate.

    Args:
        share: The share, or None when there is none.

    Returns:
        str: The share's LaTeX, `EMPTY` for None.
    """
    if isinstance(share, statistics.Estimate):
        return estimate(share, digits=1, factor=100)
    return number(share, digits=1, factor=100)


def _group_header(groups: list[ColumnGroup], *, num_label_columns: int) -> list[str]:
    """Write the header row of the column groups and the rules under them.

    Args:
        groups: Every column of the table, in groups, the ungrouped ones in a group without a header.
        num_label_columns: The number of columns left of the groups.

    Returns:
        list[str]: The LaTeX lines of the header row and of its rules.
    """
    cells, rules, start = [""] * num_label_columns, [], num_label_columns + 1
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
    """Join cells into one LaTeX row."""
    return " & ".join(cells) + r" \\"
