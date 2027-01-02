import dataclasses
import itertools
import pathlib

import pandas as pd

from quantcoder.report import statistics

# A cell with no value, as for a metric relative to the baseline on the baseline's own row.
EMPTY = "-"


@dataclasses.dataclass(frozen=True, slots=True)
class Header:
    """The header of a column of numbers.

    Attributes:
        name: The column's own header. A line break in it splits it over two lines.
        group: The header shared with the neighboring columns of the same group, if any.
    """

    name: str
    group: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class Row:
    """A row of a table.

    Attributes:
        labels: The left cells, which say what the row is.
        cells: The LaTeX of the cells right of them, in order, keyed by the header of their column.
    """

    labels: list[str]
    cells: dict[Header, str]


def write_table(
    *, path: pathlib.Path, label_headers: list[str], blocks: list[list[Row]]
) -> None:
    """Write a LaTeX `tabular`, with each column of numbers centered under its header.

    Args:
        path: The `.tex` file written.
        label_headers: The headers of the left columns, which hold the rows' labels.
        blocks: The rows, in blocks set apart by a rule. Every row has the same headers.

    Raises:
        ValueError: If there is no row.
    """
    rows = [row for block in blocks for row in block]
    if not rows:
        raise ValueError(f"{path.name} has no rows")
    headers = list(rows[0].cells)
    lines = [
        r"\begin{tabular}{@{}" + "l" * len(label_headers) + "c" * len(headers) + "@{}}",
        r"\toprule",
    ]
    if any(header.group for header in headers):
        lines += _group_header(headers, num_label_columns=len(label_headers))
    lines.append(
        _latex_row([*label_headers, *(_column_name(header) for header in headers)])
    )
    columns = [_align_cells([row.cells[header] for row in rows]) for header in headers]
    aligned_rows = zip(*columns, strict=True)
    for block in blocks:
        lines.append(r"\midrule")
        lines += [_latex_row([*row.labels, *next(aligned_rows)]) for row in block]
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def number(value: float, *, digits: int, factor: float = 1.0) -> str:
    """Write a number with a fixed number of decimals and a typeset minus sign.

    Args:
        value: The number, null when there is none.
        digits: The number of decimals.
        factor: The factor the number is written in, such as 100 for a share in percent.

    Returns:
        str: The number's LaTeX, or `EMPTY` without one.
    """
    if pd.isna(value):
        return EMPTY
    return f"{value * factor:.{digits}f}".replace("-", "$-$")


def estimate(value: statistics.Estimate, *, digits: int, factor: float = 1.0) -> str:
    """Write an estimate with the half-width of its interval.

    Args:
        value: The estimate, null when there is none.
        digits: The number of decimals.
        factor: The factor the estimate is written in.

    Returns:
        str: The estimate's LaTeX, or `EMPTY` without one.
    """
    if pd.isna(value.value):
        return EMPTY
    center = number(value.value, digits=digits, factor=factor)
    half_width = number((value.high - value.low) / 2, digits=digits, factor=factor)
    return rf"{center} $\pm$ {half_width}"


def percent(share: float | statistics.Estimate) -> str:
    """Write a share in percent with one decimal, and its half-width when it is an estimate.

    Args:
        share: The share, null when there is none.

    Returns:
        str: The share's LaTeX, or `EMPTY` without one.
    """
    if isinstance(share, statistics.Estimate):
        return estimate(share, digits=1, factor=100)
    return number(share, digits=1, factor=100)


def _group_header(headers: list[Header], *, num_label_columns: int) -> list[str]:
    """Write the row of the group headers and the rules under them.

    Args:
        headers: The headers of every column right of the labels.
        num_label_columns: The number of columns that hold labels.

    Returns:
        list[str]: The LaTeX lines of the header row and of its rules.
    """
    cells, rules, start = [""] * num_label_columns, [], num_label_columns + 1
    for group, group_headers in itertools.groupby(
        headers, key=lambda header: header.group
    ):
        width = len(list(group_headers))
        if group:
            cells.append(rf"\multicolumn{{{width}}}{{c}}{{{group}}}")
            rules.append(rf"\cmidrule(lr){{{start}-{start + width - 1}}}")
        else:
            cells += [""] * width
        start += width
    return [_latex_row(cells), " ".join(rules)]


def _column_name(header: Header) -> str:
    """Write a column's own header, stacking its lines when it has more than one."""
    lines = header.name.splitlines()
    if len(lines) == 1:
        return header.name
    return r"\begin{tabular}[b]{@{}c@{}}" + r" \\ ".join(lines) + r"\end{tabular}"


def _align_cells(cells: list[str]) -> list[str]:
    """Right-align the cells of a centered column with each other, so their digits line up.

    Args:
        cells: The LaTeX of the column's cells, from the top row down.

    Returns:
        list[str]: The cells, each as wide as the widest one.
    """
    # A typeset minus sign is one character wide
    widest = max(cells, key=lambda cell: len(cell.replace("$-$", "-")))
    return [
        cell if cell == widest else rf"\phantom{{{widest}}}\llap{{{cell}}}"
        for cell in cells
    ]


def _latex_row(cells: list[str]) -> str:
    """Join cells into one LaTeX row."""
    return " & ".join(cells) + r" \\"
