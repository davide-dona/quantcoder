from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from quantcoder.report.display import (
    METHOD_NAMES,
    MODEL_NAMES,
    precision_of,
    sorted_variants,
)

# A cell with no value, as for a measure relative to the baseline on the baseline's own row.
_EMPTY = "-"


@dataclass(frozen=True, slots=True)
class _Column:
    """One numeric column, repeated under each base model: its two header lines and how a variant's cell is written."""

    header: str
    unit: str
    cell: Callable[[pd.Series], str]


def fidelity_table(results: pd.DataFrame) -> str:
    """Write the table of memory and fidelity to the held-out code text.

    Args:
        results: One row per variant, with the columns of `VariantResults`.

    Returns:
        str: The LaTeX `tabular`, one row per quantization and one column group per base model.
    """
    columns = [
        _Column(
            "Memory",
            "GiB",
            lambda row: _fixed(row["full_context_request_gib"], digits=1),
        ),
        _Column("Perplexity", "", lambda row: _fixed(row["perplexity"], digits=2)),
        _Column(
            "KL",
            r"$\times 10^{-3}$",
            lambda row: _fixed(row["kl_divergence"] * 1e3, digits=1),
        ),
    ]
    return _tabular(results, columns=columns)


def livecodebench_table(results: pd.DataFrame) -> str:
    """Write the table of LiveCodeBench pass@1 and its change against BF16.

    Args:
        results: One row per variant, with the columns of `VariantResults`.

    Returns:
        str: The LaTeX `tabular`, one row per quantization and one column group per base model.
    """
    return _score_table(
        results, header="pass@1", score_column="lcb_pass@1", prefix="lcb"
    )


def swe_bench_table(results: pd.DataFrame) -> str:
    """Write the table of SWE-bench Verified resolved rate and its change against BF16.

    Args:
        results: One row per variant, with the columns of `VariantResults`.

    Returns:
        str: The LaTeX `tabular`, one row per quantization and one column group per base model.
    """
    return _score_table(
        results, header="Resolved", score_column="swe_resolved_rate", prefix="swe"
    )


def workflow_table(results: pd.DataFrame) -> str:
    """Write the table of how the agent works on SWE-bench Verified, as rates and means per task.

    Args:
        results: One row per variant, with the columns of `VariantResults`.

    Returns:
        str: The LaTeX `tabular`, one block of rows per base model and one column per measure.
    """
    columns = [
        _Column(
            "Resolved",
            r"\%",
            lambda row: _fixed(row["swe_resolved_rate"] * 100, digits=1),
        ),
        _Column(
            "Submitted",
            r"\%",
            lambda row: _fixed(row["swe_submitted_rate"] * 100, digits=1),
        ),
        _Column("Steps", "", lambda row: _fixed(row["swe_steps"], digits=1)),
        _Column("Calls", "", lambda row: _fixed(row["swe_api_calls"], digits=1)),
        _Column(
            "Malformed",
            "",
            lambda row: _fixed(row["swe_malformed_tool_calls"], digits=2),
        ),
        _Column(
            "Repeated", "", lambda row: _fixed(row["swe_repeated_actions"], digits=2)
        ),
        _Column(
            "Input",
            "k tok",
            lambda row: _fixed(row["swe_input_tokens"] / 1e3, digits=0),
        ),
        _Column(
            "Output",
            "k tok",
            lambda row: _fixed(row["swe_output_tokens"] / 1e3, digits=1),
        ),
        _Column("Model", "min", lambda row: _fixed(row["swe_model_s"] / 60, digits=1)),
        _Column(
            "Env.", "min", lambda row: _fixed(row["swe_environment_s"] / 60, digits=1)
        ),
    ]
    return _long_tabular(results, columns=columns)


def _score_table(
    results: pd.DataFrame, *, header: str, score_column: str, prefix: str
) -> str:
    """Write a benchmark's score in percent, its difference to BF16 and its flips, from the columns named under `prefix`."""
    columns = [
        _Column(header, r"\%", lambda row: _fixed(row[score_column] * 100, digits=1)),
        _Column(r"$\Delta$", "pp", lambda row: _difference(row, prefix=prefix)),
        _Column(
            "Flips", r"$\downarrow$/$\uparrow$", lambda row: _flips(row, prefix=prefix)
        ),
    ]
    return _tabular(results, columns=columns)


def _tabular(results: pd.DataFrame, *, columns: list[_Column]) -> str:
    """Lay out precision and method as rows, then the columns once under each base model."""
    variants = {
        (row["base_model"], row["quantization_method"], precision_of(row)): row
        for _, row in sorted_variants(results).iterrows()
    }
    quantizations = list(dict.fromkeys((method, bits) for _, method, bits in variants))
    width = len(columns)
    lines = [
        r"\begin{tabular}{@{}ll" + ("r" * width) * len(MODEL_NAMES) + "}",
        r"\toprule",
        " & ".join(
            [
                "",
                "",
                *(
                    rf"\multicolumn{{{width}}}{{c}}{{{name}}}"
                    for name in MODEL_NAMES.values()
                ),
            ]
        )
        + r" \\",
        " ".join(
            rf"\cmidrule(lr){{{3 + index * width}-{2 + (index + 1) * width}}}"
            for index in range(len(MODEL_NAMES))
        ),
        " & ".join(
            [
                "Precision",
                "Method",
                *(column.header for _ in MODEL_NAMES for column in columns),
            ]
        )
        + r" \\",
    ]
    if any(column.unit for column in columns):
        lines.append(
            " & ".join(
                ["", "", *(column.unit for _ in MODEL_NAMES for column in columns)]
            )
            + r" \\"
        )
    lines.append(r"\midrule")
    for index, (method, bits) in enumerate(quantizations):
        if index > 0 and bits != quantizations[index - 1][1]:
            lines.append(r"\addlinespace[2pt]")
        cells = (
            [METHOD_NAMES[method], _EMPTY]
            if bits is None
            else [f"W{bits}", METHOD_NAMES[method]]
        )
        for base_model in MODEL_NAMES:
            row = variants[(base_model, method, bits)]
            cells += [column.cell(row) for column in columns]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _long_tabular(results: pd.DataFrame, *, columns: list[_Column]) -> str:
    """Lay out one block of rows per base model, each with precision and method as rows, and the columns once."""
    width = 2 + len(columns)
    lines = [
        r"\begin{tabular}{@{}ll" + "r" * len(columns) + "}",
        r"\toprule",
        " & ".join(["Precision", "Method", *(column.header for column in columns)])
        + r" \\",
        " & ".join(["", "", *(column.unit for column in columns)]) + r" \\",
    ]
    variants = sorted_variants(results)
    for base_model, model_name in MODEL_NAMES.items():
        rows = variants[variants["base_model"] == base_model]
        if len(rows) == 0:
            continue
        lines += [
            r"\midrule",
            rf"\multicolumn{{{width}}}{{@{{}}l}}{{\textit{{{model_name}}}}} \\",
        ]
        for _, row in rows.iterrows():
            bits = precision_of(row)
            cells = (
                [METHOD_NAMES[row["quantization_method"]], _EMPTY]
                if bits is None
                else [f"W{bits}", METHOD_NAMES[row["quantization_method"]]]
            )
            lines.append(
                " & ".join(cells + [column.cell(row) for column in columns]) + r" \\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _fixed(value: float, *, digits: int) -> str:
    """Write a number with a fixed number of decimals and a typeset minus sign."""
    if pd.isna(value):
        return _EMPTY
    return f"{value:.{digits}f}".replace("-", "$-$")


def _difference(row: pd.Series, *, prefix: str) -> str:
    """Write a variant's difference to BF16 in percentage points, bold when its interval excludes zero."""
    delta = row[f"{prefix}_delta"]
    if pd.isna(delta):
        return _EMPTY
    points = f"{delta * 100:+.1f}".replace("-", "$-$").replace("+", "$+$")
    excludes_zero = row[f"{prefix}_delta_low"] > 0 or row[f"{prefix}_delta_high"] < 0
    return rf"\textbf{{{points}}}" if excludes_zero else points


def _flips(row: pd.Series, *, prefix: str) -> str:
    """Write a variant's flips against BF16 as correct-to-incorrect/incorrect-to-correct, starred when significant."""
    down = row[f"{prefix}_flips_down"]
    if pd.isna(down):
        return _EMPTY
    flips = f"{down}/{row[f'{prefix}_flips_up']}"
    return flips + "$^*$" if row[f"{prefix}_flips_significant"] else flips
