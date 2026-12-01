from collections.abc import Callable
from dataclasses import dataclass
from itertools import groupby

import pandas as pd

from quantcoder.benchmarks.livecodebench.answers import FAILURE_TYPES
from quantcoder.benchmarks.swe.metrics import EXIT_REASONS
from quantcoder.report.display import (
    EXIT_REASON_NAMES,
    FAILURE_TYPE_NAMES,
    METHOD_NAMES,
    MODEL_NAMES,
    precision_of,
    sorted_variants,
)

# A cell with no value, as for a measure relative to the baseline on the baseline's own row.
_EMPTY = "-"


@dataclass(frozen=True, slots=True)
class _Column:
    """One numeric column: its header, the group header it sits under, and how a variant's cell is written."""

    header: str
    cell: Callable[[pd.Series], str]
    group: str = ""


def fidelity_table(results: pd.DataFrame) -> str:
    """Write the table of fidelity to BF16 on the held-out code text.

    Args:
        results: One row per variant, with the columns of `VariantResults`.

    Returns:
        str: The LaTeX `tabular`, one block of rows per base model and one column per measure.
    """
    columns = [
        _Column("PPL", lambda row: _fixed(row["perplexity"], digits=3)),
        _Column("KL", lambda row: _fixed(row["kl_divergence"], digits=4)),
        _share_column("Top-1", column="top1_agreement"),
    ]
    return _tabular(results, columns=columns)


def livecodebench_table(results: pd.DataFrame) -> str:
    """Write the table of LiveCodeBench scores on the sampled runs.

    Args:
        results: One row per variant, with the columns of `VariantResults`.

    Returns:
        str: The LaTeX `tabular`, one block of rows per base model and one column per measure.
    """
    columns = [
        _interval_column("pass@1", column="lcb_pass@1"),
        _share_column("pass@5", column="lcb_pass@5"),
    ]
    return _tabular(results, columns=columns)


def livecodebench_outcomes_table(results: pd.DataFrame) -> str:
    """Write the table of the share of each outcome of the sampled LiveCodeBench answers.

    Args:
        results: One row per variant, with the columns of `VariantResults`.

    Returns:
        str: The LaTeX `tabular`, one block of rows per base model and one column per outcome.
    """
    columns = [
        _share_column(
            FAILURE_TYPE_NAMES[failure_type],
            column=f"lcb_share_{failure_type}",
            group="Outcome (\\%)",
        )
        for failure_type in FAILURE_TYPES
    ]
    return _tabular(results, columns=columns)


def swe_bench_table(results: pd.DataFrame) -> str:
    """Write the table of SWE-bench Verified scores and of why the agent stopped.

    Args:
        results: One row per variant, with the columns of `VariantResults`.

    Returns:
        str: The LaTeX `tabular`, one block of rows per base model and one column per measure.
    """
    columns = [
        _interval_column("Resolved", column="swe_resolved_rate"),
        _share_column("Submitted", column="swe_submitted_rate"),
        *(
            _share_column(
                EXIT_REASON_NAMES[reason],
                column=f"swe_share_exit_{reason}",
                group="Exit (\\%)",
            )
            for reason in EXIT_REASONS
        ),
    ]
    return _tabular(results, columns=columns)


def workflow_table(results: pd.DataFrame) -> str:
    """Write the table of how the agent works on SWE-bench Verified, as means per task.

    Args:
        results: One row per variant, with the columns of `VariantResults`.

    Returns:
        str: The LaTeX `tabular`, one block of rows per base model and one column per measure.
    """
    columns = [
        # The resolved and submitted rates are in the SWE-bench table.
        _Column("Steps", lambda row: _fixed(row["swe_steps"], digits=1)),
        _Column("Calls", lambda row: _fixed(row["swe_api_calls"], digits=1)),
        _Column(
            "Malformed", lambda row: _fixed(row["swe_malformed_tool_calls"], digits=2)
        ),
        _Column("Repeated", lambda row: _fixed(row["swe_repeated_actions"], digits=2)),
        _Column(
            "In",
            lambda row: _fixed(row["swe_input_tokens"] / 1e3, digits=0),
            group="Tokens (k)",
        ),
        _Column(
            "Out",
            lambda row: _fixed(row["swe_output_tokens"] / 1e3, digits=1),
            group="Tokens (k)",
        ),
        _Column(
            "Model",
            lambda row: _fixed(row["swe_model_s"] / 60, digits=1),
            group="Time (min)",
        ),
        _Column(
            "Env.",
            lambda row: _fixed(row["swe_environment_s"] / 60, digits=1),
            group="Time (min)",
        ),
    ]
    return _tabular(results, columns=columns)


def _share_column(header: str, *, column: str, group: str = "") -> _Column:
    """Return a column that writes a share in percent."""
    return _Column(header, lambda row: _fixed(row[column] * 100, digits=1), group=group)


def _interval_column(header: str, *, column: str) -> _Column:
    """Return a column that writes a score in percent with the half-width of its interval."""
    return _Column(header, lambda row: _score(row, column=column))


_IDENTITY = ["Model", "Precision", "Method"]


def _tabular(results: pd.DataFrame, *, columns: list[_Column]) -> str:
    """Lay out one block of rows per base model, with the model, precision and method on the left."""
    lines = [
        r"\begin{tabular}{@{}" + "l" * len(_IDENTITY) + "r" * len(columns) + "@{}}",
        r"\toprule",
    ]
    if any(column.group for column in columns):
        groups, rules, start = [""] * len(_IDENTITY), [], len(_IDENTITY) + 1
        for group, members in groupby(columns, key=lambda column: column.group):
            width = len(list(members))
            if group:
                groups.append(rf"\multicolumn{{{width}}}{{c}}{{{group}}}")
                rules.append(rf"\cmidrule(lr){{{start}-{start + width - 1}}}")
            else:
                groups += [""] * width
            start += width
        lines += [" & ".join(groups) + r" \\", " ".join(rules)]
    lines.append(
        " & ".join([*_IDENTITY, *(column.header for column in columns)]) + r" \\"
    )
    variants = sorted_variants(results)
    for base_model, model_name in MODEL_NAMES.items():
        rows = variants[variants["base_model"] == base_model]
        if len(rows) == 0:
            continue
        lines.append(r"\midrule")
        for index, (_, row) in enumerate(rows.iterrows()):
            bits = precision_of(row)
            method = METHOD_NAMES[row["quantization_method"]]
            cells = [
                # `\multirow` needs the `multirow` package, and centers the name on its block.
                rf"\multirow{{{len(rows)}}}{{*}}{{{model_name}}}" if index == 0 else "",
                *([method, _EMPTY] if bits is None else [f"W{bits}", method]),
            ]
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


def _score(row: pd.Series, *, column: str) -> str:
    """Write a score in percent as `score ± half-width` of its interval."""
    cell = _fixed(row[column] * 100, digits=1)
    low, high = row[f"{column}_low"], row[f"{column}_high"]
    if pd.notna(low):
        cell += rf" $\pm$ {_fixed((high - low) / 2 * 100, digits=1)}"
    return cell
