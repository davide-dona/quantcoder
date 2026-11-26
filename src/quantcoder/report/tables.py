import string
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from quantcoder.report.names import Names

# Every displayed word is a macro the paper defines, so it is renamed without rerunning the report.
_NOT_APPLICABLE = r'\na'


@dataclass(frozen=True, slots=True)
class _Column:
    """One numeric column, repeated under each base model: its two header lines and how a variant's cell is written."""

    header: str
    unit: str
    cell: Callable[[pd.Series], str]


def fidelity_table(results: pd.DataFrame, *, names: Names, rq2_groups: list[list[str]]) -> str:
    """Write the table of memory and fidelity to the held-out code text.

    Args:
        results: One row per variant, with the columns of `VARIANT_RESULTS_COLUMNS`.
        names: The macros that display each base model and method, and their order.
        rq2_groups: The variant names of each group of similar memory compared for RQ2, whose
            letter marks their memory.

    Returns:
        str: The LaTeX `tabular`, one row per quantization and one column group per base model.
    """
    group_marks = {
        variant: rf'\groupmark{{{letter}}}'
        for letter, group in zip(string.ascii_lowercase, rq2_groups, strict=False)
        for variant in group
    }
    columns = [
        _Column(
            r'\hdrTotal',
            r'\unitGiB',
            lambda row: _fixed(row['total_gib'], digits=1) + group_marks.get(row['variant'], ''),
        ),
        _Column(r'\hdrPerplexity', '', lambda row: _fixed(row['perplexity'], digits=2)),
        _Column(r'\hdrKL', r'\unitKL', lambda row: _fixed(row['kl_divergence'] * 1e3, digits=1)),
    ]
    return _tabular(results, names=names, columns=columns)


def livecodebench_table(results: pd.DataFrame, *, names: Names, significance_level: float) -> str:
    """Write the table of LiveCodeBench pass@1 and its change against BF16.

    Args:
        results: One row per variant, with the columns of `VARIANT_RESULTS_COLUMNS`.
        names: The macros that display each base model and method, and their order.
        significance_level: The McNemar p-value under which flips are marked significant.

    Returns:
        str: The LaTeX `tabular`, one row per quantization and one column group per base model.
    """
    columns = [
        _Column(r'\hdrPassOne', r'\unitPercent', lambda row: _fixed(row['lcb_pass@1'] * 100, digits=1)),
        _Column(r'\hdrDelta', r'\unitPP', lambda row: _difference(row, prefix='lcb')),
        _Column(r'\hdrFlips', r'\unitFlips', lambda row: _flips(row, prefix='lcb', level=significance_level)),
    ]
    return _tabular(results, names=names, columns=columns)


def swe_bench_table(results: pd.DataFrame, *, names: Names, significance_level: float) -> str:
    """Write the table of SWE-bench Verified resolved rate and its change against BF16.

    Args:
        results: One row per variant, with the columns of `VARIANT_RESULTS_COLUMNS`.
        names: The macros that display each base model and method, and their order.
        significance_level: The McNemar p-value under which flips are marked significant.

    Returns:
        str: The LaTeX `tabular`, one row per quantization and one column group per base model.
    """
    columns = [
        _Column(r'\hdrResolved', r'\unitPercent', lambda row: _fixed(row['swe_resolved'] * 100, digits=1)),
        _Column(r'\hdrDelta', r'\unitPP', lambda row: _difference(row, prefix='swe')),
        _Column(r'\hdrFlips', r'\unitFlips', lambda row: _flips(row, prefix='swe', level=significance_level)),
    ]
    return _tabular(results, names=names, columns=columns)


def workflow_table(results: pd.DataFrame, *, names: Names) -> str:
    """Write the table of how the agent works on SWE-bench Verified, as means per task.

    Args:
        results: One row per variant, with the columns of `VARIANT_RESULTS_COLUMNS`.
        names: The macros that display each base model and method, and their order.

    Returns:
        str: The LaTeX `tabular`, one row per quantization and one column group per base model.
    """
    columns = [
        _Column(r'\hdrSteps', '', lambda row: _fixed(row['swe_steps'], digits=1)),
        _Column(r'\hdrMalformed', '', lambda row: _fixed(row['swe_malformed'], digits=2)),
        _Column(r'\hdrRepeated', '', lambda row: _fixed(row['swe_repeated'], digits=2)),
    ]
    return _tabular(results, names=names, columns=columns)


def _tabular(results: pd.DataFrame, *, names: Names, columns: list[_Column]) -> str:
    """Lay out precision and method as rows, then the columns once under each base model."""
    models = names.in_order(results)
    variants = {
        (base_model, row['quantization_method'], None if pd.isna(row['bits']) else int(row['bits'])): row
        for base_model, rows in models
        for _, row in rows.iterrows()
    }
    width = len(columns)
    lines = [
        r'\begin{tabular}{@{}ll' + ('r' * width) * len(models) + '}',
        r'\toprule',
        ' & '.join(
            ['', '', *(rf'\multicolumn{{{width}}}{{c}}{{{names.model(base_model)}}}' for base_model, _ in models)]
        )
        + r' \\',
        ' '.join(rf'\cmidrule(lr){{{3 + index * width}-{2 + (index + 1) * width}}}' for index in range(len(models))),
        ' & '.join([r'\hdrPrecision', r'\hdrMethod', *(column.header for _ in models for column in columns)]) + r' \\',
    ]
    if any(column.unit for column in columns):
        lines.append(' & '.join(['', '', *(column.unit for _ in models for column in columns)]) + r' \\')
    lines.append(r'\midrule')
    quantizations = names.quantizations(results)
    for index, quantization in enumerate(quantizations):
        quantization_method, bits = quantization
        if index > 0 and bits != quantizations[index - 1][1]:
            lines.append(r'\addlinespace[2pt]')
        method = _NOT_APPLICABLE if bits is None else names.method(quantization_method)
        cells = [names.precision(quantization), method]
        for base_model, _ in models:
            row = variants.get((base_model, quantization_method, bits))
            cells += [_NOT_APPLICABLE if row is None else column.cell(row) for column in columns]
        lines.append(' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines) + '\n'


def _fixed(value: float, *, digits: int) -> str:
    """Write a number with a fixed number of decimals and a typeset minus sign."""
    if _missing(value):
        return _NOT_APPLICABLE
    return f'{value:.{digits}f}'.replace('-', '$-$')


def _difference(row: pd.Series, *, prefix: str) -> str:
    """Write a variant's difference to BF16 in percentage points, marked when its interval excludes zero."""
    delta = row[f'{prefix}_delta']
    if _missing(delta):
        return _NOT_APPLICABLE
    points = f'{delta * 100:+.1f}'.replace('-', '$-$').replace('+', '$+$')
    excludes_zero = row[f'{prefix}_delta_low'] > 0 or row[f'{prefix}_delta_high'] < 0
    return rf'\significant{{{points}}}' if excludes_zero else points


def _flips(row: pd.Series, *, prefix: str, level: float) -> str:
    """Write a variant's flips against BF16 as correct-to-incorrect/incorrect-to-correct, marked when significant."""
    down = row[f'{prefix}_flips_down']
    if _missing(down):
        return _NOT_APPLICABLE
    flips = f'{down}/{row[f"{prefix}_flips_up"]}'
    return flips + r'\sigflips' if row[f'{prefix}_mcnemar_p'] < level else flips


def _missing(value: object) -> bool:
    """Whether a cell has no value, as for a run that is missing or a measure relative to the baseline itself."""
    return bool(pd.isna(value))
