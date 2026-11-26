from pathlib import Path

import matplotlib

matplotlib.use('pgf')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from quantcoder.model_variants import BASELINE_METHOD  # noqa: E402
from quantcoder.report.names import Names  # noqa: E402

# NeurIPS sets its text 5.5 in wide in 10 pt Times; figure text sits a little below the 9 pt captions.
_TEXT_WIDTH_IN = 5.5
_FIGURE_HEIGHT_IN = 2.0
_FONT_SIZE_PT = 8

# The paper's font, so that LaTeX measures the figure's text as the paper will typeset it.
_PAPER_FONT_PREAMBLE = [r'\usepackage[T1]{fontenc}', r'\usepackage{times}']
# Categorical slots 1 to 3 of the validated reference palette, which pass every pairwise check.
_MODEL_COLORS = ['#257de0', '#f47230', '#00b894']
# Each quantization method, in display order, keeps one marker and one dash pattern.
_QUANTIZED_STYLES = [('o', '-'), ('s', (0, (3, 1.5))), ('^', ':')]
_BASELINE_MARKER = '*'
_TEXT_COLOR = '#191919'
_SECONDARY_COLOR = '#666666'
_GRID_COLOR = '#e4e3df'
_SPINE_COLOR = '#b5b4ae'
_MEMORY_TICKS_GIB = [1, 2, 4, 8, 16, 32, 64, 128]

# Each panel: the results column, the factor it is displayed in, the y label and the title.
_PANELS = [
    ('lcb_pass@1', 100, r'\hdrPassOne{} (\unitPercent)', r'\lcb'),
    ('swe_resolved', 100, r'\hdrResolved{} (\unitPercent)', r'\swebench'),
    ('perplexity', 1, r'\hdrPerplexity', r'\heldout'),
]


def plot_scores_against_memory(results: pd.DataFrame, *, names: Names, macros_path: Path, path: Path) -> None:
    """Draw each benchmark score and the held-out perplexity against the memory a variant needs.

    One panel per measure. Each base model has one color and, per quantization method, one
    line from its fewest bits to its BF16 baseline. The figure is written as PGF, so the
    paper typesets its text with its own font and macros.

    Args:
        results: One row per variant, with the columns of `VARIANT_RESULTS_COLUMNS`.
        names: The macros that display each base model and method, and their order.
        macros_path: The paper's file of macro definitions, read by LaTeX to measure the text.
        path: The `.pgf` file written.
    """
    with plt.rc_context(_style(macros_path)):
        figure, axes = plt.subplots(1, len(_PANELS), figsize=(_TEXT_WIDTH_IN, _FIGURE_HEIGHT_IN), layout='constrained')
        for axis, (column, factor, label, title) in zip(axes, _PANELS, strict=True):
            for base_model, rows in names.in_order(results):
                _draw_model(
                    axis,
                    rows=rows[rows[column].notna()],
                    column=column,
                    factor=factor,
                    color=_model_color(base_model, names=names),
                    quantized_methods=names.quantized_methods,
                )
            axis.set_title(title)
            axis.set_ylabel(label)
            _set_memory_axis(axis, memory_gib=results['total_gib'])
            _recede(axis)
        figure.supxlabel(r'\axisMemory', fontsize=_FONT_SIZE_PT)
        figure.legend(
            handles=_legend_handles(results, names=names),
            loc='outside upper center',
            ncol=len(names.in_order(results)) + len(names.quantized_methods) + 1,
            frameon=False,
            handlelength=1.6,
            columnspacing=1.4,
        )
        figure.savefig(path)
        plt.close(figure)


def _model_color(base_model: str, *, names: Names) -> str:
    """Return a base model's color, fixed by its place among all base models so it never depends on which have results."""
    return _MODEL_COLORS[list(names.model_macros).index(base_model)]


def _draw_model(
    axis: plt.Axes, *, rows: pd.DataFrame, column: str, factor: float, color: str, quantized_methods: list[str]
) -> None:
    """Draw one base model: a line per quantization method that ends at the baseline, then the baseline on top."""
    baseline = rows[rows['is_baseline']]
    for method, (marker, linestyle) in zip(quantized_methods, _QUANTIZED_STYLES, strict=False):
        variants = rows[rows['quantization_method'] == method].sort_values('total_gib')
        line = pd.concat([variants, baseline])
        axis.plot(line['total_gib'], line[column] * factor, color=color, linewidth=1.0, linestyle=linestyle, zorder=2)
        axis.scatter(
            variants['total_gib'],
            variants[column] * factor,
            color=color,
            marker=marker,
            s=14,
            edgecolors='white',
            linewidths=0.6,
            zorder=3,
        )
    axis.scatter(
        baseline['total_gib'],
        baseline[column] * factor,
        color=color,
        marker=_BASELINE_MARKER,
        s=48,
        edgecolors='white',
        linewidths=0.6,
        zorder=4,
    )


def _legend_handles(results: pd.DataFrame, *, names: Names) -> list[plt.Artist]:
    """Return the legend entries: one color per base model, then one marker per method and the baseline's."""
    handles = [
        plt.Line2D([], [], color=_model_color(base_model, names=names), linewidth=1.0, label=names.model(base_model))
        for base_model, _ in names.in_order(results)
    ]
    handles += [
        plt.Line2D(
            [],
            [],
            color=_SECONDARY_COLOR,
            linewidth=1.0,
            linestyle=linestyle,
            marker=marker,
            markersize=3.5,
            markeredgecolor='white',
            markeredgewidth=0.6,
            label=names.method(method),
        )
        for method, (marker, linestyle) in zip(names.quantized_methods, _QUANTIZED_STYLES, strict=False)
    ]
    handles.append(
        plt.Line2D(
            [],
            [],
            color=_SECONDARY_COLOR,
            marker=_BASELINE_MARKER,
            markersize=7,
            linestyle='none',
            label=names.method(BASELINE_METHOD),
        )
    )
    return handles


def _set_memory_axis(axis: plt.Axes, *, memory_gib: pd.Series) -> None:
    """Put memory on a log scale fitted to the data, with a tick at each power of two inside it."""
    low, high = memory_gib.min() / 1.15, memory_gib.max() * 1.15
    ticks = [tick for tick in _MEMORY_TICKS_GIB if low <= tick <= high]
    axis.set_xscale('log')
    axis.set_xlim(low, high)
    axis.set_xticks(ticks, labels=[str(tick) for tick in ticks])
    axis.minorticks_off()


def _style(macros_path: Path) -> dict[str, object]:
    """Return the matplotlib settings that make the figure match the paper's text."""
    return {
        'pgf.texsystem': 'pdflatex',
        'pgf.rcfonts': False,
        'pgf.preamble': '\n'.join([*_PAPER_FONT_PREAMBLE, rf'\input{{{macros_path.resolve().as_posix()}}}']),
        'font.family': 'serif',
        'font.size': _FONT_SIZE_PT,
        'axes.titlesize': _FONT_SIZE_PT,
        'axes.labelsize': _FONT_SIZE_PT,
        'legend.fontsize': _FONT_SIZE_PT,
        'xtick.labelsize': _FONT_SIZE_PT - 1,
        'ytick.labelsize': _FONT_SIZE_PT - 1,
        'text.color': _TEXT_COLOR,
        'axes.labelcolor': _TEXT_COLOR,
        'axes.titlecolor': _TEXT_COLOR,
        'xtick.color': _SECONDARY_COLOR,
        'ytick.color': _SECONDARY_COLOR,
        'xtick.major.size': 2.5,
        'ytick.major.size': 2.5,
    }


def _recede(axis: plt.Axes) -> None:
    """Make the grid and frame recede behind the data."""
    axis.grid(axis='y', color=_GRID_COLOR, linewidth=0.6)
    axis.set_axisbelow(True)
    for side in ('top', 'right'):
        axis.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        axis.spines[side].set_color(_SPINE_COLOR)
        axis.spines[side].set_linewidth(0.6)
