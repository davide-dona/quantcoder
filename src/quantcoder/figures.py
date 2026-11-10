import math
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

_SURFACE = '#fcfcfb'
_TEXT = '#0b0b0b'
_TEXT_SECONDARY = '#52514e'
_GRID = '#e4e3de'
_REFERENCE = '#8a8983'
# A method keeps its color and marker in every figure.
_METHOD_STYLE = {
    'rtn': {'color': '#2a78d6', 'marker': 'o', 'label': 'RTN'},
    'gptq': {'color': '#eb6834', 'marker': 's', 'label': 'GPTQ'},
    'awq': {'color': '#1baf7a', 'marker': '^', 'label': 'AWQ'},
}
_DODGE = {'rtn': -0.14, 'gptq': 0.0, 'awq': 0.14}

plt.rcParams.update(
    {
        'figure.facecolor': _SURFACE,
        'axes.facecolor': _SURFACE,
        'savefig.facecolor': _SURFACE,
        'text.color': _TEXT,
        'axes.labelcolor': _TEXT_SECONDARY,
        'axes.edgecolor': _GRID,
        'axes.titlesize': 10,
        'axes.titleweight': 'bold',
        'axes.titlelocation': 'left',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'axes.grid.axis': 'y',
        'axes.axisbelow': True,
        'grid.color': _GRID,
        'grid.linewidth': 0.8,
        'xtick.color': _TEXT_SECONDARY,
        'ytick.color': _TEXT_SECONDARY,
        'xtick.major.size': 0,
        'ytick.major.size': 0,
        'font.size': 9,
        'legend.frameon': False,
        'lines.linewidth': 2,
        'lines.markersize': 7,
        'lines.markeredgecolor': _SURFACE,
        'lines.markeredgewidth': 1.5,
    }
)


def plot_pass_at_1_by_precision(benchmarks: pd.DataFrame, *, path: Path) -> None:
    """Draw pass@1 against weight precision, one panel per benchmark and model, one line per method.

    The bf16 score of each panel is a horizontal line with its interval as a band.
    """
    benchmark_names = list(benchmarks['benchmark'].unique())
    model_names = list(benchmarks['model'].unique())
    figure, grid = plt.subplots(
        len(benchmark_names),
        len(model_names),
        figsize=(4.2 * len(model_names), 3.1 * len(benchmark_names)),
        sharey=True,
        squeeze=False,
    )
    for row, benchmark in enumerate(benchmark_names):
        for column, model in enumerate(model_names):
            axes = grid[row][column]
            panel = benchmarks[(benchmarks['benchmark'] == benchmark) & (benchmarks['model'] == model)]
            reference = panel[panel['variant'] == 'bf16'].iloc[0]
            axes.axhspan(reference['pass_at_1_low'], reference['pass_at_1_high'], color=_REFERENCE, alpha=0.15, lw=0)
            axes.axhline(reference['pass_at_1'], color=_REFERENCE, linewidth=1.5)
            _plot_methods_by_precision(
                axes, panel, value='pass_at_1', low='pass_at_1_low', high='pass_at_1_high'
            )
            axes.set_title(f'{model} on {benchmark}')
            axes.set_ylim(0, 1)
            if row == len(benchmark_names) - 1:
                axes.set_xlabel('weight precision (bits)')
            if column == 0:
                axes.set_ylabel('pass@1')
    handles = _method_handles(benchmarks) + [Line2D([], [], color=_REFERENCE, linewidth=1.5, label='bf16')]
    _save_with_legend(figure, handles, path=path)


def plot_pass_at_1_by_size(benchmarks: pd.DataFrame, *, path: Path) -> None:
    """Draw pass@1 against the size of the weights on disk, one panel per benchmark.

    All models share a panel, so a small model at high precision can be compared with a
    large model at low precision of the same size. Line style tells the models apart.
    """
    benchmark_names = list(benchmarks['benchmark'].unique())
    model_names = list(benchmarks['model'].unique())
    line_styles = dict(zip(model_names, ['-', '--', ':', '-.']))
    figure, grid = plt.subplots(
        1, len(benchmark_names), figsize=(4.6 * len(benchmark_names), 3.4), sharey=True, squeeze=False
    )
    for axes, benchmark in zip(grid[0], benchmark_names):
        panel = benchmarks[benchmarks['benchmark'] == benchmark]
        for model in model_names:
            variants = panel[panel['model'] == model].sort_values('weight_gb')
            reference = variants[variants['variant'] == 'bf16']
            axes.plot(reference['weight_gb'], reference['pass_at_1'], marker='D', color=_REFERENCE, linestyle='none')
            for method, style in _METHOD_STYLE.items():
                points = variants[variants['method'] == method]
                axes.plot(
                    points['weight_gb'],
                    points['pass_at_1'],
                    color=style['color'],
                    marker=style['marker'],
                    linestyle=line_styles[model],
                )
        axes.set_xscale('log')
        ticks = _powers_of_two_spanning(panel['weight_gb'].min(), panel['weight_gb'].max())
        axes.set_xticks(ticks, [f'{tick:g}' for tick in ticks])
        axes.minorticks_off()
        axes.set_title(benchmark)
        axes.set_ylim(0, 1)
        axes.set_xlabel('weights on disk (GB, log scale)')
    grid[0][0].set_ylabel('pass@1')
    handles = (
        _method_handles(benchmarks)
        + [Line2D([], [], color=_REFERENCE, marker='D', linestyle='none', label='bf16')]
        + [Line2D([], [], color=_TEXT_SECONDARY, linestyle=line_styles[model], label=model) for model in model_names]
    )
    _save_with_legend(figure, handles, path=path)


def plot_kl_divergence_by_precision(fidelity: pd.DataFrame, *, path: Path) -> None:
    """Draw the KL divergence from the bf16 model against weight precision, one panel per model."""
    model_names = list(fidelity['model'].unique())
    figure, grid = plt.subplots(1, len(model_names), figsize=(4.2 * len(model_names), 3.1), sharey=True, squeeze=False)
    for axes, model in zip(grid[0], model_names):
        _plot_methods_by_precision(
            axes,
            fidelity[fidelity['model'] == model],
            value='kl_divergence',
            low='kl_divergence_low',
            high='kl_divergence_high',
        )
        axes.set_yscale('log')
        axes.set_title(model)
        axes.set_xlabel('weight precision (bits)')
    grid[0][0].set_ylabel('KL from bf16 (nats per token, log scale)')
    _save_with_legend(figure, _method_handles(fidelity), path=path)


def _plot_methods_by_precision(axes: Axes, panel: pd.DataFrame, *, value: str, low: str, high: str) -> None:
    """Draw one line per method over the bit widths present, most precise first, with interval bars."""
    bit_widths = sorted(panel.loc[panel['method'] != 'none', 'num_bits'].unique(), reverse=True)
    position = {num_bits: index for index, num_bits in enumerate(bit_widths)}
    for method, style in _METHOD_STYLE.items():
        points = panel[panel['method'] == method].sort_values('num_bits', ascending=False)
        if points.empty:
            continue
        axes.errorbar(
            [position[num_bits] + _DODGE[method] for num_bits in points['num_bits']],
            points[value],
            yerr=[points[value] - points[low], points[high] - points[value]],
            color=style['color'],
            marker=style['marker'],
            elinewidth=1,
        )
    axes.set_xticks(range(len(bit_widths)), [str(num_bits) for num_bits in bit_widths])


def _powers_of_two_spanning(low: float, high: float) -> list[float]:
    return [2.0**exponent for exponent in range(math.floor(math.log2(low)), math.ceil(math.log2(high)) + 1)]


def _method_handles(table: pd.DataFrame) -> list[Line2D]:
    return [
        Line2D([], [], color=style['color'], marker=style['marker'], label=style['label'])
        for method, style in _METHOD_STYLE.items()
        if (table['method'] == method).any()
    ]


def _save_with_legend(figure: plt.Figure, handles: list[Line2D], *, path: Path) -> None:
    figure.legend(handles=handles, loc='lower center', ncols=len(handles), bbox_to_anchor=(0.5, 1.0))
    figure.tight_layout()
    figure.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(figure)
