from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from quantcoder.model_variants import BASELINE_METHOD  # noqa: E402

# A quantization method keeps one color and one marker in every figure.
QUANTIZATION_METHOD_STYLES = {
    'gptq': {'color': '#2a78d6', 'marker': 'o', 'label': 'GPTQ'},
    'awq': {'color': '#eb6834', 'marker': 's', 'label': 'AWQ'},
}
BASELINE_STYLE = {'color': '#6b6b66', 'linestyle': '--', 'linewidth': 1.5, 'label': 'BF16'}
BASE_MODEL_MARKERS = {'qwen3.5-4b': 'o', 'qwen3.5-9b': 's', 'qwen3.5-27b': 'D'}


def plot_against_bits(results: pd.DataFrame, *, score: str, label: str, path: Path) -> None:
    """Draw a score against the bit width, one panel per base model, one line per quantization method.

    The BF16 baseline is drawn as a reference line.

    Args:
        results: One row per variant with `base_model`, `quantization_method`, `bits` and the `score` column.
        score: The column drawn.
        label: The y-axis label.
        path: The image file written.
    """
    base_models = sorted(results['base_model'].unique(), key=_base_model_size)
    figure, axes = plt.subplots(1, len(base_models), figsize=(3.2 * len(base_models), 3.0), sharey=True, squeeze=False)
    for axis, base_model in zip(axes[0], base_models, strict=True):
        rows = results[results['base_model'] == base_model]
        baseline = rows[rows['quantization_method'] == BASELINE_METHOD]
        if not baseline.empty:
            axis.axhline(baseline[score].iloc[0], **BASELINE_STYLE)
        for quantization_method, style in QUANTIZATION_METHOD_STYLES.items():
            line = rows[rows['quantization_method'] == quantization_method].sort_values('bits')
            axis.plot(
                line['bits'].astype(int),
                line[score],
                color=style['color'],
                marker=style['marker'],
                markersize=6,
                linewidth=2,
                label=style['label'],
            )
        axis.set_title(base_model)
        axis.set_xlabel('bit width')
        axis.set_xticks(sorted(results['bits'].dropna().astype(int).unique()))
        _recede(axis)
    axes[0][0].set_ylabel(label)
    axes[0][-1].legend(frameon=False)
    _save(figure, path)


def plot_against_memory(results: pd.DataFrame, *, memory: pd.DataFrame, score: str, label: str, path: Path) -> None:
    """Draw a score against the memory a variant needs, every variant of every base model on one plot.

    Args:
        results: One row per variant with `variant`, `base_model`, `quantization_method` and the `score` column.
        memory: One row per variant with `weight_gib` and `cache_gib`.
        score: The column drawn.
        label: The y-axis label.
        path: The image file written.
    """
    points = results.merge(memory[['variant', 'weight_gib', 'cache_gib']], on='variant')
    points['total_gib'] = points['weight_gib'] + points['cache_gib']
    figure, axis = plt.subplots(figsize=(5.5, 3.8))
    for quantization_method in [BASELINE_METHOD, *QUANTIZATION_METHOD_STYLES]:
        color = (
            BASELINE_STYLE['color']
            if quantization_method == BASELINE_METHOD
            else QUANTIZATION_METHOD_STYLES[quantization_method]['color']
        )
        name = (
            BASELINE_STYLE['label']
            if quantization_method == BASELINE_METHOD
            else QUANTIZATION_METHOD_STYLES[quantization_method]['label']
        )
        for base_model, marker in BASE_MODEL_MARKERS.items():
            rows = points[(points['quantization_method'] == quantization_method) & (points['base_model'] == base_model)]
            axis.scatter(
                rows['total_gib'], rows[score], color=color, marker=marker, s=48, edgecolors='white', linewidths=1.5
            )
        axis.scatter([], [], color=color, marker='o', s=48, label=name)
    for base_model, marker in BASE_MODEL_MARKERS.items():
        axis.scatter([], [], color='none', edgecolors='#6b6b66', marker=marker, s=48, label=base_model)
    axis.set_xlabel('weights + 64k-token cache (GiB)')
    axis.set_ylabel(label)
    axis.legend(frameon=False, fontsize=8, ncol=2)
    _recede(axis)
    _save(figure, path)


def _base_model_size(base_model: str) -> float:
    """Return a base model's parameter count in billions, read from its name such as `qwen3.5-27b`."""
    return float(base_model.rsplit('-', 1)[-1].removesuffix('b'))


def _recede(axis: plt.Axes) -> None:
    """Make the grid and frame recede behind the data."""
    axis.grid(axis='y', color='#e4e3df', linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ('top', 'right'):
        axis.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        axis.spines[side].set_color('#b5b4ae')


def _save(figure: plt.Figure, path: Path) -> None:
    """Write a figure and release its memory."""
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)
