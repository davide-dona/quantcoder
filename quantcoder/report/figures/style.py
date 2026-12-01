from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_hex
from matplotlib.ticker import FuncFormatter

from quantcoder.report.names import METHOD_NAMES, MODEL_NAMES, QUANTIZED_METHODS

# One color per base model, matplotlib's default colors in the order of the base models.
MODEL_COLORS = {
    base_model: to_hex(color)
    for base_model, color in zip(
        MODEL_NAMES, plt.get_cmap("tab10").colors, strict=False
    )
}
# Ink for marks that carry no identity, such as reference lines and legend markers.
SECONDARY_COLOR = "#666666"
# The edge of a marker, which keeps a hollow marker legible over its interval.
_MARKER_EDGE_WIDTH = 0.9
# Ink for text and frames.
_TEXT_COLOR = "#222222"
# The paper sets 10 pt Times with 9 pt captions, and figure text sits a little below the
# captions. STIX ships with matplotlib and matches Times.
_FONT_SIZE = 8
_STYLE = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "font.size": _FONT_SIZE,
    "axes.titlesize": _FONT_SIZE,
    "axes.titlepad": 4,
    "axes.labelsize": _FONT_SIZE,
    "axes.labelpad": 2,
    "figure.labelsize": _FONT_SIZE,
    "legend.fontsize": _FONT_SIZE,
    "xtick.labelsize": _FONT_SIZE - 1,
    "ytick.labelsize": _FONT_SIZE - 1,
    "text.color": _TEXT_COLOR,
    "axes.labelcolor": _TEXT_COLOR,
    "axes.edgecolor": _TEXT_COLOR,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": _TEXT_COLOR,
    "ytick.color": _TEXT_COLOR,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "xtick.minor.visible": False,
    "ytick.minor.visible": False,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "lines.markeredgewidth": _MARKER_EDGE_WIDTH,
    "legend.frameon": False,
    "legend.handlelength": 1.8,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.2,
    "legend.borderaxespad": 0.2,
    "figure.constrained_layout.h_pad": 0.03,
    "figure.constrained_layout.w_pad": 0.03,
    # Crop the PDF to its content. Include it at its natural size, without a `width`, so its
    # text prints at the sizes set here.
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.01,
}


@dataclass(frozen=True, slots=True)
class MethodStyle:
    """How a quantization method's points and lines are drawn, the same in every figure."""

    marker: str
    # A hollow marker is filled white, so the interval behind it does not show through.
    filled: bool
    linestyle: str | tuple[float, tuple[float, float]]
    # A square covers more of its box than a circle, so it is drawn smaller to look the same size.
    marker_scale: float

    def scatter_style(self, *, color: str, size: float) -> dict:
        """Return the scatter keywords that draw the method's marker in `color`.

        Args:
            color: The color of the base model drawn.
            size: The marker's area in points squared, before the method's scale.

        Returns:
            dict: The `marker`, `s`, `facecolors`, `edgecolors` and `linewidths` keywords of
                `Axes.scatter`.
        """
        return {
            "marker": self.marker,
            "s": size * self.marker_scale,
            "facecolors": color if self.filled else "white",
            "edgecolors": color,
            "linewidths": _MARKER_EDGE_WIDTH,
        }

    def legend_handle(self, *, label: str, with_line: bool) -> plt.Artist:
        """Return a legend entry of the method's marker in neutral ink.

        Args:
            label: The method's name in the legend.
            with_line: Whether the entry also shows the method's dash pattern, for figures that
                join a method's points with a line.

        Returns:
            plt.Artist: The entry.
        """
        return plt.Line2D(
            [],
            [],
            color=SECONDARY_COLOR,
            linewidth=1.0 if with_line else 0.0,
            linestyle=self.linestyle if with_line else "none",
            marker=self.marker,
            markersize=4.5 * self.marker_scale**0.5,
            markerfacecolor=SECONDARY_COLOR if self.filled else "white",
            markeredgecolor=SECONDARY_COLOR,
            markeredgewidth=_MARKER_EDGE_WIDTH,
            label=label,
        )


# GPTQ is a filled circle on a solid line, AWQ a hollow square on a dashed line.
METHOD_STYLES = {
    "gptq": MethodStyle(marker="o", filled=True, linestyle="-", marker_scale=1.0),
    "awq": MethodStyle(
        marker="s", filled=False, linestyle=(0, (3.5, 1.5)), marker_scale=0.8
    ),
}


@contextmanager
def paper_figure(
    *, path: Path, height_in: float, nrows: int, ncols: int, **subplot_kwargs
) -> Iterator[tuple[plt.Figure, np.ndarray]]:
    """Open a figure as wide as the paper's text in the paper's style, and save it to `path` when the block completes.

    Figures are saved at the text's width and included unscaled, so their font sizes are the
    sizes printed.

    Args:
        path: The `.pdf` file written.
        height_in: The figure's height in inches.
        nrows: The number of rows of panels.
        ncols: The number of columns of panels.
        **subplot_kwargs: Further keywords of `plt.subplots`, such as `sharey`.

    Returns:
        Iterator[tuple[plt.Figure, np.ndarray]]: The figure and its panels, to draw on inside
            the block.
    """
    # NeurIPS sets its text 5.5 in wide.
    text_width_in = 5.5
    with plt.rc_context(_STYLE):
        figure, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(text_width_in, height_in),
            layout="constrained",
            **subplot_kwargs,
        )
        try:
            yield figure, axes
            figure.savefig(path)
        finally:
            plt.close(figure)


def style_axis(axis: plt.Axes) -> None:
    """Draw light solid horizontal grid lines behind the data of a panel, drop minor ticks, and label log axes with plain numbers.

    Call it after setting the panel's scales, since a log scale brings back minor ticks and
    labels its ticks as powers of ten.

    Args:
        axis: The panel styled.
    """
    axis.grid(axis="y", color="#e5e5e5", linewidth=0.6)
    axis.set_axisbelow(True)
    axis.minorticks_off()
    for scaled_axis, scale in [
        (axis.xaxis, axis.get_xscale()),
        (axis.yaxis, axis.get_yscale()),
    ]:
        if scale == "log":
            scaled_axis.set_major_formatter(
                FuncFormatter(lambda value, _: f"{value:g}")
            )


def draw_interval(
    axis: plt.Axes,
    *,
    x: float | pd.Series,
    value: pd.Series,
    low: pd.Series,
    high: pd.Series,
    color: str,
    zorder: float,
) -> None:
    """Draw confidence intervals as thin capless bars in their points' color.

    Args:
        axis: The panel drawn on.
        x: Where each point sits on the x axis.
        value: Each point's value, as displayed.
        low: Each interval's lower bound, in the units of `value`.
        high: Each interval's upper bound, in the units of `value`.
        color: The color of the base model drawn.
        zorder: The drawing order, under the points' markers.
    """
    axis.errorbar(
        x,
        value,
        yerr=[value - low, high - value],
        fmt="none",
        ecolor=color,
        zorder=zorder,
        elinewidth=0.8,
        capsize=0.0,
    )


def model_handles() -> list[plt.Artist]:
    """Return a legend entry per base model, a line of its color.

    Returns:
        list[plt.Artist]: The entries, in the order of the base models in every table.
    """
    return [
        plt.Line2D([], [], color=MODEL_COLORS[base_model], linewidth=1.5, label=name)
        for base_model, name in MODEL_NAMES.items()
    ]


def method_handles(*, with_lines: bool) -> list[plt.Artist]:
    """Return a legend entry per quantization method, its marker in neutral ink.

    Args:
        with_lines: Whether each entry also shows the method's dash pattern, for figures that
            join a method's points with a line.

    Returns:
        list[plt.Artist]: The entries, in the order of the methods in every table.
    """
    return [
        METHOD_STYLES[method].legend_handle(
            label=METHOD_NAMES[method], with_line=with_lines
        )
        for method in QUANTIZED_METHODS
    ]
