import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from quantcoder.model_variants import BASELINE_METHOD
from quantcoder.report.display import METHOD_NAMES, MODEL_NAMES, QUANTIZED_METHODS

# One color per base model, in the order of `MODEL_NAMES`: matplotlib's first three default colors.
MODEL_COLORS = dict(zip(MODEL_NAMES, ["#1f77b4", "#ff7f0e", "#2ca02c"], strict=True))
# Each quantization method keeps one marker, one fill and one dash pattern in every figure:
# GPTQ is a filled circle on a solid line, AWQ a hollow square on a dashed line.
METHOD_MARKERS = dict(zip(QUANTIZED_METHODS, ["o", "s"], strict=True))
METHOD_FILLED = dict(zip(QUANTIZED_METHODS, [True, False], strict=True))
METHOD_LINESTYLES = dict(zip(QUANTIZED_METHODS, ["-", (0, (3.5, 1.5))], strict=True))
# A square covers more of its box than a circle, so it is drawn smaller to look the same size.
METHOD_MARKER_SCALES = dict(zip(QUANTIZED_METHODS, [1.0, 0.8], strict=True))
BASELINE_MARKER = "*"
# Ink for text and frames, and for marks that carry no identity, such as reference lines.
TEXT_COLOR = "#222222"
SECONDARY_COLOR = "#666666"
GRID_COLOR = "#e5e5e5"
# How every confidence interval is drawn: a thin capless bar in its point's color.
ERRORBAR_STYLE = {"elinewidth": 0.8, "capsize": 0.0}
# The edge of a marker, which keeps a hollow marker legible over its interval.
MARKER_EDGE_WIDTH = 0.9
# NeurIPS sets its text 5.5 in wide. Figures are saved at this width and included unscaled,
# so their font sizes are the sizes printed.
TEXT_WIDTH_IN = 5.5

# The paper sets 10 pt Times with 9 pt captions, and figure text sits a little below the
# captions. STIX ships with matplotlib and matches Times.
_FONT_SIZE = 8
STYLE = {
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
    "text.color": TEXT_COLOR,
    "axes.labelcolor": TEXT_COLOR,
    "axes.edgecolor": TEXT_COLOR,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": TEXT_COLOR,
    "ytick.color": TEXT_COLOR,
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
    "lines.markeredgewidth": MARKER_EDGE_WIDTH,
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


def style_axis(axis: plt.Axes, *, grid_axis: str = "y") -> None:
    """Draw light solid grid lines behind the data of a panel, drop minor ticks, and label log axes with plain numbers.

    Call it after setting the panel's scales, since a log scale brings back minor ticks and
    labels its ticks as powers of ten.

    Args:
        axis: The panel styled.
        grid_axis: Which axis gets grid lines, `x`, `y` or `both`.
    """
    axis.grid(axis=grid_axis, color=GRID_COLOR, linewidth=0.6)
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


def grouped_handles(*groups: list[plt.Artist]) -> list[plt.Artist]:
    """Join groups of legend entries into one row, with an empty entry between groups to set them apart.

    Args:
        groups: The entries of each group, such as the base models and the methods.

    Returns:
        list[plt.Artist]: The entries, for a legend with one column per entry.
    """
    spacer = plt.Line2D([], [], linestyle="none", label=" ")
    handles = []
    for index, group in enumerate(groups):
        if index > 0:
            handles.append(spacer)
        handles.extend(group)
    return handles


def method_marker_style(method: str, *, color: str) -> dict:
    """Return the scatter keywords that draw a method's marker in `color`.

    Args:
        method: The quantization method, a key of `METHOD_MARKERS`.
        color: The color of the base model drawn.

    Returns:
        dict: The `marker`, `facecolors`, `edgecolors` and `linewidths` keywords of `Axes.scatter`.
    """
    return {
        "marker": METHOD_MARKERS[method],
        # A hollow marker is filled white, so the interval behind it does not show through.
        "facecolors": color if METHOD_FILLED[method] else "white",
        "edgecolors": color,
        "linewidths": MARKER_EDGE_WIDTH,
    }


def model_handles() -> list[plt.Artist]:
    """Return a legend entry per base model, a line of its color.

    Returns:
        list[plt.Artist]: The entries, in the order of `MODEL_NAMES`.
    """
    return [
        plt.Line2D([], [], color=MODEL_COLORS[base_model], linewidth=1.5, label=name)
        for base_model, name in MODEL_NAMES.items()
    ]


def method_handles(*, with_lines: bool, with_baseline: bool) -> list[plt.Artist]:
    """Return a legend entry per quantization method, its marker in neutral ink.

    Args:
        with_lines: Whether each method's entry also shows its dash pattern, for figures that
            join a method's points with a line.
        with_baseline: Whether a last entry shows the BF16 baseline's star.

    Returns:
        list[plt.Artist]: The entries, in the order of `QUANTIZED_METHODS`.
    """
    handles = [
        plt.Line2D(
            [],
            [],
            color=SECONDARY_COLOR,
            linewidth=1.0 if with_lines else 0.0,
            linestyle=METHOD_LINESTYLES[method] if with_lines else "none",
            marker=METHOD_MARKERS[method],
            markersize=4.5 * METHOD_MARKER_SCALES[method] ** 0.5,
            markerfacecolor=SECONDARY_COLOR if METHOD_FILLED[method] else "white",
            markeredgecolor=SECONDARY_COLOR,
            markeredgewidth=MARKER_EDGE_WIDTH,
            label=METHOD_NAMES[method],
        )
        for method in QUANTIZED_METHODS
    ]
    if with_baseline:
        handles.append(
            plt.Line2D(
                [],
                [],
                color=SECONDARY_COLOR,
                marker=BASELINE_MARKER,
                markersize=7,
                markeredgewidth=0.0,
                linestyle="none",
                label=METHOD_NAMES[BASELINE_METHOD],
            )
        )
    return handles
