from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from quantcoder.model_variants import BASELINE_METHOD
from quantcoder.report.display import METHOD_NAMES, MODEL_NAMES, QUANTIZED_METHODS

# One color per base model, in the order of `MODEL_NAMES`.
_MODEL_COLORS = ["#257de0", "#f47230", "#00b894"]
# Each quantization method, in display order, keeps one marker and one dash pattern.
_QUANTIZED_STYLES = [("o", "-"), ("s", (0, (3, 1.5))), ("^", ":")]
_BASELINE_MARKER = "*"
_SECONDARY_COLOR = "#666666"


def plot_scores_against_memory(results: pd.DataFrame, *, path: Path) -> None:
    """Draw each benchmark score and the held-out perplexity against the memory a variant needs.

    One panel per measure. Each base model has one color and, per quantization method, one
    line from its fewest bits to its BF16 baseline.

    Args:
        results: One row per variant, with the columns of `VARIANT_RESULTS_COLUMNS`.
        path: The `.pdf` file written.
    """
    # Each panel: the results column, the factor it is displayed in, the y label and the title.
    panels = [
        ("lcb_pass@1", 100, "pass@1 (%)", "LiveCodeBench"),
        ("swe_resolved", 100, "Resolved (%)", "SWE-bench Verified"),
        ("perplexity", 1, "Perplexity", "Held-out code"),
    ]
    with plt.rc_context(_STYLE):
        # NeurIPS sets its text 5.5 in wide.
        figure, axes = plt.subplots(
            1, len(panels), figsize=(5.5, 2.0), layout="constrained"
        )
        for axis, (column, factor, label, title) in zip(axes, panels, strict=True):
            for base_model, color in zip(MODEL_NAMES, _MODEL_COLORS, strict=True):
                _draw_model(
                    axis,
                    rows=results[results["base_model"] == base_model],
                    column=column,
                    factor=factor,
                    color=color,
                )
            axis.set_title(title)
            axis.set_ylabel(label)
            _set_memory_axis(axis, memory_gib=results["full_context_request_gib"])
            _recede(axis)
        figure.supxlabel("Memory (GiB)")
        figure.legend(
            handles=_legend_handles(),
            loc="outside upper center",
            ncol=len(MODEL_NAMES) + len(QUANTIZED_METHODS) + 1,
            frameon=False,
            handlelength=1.6,
            columnspacing=1.4,
        )
        figure.savefig(path)
        plt.close(figure)


def _draw_model(
    axis: plt.Axes, *, rows: pd.DataFrame, column: str, factor: float, color: str
) -> None:
    """Draw one base model: a line per quantization method that ends at the baseline, then the baseline on top."""
    baseline = rows[rows["is_baseline"]]
    for method, (marker, linestyle) in zip(
        QUANTIZED_METHODS, _QUANTIZED_STYLES, strict=False
    ):
        variants = rows[rows["quantization_method"] == method].sort_values(
            "full_context_request_gib"
        )
        line = pd.concat([variants, baseline])
        axis.plot(
            line["full_context_request_gib"],
            line[column] * factor,
            color=color,
            linewidth=1.0,
            linestyle=linestyle,
            zorder=2,
        )
        axis.scatter(
            variants["full_context_request_gib"],
            variants[column] * factor,
            color=color,
            marker=marker,
            s=14,
            edgecolors="white",
            linewidths=0.6,
            zorder=3,
        )
    axis.scatter(
        baseline["full_context_request_gib"],
        baseline[column] * factor,
        color=color,
        marker=_BASELINE_MARKER,
        s=48,
        edgecolors="white",
        linewidths=0.6,
        zorder=4,
    )


def _legend_handles() -> list[plt.Artist]:
    """Return the legend entries: one color per base model, then one marker per method and the baseline's."""
    handles = [
        plt.Line2D([], [], color=color, linewidth=1.0, label=name)
        for name, color in zip(MODEL_NAMES.values(), _MODEL_COLORS, strict=True)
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
            markeredgecolor="white",
            markeredgewidth=0.6,
            label=METHOD_NAMES[method],
        )
        for method, (marker, linestyle) in zip(
            QUANTIZED_METHODS, _QUANTIZED_STYLES, strict=False
        )
    ]
    handles.append(
        plt.Line2D(
            [],
            [],
            color=_SECONDARY_COLOR,
            marker=_BASELINE_MARKER,
            markersize=7,
            linestyle="none",
            label=METHOD_NAMES[BASELINE_METHOD],
        )
    )
    return handles


def _set_memory_axis(axis: plt.Axes, *, memory_gib: pd.Series) -> None:
    """Put memory on a log scale fitted to the data, with a tick at each power of two inside it."""
    low, high = memory_gib.min() / 1.15, memory_gib.max() * 1.15
    ticks = [tick for tick in [1, 2, 4, 8, 16, 32, 64, 128] if low <= tick <= high]
    axis.set_xscale("log")
    axis.set_xlim(low, high)
    axis.set_xticks(ticks, labels=[str(tick) for tick in ticks])
    axis.minorticks_off()


def _recede(axis: plt.Axes) -> None:
    """Make the grid and frame recede behind the data."""
    axis.grid(axis="y", color="#e4e3df", linewidth=0.6)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color("#b5b4ae")
        axis.spines[side].set_linewidth(0.6)


# The paper sets 10 pt Times, and figure text sits a little below its 9 pt captions. STIX
# ships with matplotlib and matches Times.
_FONT_SIZE = 8
_TEXT_COLOR = "#191919"
_STYLE = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "font.size": _FONT_SIZE,
    "axes.titlesize": _FONT_SIZE,
    "axes.labelsize": _FONT_SIZE,
    "figure.labelsize": _FONT_SIZE,
    "legend.fontsize": _FONT_SIZE,
    "xtick.labelsize": _FONT_SIZE - 1,
    "ytick.labelsize": _FONT_SIZE - 1,
    "text.color": _TEXT_COLOR,
    "axes.labelcolor": _TEXT_COLOR,
    "axes.titlecolor": _TEXT_COLOR,
    "xtick.color": _SECONDARY_COLOR,
    "ytick.color": _SECONDARY_COLOR,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
}
