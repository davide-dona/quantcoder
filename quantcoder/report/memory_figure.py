from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from quantcoder.report.display import MODEL_NAMES, QUANTIZED_METHODS
from quantcoder.report.figure_style import (
    BASELINE_MARKER,
    ERRORBAR_STYLE,
    METHOD_LINESTYLES,
    METHOD_MARKER_SCALES,
    MODEL_COLORS,
    STYLE,
    TEXT_WIDTH_IN,
    grouped_handles,
    method_handles,
    method_marker_style,
    model_handles,
    style_axis,
)


def plot_scores_against_memory(results: pd.DataFrame, *, path: Path) -> None:
    """Draw each benchmark score, with its interval, against the memory a variant needs.

    One panel per benchmark. Each base model has one color and, per quantization method, one
    line from its fewest bits to its BF16 baseline.

    Args:
        results: One row per variant, with the columns of `VariantResults`.
        path: The `.pdf` file written.
    """
    # Each panel: the score column, whose interval columns end in `_low` and `_high`, the y label and the title.
    panels = [
        ("lcb_pass@1", "pass@1 (%)", "LiveCodeBench"),
        ("swe_resolved_rate", "Resolved (%)", "SWE-bench Verified"),
    ]
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(
            1, len(panels), figsize=(TEXT_WIDTH_IN, 2.1), layout="constrained"
        )
        for axis, (column, label, title) in zip(axes, panels, strict=True):
            for base_model in MODEL_NAMES:
                _draw_model(
                    axis,
                    rows=results[results["base_model"] == base_model],
                    column=column,
                    color=MODEL_COLORS[base_model],
                )
            axis.set_title(title)
            axis.set_ylabel(label)
            _set_memory_axis(axis, memory_gib=results["full_context_request_gib"])
            style_axis(axis)
        figure.supxlabel("Memory (GiB)")
        handles = grouped_handles(
            model_handles(), method_handles(with_lines=True, with_baseline=True)
        )
        figure.legend(handles=handles, loc="outside upper center", ncol=len(handles))
        figure.savefig(path)
        plt.close(figure)


def _draw_model(axis: plt.Axes, *, rows: pd.DataFrame, column: str, color: str) -> None:
    """Draw one base model: a line per quantization method that ends at the baseline, the intervals, then the baseline on top."""
    baseline = rows[rows["is_baseline"]]
    memory = rows["full_context_request_gib"]
    axis.errorbar(
        memory,
        rows[column] * 100,
        yerr=[
            (rows[column] - rows[f"{column}_low"]) * 100,
            (rows[f"{column}_high"] - rows[column]) * 100,
        ],
        fmt="none",
        ecolor=color,
        zorder=1,
        **ERRORBAR_STYLE,
    )
    for method in QUANTIZED_METHODS:
        variants = rows[rows["quantization_method"] == method].sort_values(
            "full_context_request_gib"
        )
        line = pd.concat([variants, baseline])
        axis.plot(
            line["full_context_request_gib"],
            line[column] * 100,
            color=color,
            linewidth=1.1,
            linestyle=METHOD_LINESTYLES[method],
            zorder=2,
        )
        axis.scatter(
            variants["full_context_request_gib"],
            variants[column] * 100,
            s=14 * METHOD_MARKER_SCALES[method],
            zorder=3,
            **method_marker_style(method, color=color),
        )
    axis.scatter(
        baseline["full_context_request_gib"],
        baseline[column] * 100,
        color=color,
        marker=BASELINE_MARKER,
        s=55,
        linewidths=0.0,
        zorder=4,
    )


def _set_memory_axis(axis: plt.Axes, *, memory_gib: pd.Series) -> None:
    """Put memory on a log scale fitted to the data, with a tick at each power of two inside it."""
    low, high = memory_gib.min() / 1.15, memory_gib.max() * 1.15
    ticks = [tick for tick in [1, 2, 4, 8, 16, 32, 64, 128] if low <= tick <= high]
    axis.set_xscale("log")
    axis.set_xlim(low, high)
    axis.set_xticks(ticks, labels=[str(tick) for tick in ticks])
    axis.minorticks_off()
