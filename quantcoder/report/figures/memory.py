import pathlib
from collections.abc import Callable

import matplotlib.pyplot as plt

from quantcoder import variants
from quantcoder.report import names, statistics, summaries
from quantcoder.report.figures import style

# The BF16 baseline's marker, a star that stands out from the methods' markers.
_BASELINE_MARKER = "*"


def plot_scores_against_memory(
    variant_summaries: list[summaries.VariantSummary], *, path: pathlib.Path
) -> None:
    """Draw the accuracy on each benchmark, with its interval, against the memory a variant needs.

    One panel per benchmark. Each base model has one color and, per quantization method, one
    line from its fewest bits to its BF16 baseline.

    Args:
        variant_summaries: Every variant.
        path: The `.pdf` file written.
    """
    panels = {
        "livecodebench": lambda summary: summary.livecodebench.accuracy,
        "swe_bench": lambda summary: summary.swe_bench.accuracy,
    }
    with style.paper_figure(path=path, height_in=2.1, nrows=1, ncols=len(panels)) as (
        figure,
        axes,
    ):
        for axis, (benchmark, accuracy) in zip(axes, panels.items(), strict=True):
            for base_model in names.MODEL_NAMES:
                _draw_model(
                    axis,
                    variant_summaries=[
                        summary
                        for summary in variant_summaries
                        if summary.variant.base_model.name == base_model
                    ],
                    accuracy=accuracy,
                    color=style.MODEL_COLORS[base_model],
                )
            axis.set_title(names.BENCHMARK_NAMES[benchmark])
            _set_memory_axis(
                axis, memory_gib=[summary.memory_gib for summary in variant_summaries]
            )
            style.style_axis(axis)
        figure.supxlabel("Memory (GiB)")
        figure.supylabel(f"{names.METRIC_NAMES['accuracy']} (%)")
        baseline_handle = plt.Line2D(
            [],
            [],
            color=style.SECONDARY_COLOR,
            marker=_BASELINE_MARKER,
            markersize=7,
            markeredgewidth=0.0,
            linestyle="none",
            label=names.METHOD_NAMES[variants.BASELINE_METHOD],
        )
        # An empty entry sets the base models apart from the methods.
        spacer = plt.Line2D([], [], linestyle="none", label=" ")
        handles = [
            *style.model_handles(),
            spacer,
            *style.method_handles(with_lines=True),
            baseline_handle,
        ]
        figure.legend(handles=handles, loc="outside upper center", ncol=len(handles))


def _draw_model(
    axis: plt.Axes,
    *,
    variant_summaries: list[summaries.VariantSummary],
    accuracy: Callable[[summaries.VariantSummary], statistics.Estimate],
    color: str,
) -> None:
    """Draw one base model: the intervals, a line per quantization method that ends at the baseline, then the baseline on top.

    Args:
        axis: The panel drawn on.
        variant_summaries: The base model's variants.
        accuracy: Gives a variant's accuracy on the panel's benchmark.
        color: The base model's color.
    """
    for summary in variant_summaries:
        style.draw_interval(
            axis,
            x=summary.memory_gib,
            estimate=accuracy(summary),
            factor=100,
            color=color,
            zorder=1,
        )
    baselines = [
        summary for summary in variant_summaries if summary.variant.is_baseline
    ]
    for method in names.QUANTIZED_METHODS:
        quantized = sorted(
            (
                summary
                for summary in variant_summaries
                if summary.variant.quantization.method == method
            ),
            key=lambda summary: summary.memory_gib,
        )
        line = [*quantized, *baselines]
        axis.plot(
            [summary.memory_gib for summary in line],
            [accuracy(summary).value * 100 for summary in line],
            color=color,
            linewidth=1.1,
            linestyle=style.METHOD_STYLES[method].linestyle,
            zorder=2,
        )
        axis.scatter(
            [summary.memory_gib for summary in quantized],
            [accuracy(summary).value * 100 for summary in quantized],
            zorder=3,
            **style.METHOD_STYLES[method].scatter_style(color=color, size=14),
        )
    axis.scatter(
        [summary.memory_gib for summary in baselines],
        [accuracy(summary).value * 100 for summary in baselines],
        color=color,
        marker=_BASELINE_MARKER,
        s=55,
        linewidths=0.0,
        zorder=4,
    )


def _set_memory_axis(axis: plt.Axes, *, memory_gib: list[float]) -> None:
    """Put memory on a log scale fitted to the data, with a tick at each power of two inside it.

    Args:
        axis: The panel whose x axis is set.
        memory_gib: The memory of every variant drawn, in GiB.
    """
    low, high = min(memory_gib) / 1.15, max(memory_gib) * 1.15
    ticks = [tick for tick in [1, 2, 4, 8, 16, 32, 64, 128] if low <= tick <= high]
    axis.set_xscale("log")
    axis.set_xlim(low, high)
    axis.set_xticks(ticks, labels=[str(tick) for tick in ticks])
