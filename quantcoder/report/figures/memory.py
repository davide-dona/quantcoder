import pathlib

import matplotlib.pyplot as plt

from quantcoder import variants
from quantcoder.report import names, results, statistics
from quantcoder.report.figures import style

# The BF16 baseline's marker, a star that stands out from the methods' markers.
_BASELINE_MARKER = "*"


def plot_accuracy_against_memory(
    variant_results: list[results.VariantResults],
    *,
    bootstrap: statistics.Bootstrap,
    path: pathlib.Path,
) -> None:
    """Draw the accuracy on each benchmark, with its interval, against the memory a variant needs.

    One panel per benchmark. Each base model has one color and, per quantization method, one
    line from its fewest bits to its BF16 baseline.

    Args:
        variant_results: Every variant.
        bootstrap: Estimates the intervals.
        path: The `.pdf` file written.
    """
    with style.paper_figure(
        path=path, height_in=2.1, nrows=1, ncols=len(names.BENCHMARK_NAMES)
    ) as (figure, axes):
        for axis, (benchmark, benchmark_name) in zip(
            axes, names.BENCHMARK_NAMES.items(), strict=True
        ):
            accuracy = {
                result.variant.name: bootstrap.mean(result.accuracy[benchmark])
                for result in variant_results
            }
            for base_model in names.MODEL_NAMES:
                _draw_model(
                    axis,
                    variant_results=[
                        result
                        for result in variant_results
                        if result.variant.base_model.name == base_model
                    ],
                    accuracy=accuracy,
                    color=style.MODEL_COLORS[base_model],
                )
            axis.set_title(benchmark_name)
            _set_memory_axis(
                axis, memory_gib=[result.memory_gib for result in variant_results]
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
    variant_results: list[results.VariantResults],
    accuracy: dict[str, statistics.Estimate],
    color: str,
) -> None:
    """Draw one base model: the intervals, a line per quantization method that ends at the baseline, then the baseline on top.

    Args:
        axis: The panel drawn on.
        variant_results: The base model's variants.
        accuracy: The accuracy on the panel's benchmark, keyed by the variant's name.
        color: The base model's color.
    """
    for result in variant_results:
        style.draw_interval(
            axis,
            x=result.memory_gib,
            estimate=accuracy[result.variant.name],
            factor=100,
            color=color,
            zorder=1,
        )
    baselines = [result for result in variant_results if result.variant.is_baseline]
    for method in names.QUANTIZED_METHODS:
        quantized = sorted(
            (
                result
                for result in variant_results
                if result.variant.quantization.method == method
            ),
            key=lambda result: result.memory_gib,
        )
        line = [*quantized, *baselines]
        axis.plot(
            [result.memory_gib for result in line],
            [accuracy[result.variant.name].value * 100 for result in line],
            color=color,
            linewidth=1.1,
            linestyle=style.METHOD_STYLES[method].linestyle,
            zorder=2,
        )
        axis.scatter(
            [result.memory_gib for result in quantized],
            [accuracy[result.variant.name].value * 100 for result in quantized],
            zorder=3,
            **style.METHOD_STYLES[method].scatter_style(color=color, size=14),
        )
    axis.scatter(
        [result.memory_gib for result in baselines],
        [accuracy[result.variant.name].value * 100 for result in baselines],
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
