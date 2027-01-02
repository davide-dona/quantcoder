import dataclasses
import pathlib

import matplotlib.pyplot as plt
from matplotlib import patches

from quantcoder import variants
from quantcoder.report import names, results, statistics
from quantcoder.report.figures import style

# The opacity of the band of the equivalence margin, light enough to sit behind the intervals.
_MARGIN_ALPHA = 0.15


@dataclasses.dataclass(frozen=True, slots=True)
class _Metric:
    """One row of panels of a figure against precision.

    Attributes:
        values: The value of each quantized variant, keyed by the variant's name. An estimate is
            drawn with its interval.
        label: The label of the row's y axis.
        factor: The factor the value is displayed in, such as 100 for a share in percent.
        log_scale: Whether the y axis is logarithmic.
        equivalence_margin: For a difference to BF16, the half-width of the band around zero
            that counts as equivalent, in the units of the value. The panels then also draw the
            zero line. None for a metric that is not a difference.
    """

    values: dict[str, float | statistics.Estimate]
    label: str
    factor: float
    log_scale: bool = False
    equivalence_margin: float | None = None


def plot_accuracy_differences(
    variant_results: list[results.VariantResults],
    *,
    bootstrap: statistics.Bootstrap,
    equivalence_margin: float,
    path: pathlib.Path,
) -> None:
    """Draw the accuracy's difference to BF16 against precision, one panel per base model and benchmark.

    A difference is the mean per-task difference to the base model's BF16, with its paired
    bootstrap interval, so BF16 is the line at zero. A shaded band marks the equivalence
    margin: a variant whose interval lies inside it is equivalent to its BF16.

    Args:
        variant_results: Every variant.
        bootstrap: Estimates the intervals.
        equivalence_margin: The half-width of the band around zero, a share.
        path: The `.pdf` file written.
    """
    baseline_handle = plt.Line2D(
        [],
        [],
        color=style.SECONDARY_COLOR,
        linewidth=0.8,
        label=names.METHOD_NAMES[variants.BASELINE_METHOD],
    )
    margin_handle = patches.Patch(
        color=style.SECONDARY_COLOR,
        alpha=_MARGIN_ALPHA,
        linewidth=0.0,
        label=rf"Equivalence ($\pm${equivalence_margin * 100:g} pp)",
    )
    _plot_against_precision(
        variant_results,
        metrics=[
            _Metric(
                values={
                    result.variant.name: bootstrap.mean_difference(
                        result.accuracy[benchmark],
                        reference=result.baseline.accuracy[benchmark],
                    )
                    for result in variant_results
                    if result.baseline is not None
                },
                label=benchmark_name,
                factor=100,
                equivalence_margin=equivalence_margin,
            )
            for benchmark, benchmark_name in names.BENCHMARK_NAMES.items()
        ],
        legend_handles=[
            *style.method_handles(with_lines=False),
            baseline_handle,
            margin_handle,
        ],
        path=path,
        shared_label="$\\Delta$ accuracy (pp)",
    )


def plot_fidelity(
    variant_results: list[results.VariantResults], *, path: pathlib.Path
) -> None:
    """Draw the KL divergence and token flip rate to BF16 on the held-out text against precision, one panel per base model and metric.

    The KL divergence is drawn in thousandths of a nat, as in the fidelity table.

    Args:
        variant_results: Every variant.
        path: The `.pdf` file written.
    """
    _plot_against_precision(
        variant_results,
        metrics=[
            _Metric(
                values={
                    result.variant.name: result.fidelity["kl_divergence"]
                    for result in variant_results
                },
                label=names.METRIC_NAMES["kl_divergence"],
                factor=names.KL_DIVERGENCE_FACTOR,
                log_scale=True,
            ),
            _Metric(
                values={
                    result.variant.name: result.fidelity["token_flip_rate"]
                    for result in variant_results
                },
                label=f"{names.METRIC_NAMES['token_flip_rate']} (%)",
                factor=100,
            ),
        ],
        legend_handles=style.method_handles(with_lines=False),
        path=path,
    )


def _plot_against_precision(
    variant_results: list[results.VariantResults],
    *,
    metrics: list[_Metric],
    legend_handles: list[plt.Artist],
    path: pathlib.Path,
    shared_label: str | None = None,
) -> None:
    """Draw each quantized variant's metrics with precision as categories on x, one row of panels per metric and one column per base model.

    Panels of one row share their y scale, so the base models compare directly. At each bit
    width the methods sit side by side, so their intervals do not overlap.

    Args:
        variant_results: Every variant.
        metrics: The metrics drawn, from the top row down.
        legend_handles: The entries of the legend above the panels.
        path: The `.pdf` file written.
        shared_label: The label left of every row, when the rows draw the same quantity.
    """
    quantized = [result for result in variant_results if not result.variant.is_baseline]
    bit_widths = sorted(
        {result.variant.quantization.bits for result in quantized}, reverse=True
    )
    with style.paper_figure(
        path=path,
        height_in=1.5 * len(metrics) + 0.35,
        nrows=len(metrics),
        ncols=len(names.MODEL_NAMES),
        sharex=True,
        sharey="row",
        squeeze=False,
    ) as (figure, axes):
        for row_index, (row_axes, metric) in enumerate(zip(axes, metrics, strict=True)):
            row_axes[0].set_ylabel(metric.label)
            for axis, (base_model, model_name) in zip(
                row_axes, names.MODEL_NAMES.items(), strict=True
            ):
                if row_index == 0:
                    axis.set_title(model_name)
                _draw_panel(
                    axis,
                    variant_results=[
                        result
                        for result in quantized
                        if result.variant.base_model.name == base_model
                    ],
                    metric=metric,
                    color=style.MODEL_COLORS[base_model],
                    bit_widths=bit_widths,
                )
        if shared_label is not None:
            figure.supylabel(shared_label)
        figure.legend(
            handles=legend_handles,
            loc="outside upper center",
            ncol=len(legend_handles),
        )


def _draw_panel(
    axis: plt.Axes,
    *,
    variant_results: list[results.VariantResults],
    metric: _Metric,
    color: str,
    bit_widths: list[int],
) -> None:
    """Draw one metric of every quantized variant of one base model.

    Args:
        axis: The panel drawn on.
        variant_results: The base model's quantized variants.
        metric: The metric drawn.
        color: The base model's color.
        bit_widths: The bit widths on the x axis, from left to right.
    """
    if metric.log_scale:
        axis.set_yscale("log")
    axis.set_xticks(
        range(len(bit_widths)),
        labels=[names.precision_name(bits) for bits in bit_widths],
    )
    axis.set_xlim(-0.5, len(bit_widths) - 0.5)
    style.style_axis(axis)
    if metric.equivalence_margin is not None:
        _draw_equivalence_band(axis, margin=metric.equivalence_margin * metric.factor)
    for result in variant_results:
        quantization = result.variant.quantization
        # The methods sit side by side at each bit width, centered on its tick.
        method_index = names.QUANTIZED_METHODS.index(quantization.method)
        offset = 0.24 * (method_index - (len(names.QUANTIZED_METHODS) - 1) / 2)
        x = bit_widths.index(quantization.bits) + offset
        value = metric.values[result.variant.name]
        if isinstance(value, statistics.Estimate):
            style.draw_interval(
                axis, x=x, estimate=value, factor=metric.factor, color=color, zorder=2
            )
            value = value.value
        axis.scatter(
            x,
            value * metric.factor,
            zorder=3,
            **style.METHOD_STYLES[quantization.method].scatter_style(
                color=color, size=20
            ),
        )


def _draw_equivalence_band(axis: plt.Axes, *, margin: float) -> None:
    """Draw the line at zero, which is BF16, and the band of differences that count as equivalent to it.

    Args:
        axis: The panel drawn on.
        margin: The half-width of the band, in the units displayed.
    """
    axis.axhline(0, color=style.SECONDARY_COLOR, linewidth=0.8, zorder=1)
    axis.axhspan(
        -margin,
        margin,
        color=style.SECONDARY_COLOR,
        alpha=_MARGIN_ALPHA,
        linewidth=0.0,
        zorder=0,
    )
