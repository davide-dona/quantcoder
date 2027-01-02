import dataclasses
import pathlib

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import patches

from quantcoder import model_variants
from quantcoder.report import names
from quantcoder.report.figures import style

# The opacity of the band of the equivalence margin, light enough to sit behind the intervals.
_MARGIN_ALPHA = 0.15


@dataclasses.dataclass(frozen=True, slots=True)
class _Metric:
    """One row of panels of a figure against precision.

    Attributes:
        frame: One row per variant, with the identity columns and `column`.
        column: The column of `frame` drawn.
        label: The label of the row's y axis.
        factor: The factor the value is displayed in, such as 100 for a share in percent.
        log_scale: Whether the y axis is logarithmic.
        equivalence_margin: For a difference to BF16, the half-width of the band around zero
            that counts as equivalent, in the units of `column`. The panels then also draw the
            zero line and the interval in `<column>_low` and `<column>_high`. None for a
            metric that is not a difference.
    """

    frame: pd.DataFrame
    column: str
    label: str
    factor: float
    log_scale: bool = False
    equivalence_margin: float | None = None


def plot_scores(
    *,
    livecodebench: pd.DataFrame,
    swe_bench: pd.DataFrame,
    equivalence_margin: float,
    path: pathlib.Path,
) -> None:
    """Draw the accuracy's difference to BF16 against precision, one panel per base model and benchmark.

    A difference is the mean per-task difference to the base model's BF16, with its paired
    bootstrap interval, so BF16 is the line at zero. A shaded band marks the equivalence
    margin: a variant whose interval lies inside it is equivalent to its BF16.

    Args:
        livecodebench: Every variant's LiveCodeBench metrics, with the paired difference
            of the accuracy.
        swe_bench: Every variant's SWE-bench metrics, with the paired difference of the
            accuracy.
        equivalence_margin: The half-width of the band around zero, a share.
        path: The `.pdf` file written.
    """
    baseline_handle = plt.Line2D(
        [],
        [],
        color=style.SECONDARY_COLOR,
        linewidth=0.8,
        label=names.METHOD_NAMES[model_variants.BASELINE_METHOD],
    )
    margin_handle = patches.Patch(
        color=style.SECONDARY_COLOR,
        alpha=_MARGIN_ALPHA,
        linewidth=0.0,
        label=rf"Equivalence ($\pm${equivalence_margin * 100:g} pp)",
    )
    _plot_against_precision(
        metrics=[
            _Metric(
                frame=livecodebench,
                column="accuracy_difference",
                label=names.BENCHMARK_NAMES["livecodebench"],
                factor=100,
                equivalence_margin=equivalence_margin,
            ),
            _Metric(
                frame=swe_bench,
                column="accuracy_difference",
                label=names.BENCHMARK_NAMES["swe_bench"],
                factor=100,
                equivalence_margin=equivalence_margin,
            ),
        ],
        legend_handles=[
            *style.method_handles(with_lines=False),
            baseline_handle,
            margin_handle,
        ],
        path=path,
        shared_label="$\\Delta$ accuracy (pp)",
    )


def plot_fidelity(fidelity: pd.DataFrame, *, path: pathlib.Path) -> None:
    """Draw the KL divergence and token flip rate to BF16 on the held-out text against precision, one panel per base model and metric.

    The KL divergence is drawn in thousandths of a nat, as in the fidelity table.

    Args:
        fidelity: Every variant's fidelity metrics.
        path: The `.pdf` file written.
    """
    _plot_against_precision(
        metrics=[
            _Metric(
                frame=fidelity,
                column="kl_divergence",
                label=names.METRIC_NAMES["kl_divergence"],
                factor=1e3,
                log_scale=True,
            ),
            _Metric(
                frame=fidelity,
                column="token_flip_rate",
                label=f"{names.METRIC_NAMES['token_flip_rate']} (%)",
                factor=100,
            ),
        ],
        legend_handles=style.method_handles(with_lines=False),
        path=path,
    )


def _plot_against_precision(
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
        metrics: The metrics drawn, from the top row down.
        legend_handles: The entries of the legend above the panels.
        path: The `.pdf` file written.
        shared_label: The label left of every row, when the rows draw the same quantity.
    """
    bit_widths = sorted(
        {
            int(bits)
            for metric in metrics
            for bits in metric.frame.loc[~metric.frame["is_baseline"], "bits"].dropna()
        },
        reverse=True,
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
                    axis, metric=metric, base_model=base_model, bit_widths=bit_widths
                )
        if shared_label is not None:
            figure.supylabel(shared_label)
        figure.legend(
            handles=legend_handles,
            loc="outside upper center",
            ncol=len(legend_handles),
        )


def _draw_panel(
    axis: plt.Axes, *, metric: _Metric, base_model: str, bit_widths: list[int]
) -> None:
    """Draw one metric of every quantized variant of one base model.

    Args:
        axis: The panel drawn on.
        metric: The metric drawn.
        base_model: The base model whose variants are drawn.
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
    rows = metric.frame[metric.frame["base_model"] == base_model]
    for method_index, method in enumerate(names.QUANTIZED_METHODS):
        # The methods sit side by side at each bit width, centered on its tick.
        offset = 0.24 * (method_index - (len(names.QUANTIZED_METHODS) - 1) / 2)
        for position, bits in enumerate(bit_widths):
            _draw_variant(
                axis,
                variant=rows[
                    (rows["quantization_method"] == method) & (rows["bits"] == bits)
                ],
                metric=metric,
                method_style=style.METHOD_STYLES[method],
                x=position + offset,
                color=style.MODEL_COLORS[base_model],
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


def _draw_variant(
    axis: plt.Axes,
    *,
    variant: pd.DataFrame,
    metric: _Metric,
    method_style: style.MethodStyle,
    x: float,
    color: str,
) -> None:
    """Draw one quantized variant's value at `x`, with its interval when the metric is a difference to BF16.

    Args:
        axis: The panel drawn on.
        variant: The variant's row, or no row when the variant has no results.
        metric: The metric drawn.
        method_style: How the variant's quantization method is drawn.
        x: Where the point sits on the x axis.
        color: The color of the variant's base model.
    """
    if len(variant) == 0:
        return
    value = variant[metric.column] * metric.factor
    if metric.equivalence_margin is not None:
        style.draw_interval(
            axis,
            x=x,
            value=value,
            low=variant[f"{metric.column}_low"] * metric.factor,
            high=variant[f"{metric.column}_high"] * metric.factor,
            color=color,
            zorder=2,
        )
    axis.scatter(x, value, zorder=3, **method_style.scatter_style(color=color, size=20))
