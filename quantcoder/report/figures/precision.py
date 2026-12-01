from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from quantcoder.model_variants import BASELINE_METHOD
from quantcoder.report.figures.style import (
    METHOD_STYLES,
    MODEL_COLORS,
    SECONDARY_COLOR,
    MethodStyle,
    draw_interval,
    method_handles,
    paper_figure,
    style_axis,
)
from quantcoder.report.names import (
    METHOD_NAMES,
    MODEL_NAMES,
    QUANTIZED_METHODS,
    precision_name,
)
from quantcoder.report.results.variant_results import VariantResults


@dataclass(frozen=True, slots=True)
class _Measure:
    """One row of panels of a figure against precision."""

    # The column of `VariantResults` drawn.
    column: str
    label: str
    # The factor the value is displayed in, such as 100 for a share in percent.
    factor: float
    # Whether the panels draw the interval in `<column>_low` and `<column>_high`.
    with_interval: bool = False
    log_scale: bool = False
    # The value of the BF16 baseline, drawn as a horizontal line, when the measure is relative to it.
    baseline_value: float | None = None


def plot_accuracy(results: VariantResults, *, path: Path) -> None:
    """Draw each benchmark score's difference to BF16 against precision, one panel per base model and benchmark.

    A difference is the mean per-task difference to the base model's BF16, with its paired
    bootstrap interval, so BF16 is the line at zero.

    Args:
        results: Every variant's measures.
        path: The `.pdf` file written.
    """
    baseline_handle = plt.Line2D(
        [],
        [],
        color=SECONDARY_COLOR,
        linewidth=0.8,
        label=METHOD_NAMES[BASELINE_METHOD],
    )
    _plot_against_precision(
        results,
        measures=[
            _Measure(
                column="lcb_difference",
                label="$\\Delta$ pass@1 (pp)",
                factor=100,
                with_interval=True,
                baseline_value=0,
            ),
            _Measure(
                column="swe_difference",
                label="$\\Delta$ resolved (pp)",
                factor=100,
                with_interval=True,
                baseline_value=0,
            ),
        ],
        legend_handles=[*method_handles(with_lines=False), baseline_handle],
        path=path,
    )


def plot_fidelity(results: VariantResults, *, path: Path) -> None:
    """Draw the KL divergence and top-1 agreement to BF16 on the held-out text against precision, one panel per base model and measure.

    Args:
        results: Every variant's measures.
        path: The `.pdf` file written.
    """
    _plot_against_precision(
        results,
        measures=[
            _Measure(
                column="kl_divergence", label="KL divergence", factor=1, log_scale=True
            ),
            _Measure(column="top1_agreement", label="Top-1 agreement (%)", factor=100),
        ],
        legend_handles=method_handles(with_lines=False),
        path=path,
    )


def _plot_against_precision(
    results: VariantResults,
    *,
    measures: list[_Measure],
    legend_handles: list[plt.Artist],
    path: Path,
) -> None:
    """Draw each quantized variant's measures with precision as categories on x, one row of panels per measure and one column per base model.

    Panels of one row share their y scale, so the base models compare directly. At each bit
    width the methods sit side by side, so their intervals do not overlap.

    Args:
        results: Every variant's measures.
        measures: The measures drawn, from the top row down.
        legend_handles: The entries of the legend above the panels.
        path: The `.pdf` file written.
    """
    frame = results.frame
    bits = sorted(
        frame.loc[~frame["is_baseline"], "bits"].dropna().astype(int).unique(),
        reverse=True,
    )
    # The methods sit side by side at each bit width, centered on its tick.
    method_offsets = {
        method: 0.24 * (index - (len(QUANTIZED_METHODS) - 1) / 2)
        for index, method in enumerate(QUANTIZED_METHODS)
    }
    with paper_figure(
        path=path,
        height_in=1.5 * len(measures) + 0.35,
        nrows=len(measures),
        ncols=len(MODEL_NAMES),
        sharex=True,
        sharey="row",
        squeeze=False,
    ) as (figure, axes):
        for row_index, (row_axes, measure) in enumerate(
            zip(axes, measures, strict=True)
        ):
            row_axes[0].set_ylabel(measure.label)
            for axis, (base_model, model_name) in zip(
                row_axes, MODEL_NAMES.items(), strict=True
            ):
                if row_index == 0:
                    axis.set_title(model_name)
                if measure.log_scale:
                    axis.set_yscale("log")
                axis.set_xticks(
                    range(len(bits)), labels=[precision_name(b) for b in bits]
                )
                axis.set_xlim(-0.5, len(bits) - 0.5)
                style_axis(axis)
                if measure.baseline_value is not None:
                    axis.axhline(
                        measure.baseline_value,
                        color=SECONDARY_COLOR,
                        linewidth=0.8,
                        zorder=1,
                    )
                rows = frame[frame["base_model"] == base_model]
                for method in QUANTIZED_METHODS:
                    for position, bit_width in enumerate(bits):
                        _draw_variant(
                            axis,
                            variant=rows[
                                (rows["quantization_method"] == method)
                                & (rows["bits"] == bit_width)
                            ],
                            measure=measure,
                            method_style=METHOD_STYLES[method],
                            x=position + method_offsets[method],
                            color=MODEL_COLORS[base_model],
                        )
        figure.legend(
            handles=legend_handles,
            loc="outside upper center",
            ncol=len(legend_handles),
        )


def _draw_variant(
    axis: plt.Axes,
    *,
    variant: pd.DataFrame,
    measure: _Measure,
    method_style: MethodStyle,
    x: float,
    color: str,
) -> None:
    """Draw one quantized variant's value at `x`, with its interval when the measure has one.

    Args:
        axis: The panel drawn on.
        variant: The variant's row, or no row when the variant has no results.
        measure: The measure drawn.
        method_style: How the variant's quantization method is drawn.
        x: Where the point sits on the x axis.
        color: The color of the variant's base model.
    """
    if len(variant) == 0:
        return
    value = variant[measure.column] * measure.factor
    if measure.with_interval:
        draw_interval(
            axis,
            x=x,
            value=value,
            low=variant[f"{measure.column}_low"] * measure.factor,
            high=variant[f"{measure.column}_high"] * measure.factor,
            color=color,
            zorder=2,
        )
    axis.scatter(x, value, zorder=3, **method_style.scatter_style(color=color, size=20))
