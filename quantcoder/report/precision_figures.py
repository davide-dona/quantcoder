from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from quantcoder.model_variants import BASELINE_METHOD
from quantcoder.report.display import METHOD_NAMES, MODEL_NAMES, QUANTIZED_METHODS
from quantcoder.report.figure_style import (
    ERRORBAR_STYLE,
    METHOD_MARKER_SCALES,
    MODEL_COLORS,
    SECONDARY_COLOR,
    STYLE,
    TEXT_WIDTH_IN,
    method_handles,
    method_marker_style,
    style_axis,
)

# How far each method's points sit from the center of their bit width, so their intervals do not overlap.
_METHOD_OFFSETS = dict(zip(QUANTIZED_METHODS, [-0.12, 0.12], strict=True))


@dataclass(frozen=True, slots=True)
class _Measure:
    """One row of panels: the results column drawn, its y label, the factor it is displayed in, and whether its scale is logarithmic."""

    column: str
    label: str
    factor: float
    log_scale: bool = False


def plot_accuracy(results: pd.DataFrame, *, path: Path) -> None:
    """Draw each benchmark score's difference to BF16 against precision, one panel per base model and benchmark.

    A difference is the mean per-task difference to the base model's BF16, with its paired
    bootstrap interval, so BF16 is the line at zero.

    Args:
        results: One row per variant, with the columns of `VariantResults`.
        path: The `.pdf` file written.
    """
    measures = [
        _Measure("lcb_difference", "$\\Delta$ pass@1 (pp)", factor=100),
        _Measure("swe_difference", "$\\Delta$ resolved (pp)", factor=100),
    ]
    bits = _quantized_bits(results)
    with plt.rc_context(STYLE):
        figure, axes = _grid(
            measures=measures, precision_labels=[f"W{b}" for b in bits]
        )
        for row_axes, measure in zip(axes, measures, strict=True):
            for axis, base_model in zip(row_axes, MODEL_NAMES, strict=True):
                axis.axhline(0, color=SECONDARY_COLOR, linewidth=0.8, zorder=1)
                rows = results[results["base_model"] == base_model]
                for method in QUANTIZED_METHODS:
                    for position, bit_width in enumerate(bits):
                        _draw_variant(
                            axis,
                            variant=rows[
                                (rows["quantization_method"] == method)
                                & (rows["bits"] == bit_width)
                            ],
                            measure=measure,
                            x=position + _METHOD_OFFSETS[method],
                            method=method,
                        )
        handles = _accuracy_handles()
        figure.legend(handles=handles, loc="outside upper center", ncol=len(handles))
        figure.savefig(path)
        plt.close(figure)


def plot_fidelity(results: pd.DataFrame, *, path: Path) -> None:
    """Draw the KL divergence and top-1 agreement to BF16 on the held-out text against precision, one panel per base model and measure.

    Args:
        results: One row per variant, with the columns of `VariantResults`.
        path: The `.pdf` file written.
    """
    measures = [
        _Measure("kl_divergence", "KL divergence", factor=1, log_scale=True),
        _Measure("top1_agreement", "Top-1 agreement (%)", factor=100),
    ]
    bits = _quantized_bits(results)
    with plt.rc_context(STYLE):
        figure, axes = _grid(
            measures=measures, precision_labels=[f"W{b}" for b in bits]
        )
        for row_axes, measure in zip(axes, measures, strict=True):
            for axis, base_model in zip(row_axes, MODEL_NAMES, strict=True):
                rows = results[results["base_model"] == base_model]
                for method in QUANTIZED_METHODS:
                    for position, bit_width in enumerate(bits):
                        _draw_variant(
                            axis,
                            variant=rows[
                                (rows["quantization_method"] == method)
                                & (rows["bits"] == bit_width)
                            ],
                            measure=measure,
                            x=position + _METHOD_OFFSETS[method],
                            method=method,
                        )
        figure.legend(
            handles=method_handles(with_lines=False, with_baseline=False),
            loc="outside upper center",
            ncol=len(QUANTIZED_METHODS),
        )
        figure.savefig(path)
        plt.close(figure)


def _quantized_bits(results: pd.DataFrame) -> list[int]:
    """Return the bit widths of the quantized variants, from most to fewest."""
    bits = results.loc[~results["is_baseline"], "bits"].dropna().astype(int)
    return sorted(bits.unique(), reverse=True)


def _grid(
    *, measures: list[_Measure], precision_labels: list[str]
) -> tuple[plt.Figure, list[list[plt.Axes]]]:
    """Lay out one row of panels per measure and one column per base model, with precision as categories on x.

    Panels of one row share their y scale, so the base models compare directly.
    """
    figure, axes = plt.subplots(
        len(measures),
        len(MODEL_NAMES),
        figsize=(TEXT_WIDTH_IN, 1.5 * len(measures) + 0.35),
        sharex=True,
        sharey="row",
        layout="constrained",
        squeeze=False,
    )
    for row_index, (row_axes, measure) in enumerate(zip(axes, measures, strict=True)):
        row_axes[0].set_ylabel(measure.label)
        for axis, name in zip(row_axes, MODEL_NAMES.values(), strict=True):
            if row_index == 0:
                axis.set_title(name)
            if measure.log_scale:
                axis.set_yscale("log")
            axis.set_xticks(range(len(precision_labels)), labels=precision_labels)
            axis.set_xlim(-0.5, len(precision_labels) - 0.5)
            style_axis(axis)
    return figure, axes.tolist()


def _draw_variant(
    axis: plt.Axes,
    *,
    variant: pd.DataFrame,
    measure: _Measure,
    x: float,
    method: str,
) -> None:
    """Draw one quantized variant's value at `x`, with its interval when the measure has one."""
    if len(variant) == 0:
        return
    row = variant.iloc[0]
    color = MODEL_COLORS[row["base_model"]]
    value = row[measure.column] * measure.factor
    if f"{measure.column}_low" in row.index:
        axis.errorbar(
            x,
            value,
            yerr=[
                [value - row[f"{measure.column}_low"] * measure.factor],
                [row[f"{measure.column}_high"] * measure.factor - value],
            ],
            fmt="none",
            ecolor=color,
            zorder=2,
            **ERRORBAR_STYLE,
        )
    axis.scatter(
        x,
        value,
        s=20 * METHOD_MARKER_SCALES[method],
        zorder=3,
        **method_marker_style(method, color=color),
    )


def _accuracy_handles() -> list[plt.Artist]:
    """Return the legend entries of the accuracy figure: the methods, then the baseline's zero line."""
    return [
        *method_handles(with_lines=False, with_baseline=False),
        plt.Line2D(
            [],
            [],
            color=SECONDARY_COLOR,
            linewidth=0.8,
            label=METHOD_NAMES[BASELINE_METHOD],
        ),
    ]
