import dataclasses
import pathlib

import matplotlib.pyplot as plt
import pandas as pd

from quantcoder import model_variants
from quantcoder.report import names
from quantcoder.report.figures import style

# The BF16 baseline's marker, a star that stands out from the methods' markers.
_BASELINE_MARKER = "*"


@dataclasses.dataclass(frozen=True, slots=True)
class _Panel:
    """One benchmark's panel."""

    # One row per variant, with the identity columns and `column`.
    frame: pd.DataFrame
    # The score drawn, a share drawn in percent with the interval in `<column>_low` and
    # `<column>_high`.
    column: str
    label: str
    title: str


def plot_scores_against_memory(
    *,
    memory: pd.DataFrame,
    livecodebench: pd.DataFrame,
    swe_bench: pd.DataFrame,
    path: pathlib.Path,
) -> None:
    """Draw each benchmark score, with its interval, against the memory a variant needs.

    One panel per benchmark. Each base model has one color and, per quantization method, one
    line from its fewest bits to its BF16 baseline.

    Args:
        memory: Every served variant's memory metrics.
        livecodebench: Every variant's LiveCodeBench metrics, with the interval of pass@1.
        swe_bench: Every variant's SWE-bench metrics, with the interval of the resolved rate.
        path: The `.pdf` file written.
    """
    panels = [
        _Panel(
            frame=livecodebench,
            column="pass@1",
            label="pass@1 (%)",
            title="LiveCodeBench",
        ),
        _Panel(
            frame=swe_bench,
            column="resolved_rate",
            label="Resolved (%)",
            title="SWE-bench Verified Mini",
        ),
    ]
    with style.paper_figure(path=path, height_in=2.1, nrows=1, ncols=len(panels)) as (
        figure,
        axes,
    ):
        for axis, panel in zip(axes, panels, strict=True):
            frame = panel.frame.merge(
                memory[["variant", "full_context_request_gib"]], on="variant"
            )
            for base_model in names.MODEL_NAMES:
                _draw_model(
                    axis,
                    rows=frame[frame["base_model"] == base_model],
                    column=panel.column,
                    color=style.MODEL_COLORS[base_model],
                )
            axis.set_title(panel.title)
            axis.set_ylabel(panel.label)
            # Every panel spans every served variant, so the panels share one x range.
            _set_memory_axis(axis, memory_gib=memory["full_context_request_gib"])
            style.style_axis(axis)
        figure.supxlabel("Memory (GiB)")
        baseline_handle = plt.Line2D(
            [],
            [],
            color=style.SECONDARY_COLOR,
            marker=_BASELINE_MARKER,
            markersize=7,
            markeredgewidth=0.0,
            linestyle="none",
            label=names.METHOD_NAMES[model_variants.BASELINE_METHOD],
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


def _draw_model(axis: plt.Axes, *, rows: pd.DataFrame, column: str, color: str) -> None:
    """Draw one base model: the intervals, a line per quantization method that ends at the baseline, then the baseline on top.

    Args:
        axis: The panel drawn on.
        rows: The base model's variants.
        column: The score drawn, a share.
        color: The base model's color.
    """
    baseline = rows[rows["is_baseline"]]
    style.draw_interval(
        axis,
        x=rows["full_context_request_gib"],
        value=rows[column] * 100,
        low=rows[f"{column}_low"] * 100,
        high=rows[f"{column}_high"] * 100,
        color=color,
        zorder=1,
    )
    for method in names.QUANTIZED_METHODS:
        variants = rows[rows["quantization_method"] == method].sort_values(
            "full_context_request_gib"
        )
        line = pd.concat([variants, baseline])
        axis.plot(
            line["full_context_request_gib"],
            line[column] * 100,
            color=color,
            linewidth=1.1,
            linestyle=style.METHOD_STYLES[method].linestyle,
            zorder=2,
        )
        axis.scatter(
            variants["full_context_request_gib"],
            variants[column] * 100,
            zorder=3,
            **style.METHOD_STYLES[method].scatter_style(color=color, size=14),
        )
    axis.scatter(
        baseline["full_context_request_gib"],
        baseline[column] * 100,
        color=color,
        marker=_BASELINE_MARKER,
        s=55,
        linewidths=0.0,
        zorder=4,
    )


def _set_memory_axis(axis: plt.Axes, *, memory_gib: pd.Series) -> None:
    """Put memory on a log scale fitted to the data, with a tick at each power of two inside it.

    Args:
        axis: The panel whose x axis is set.
        memory_gib: The memory of every variant drawn, in GiB.
    """
    low, high = memory_gib.min() / 1.15, memory_gib.max() * 1.15
    ticks = [tick for tick in [1, 2, 4, 8, 16, 32, 64, 128] if low <= tick <= high]
    axis.set_xscale("log")
    axis.set_xlim(low, high)
    axis.set_xticks(ticks, labels=[str(tick) for tick in ticks])
