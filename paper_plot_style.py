"""Shared, adjustable plotting style for publication figures."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import numpy as np


mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


@dataclass(frozen=True)
class PaperPlotStyle:
    """Formatting parameters suitable for IEEE two-column papers.

    ``single_column_size`` and ``double_column_size`` are specified in inches.
    Change one object in the calling script to resize all generated figures.
    """

    single_column_size: tuple = (3.5, 2.55)
    double_column_size: tuple = (7.16, 4.8)
    label_size: float = 9.0
    tick_size: float = 9.0
    legend_size: float = 8.0
    title_size: float = 9.0
    annotation_size: float = 9.0
    line_width: float = 1.5
    reference_width: float = 1.0
    grid_alpha: float = 0.25
    dpi: int = 300
    output_formats: tuple = ("pdf", "png")
    line_styles: tuple = ("-", "--", "-.", ":")
    colors: tuple = (
        "#0072B2",  # blue
        "#D55E00",  # vermillion
        "#009E73",  # green
        "#000000",  # black
        "gray",
        "#CC79A7",  # purple
        "#E69F00",  # orange

    )

    def format_axis(self, ax, *, xlabel=None, ylabel=None, legend=False,
                    legend_kwargs=None, legend_loc="best", legend_ncol=1,
                    legend_handlelength=1.5, legend_handletextpad=0.5,
                    legend_columnspacing=0.8, legend_labelspacing=0.5,
                    legend_borderaxespad=0.5):
        if xlabel is not None:
            ax.set_xlabel(xlabel, fontsize=self.label_size)
        if ylabel is not None:
            ax.set_ylabel(ylabel, fontsize=self.label_size)
        ax.tick_params(axis="both", which="both", labelsize=self.tick_size)
        ax.grid(True, alpha=self.grid_alpha, linewidth=0.5)

        if legend:
            kwargs = {
                "fontsize": self.legend_size,
                "frameon": False,
                "loc": legend_loc,
                "ncol": legend_ncol,
                "handlelength": legend_handlelength,
                "handletextpad": legend_handletextpad,
                "columnspacing": legend_columnspacing,
                "labelspacing": legend_labelspacing,
                "borderaxespad": legend_borderaxespad,
            }
            if legend_kwargs:
                kwargs.update(legend_kwargs)
            ax.legend(**kwargs)

    def label_panels(self, axes):
        for index, ax in enumerate(axes):
            ax.text(
                0.01, 0.97, f"({chr(ord('a') + index)})",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=self.annotation_size, fontweight="bold",
            )

    def set_data_ylim(self, ax, visible, *, margin_fraction=0.1,
                      minimum_margin=0.1, u_margin=1, l_margin=1):
        """Fit an axis to finite data with an explicit vertical margin."""
        values = np.asarray(visible, dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return
        lower, upper = float(np.min(values)), float(np.max(values))
        margin = max(margin_fraction * (upper - lower), minimum_margin)
        ax.set_ylim(lower - margin * l_margin, upper + margin * u_margin)

    def save(self, fig, output_stem):
        """Save one figure in every configured format."""
        stem = Path(output_stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        for extension in self.output_formats:
            fig.savefig(
                stem.with_suffix(f".{extension}"), dpi=self.dpi,
                bbox_inches="tight", pad_inches=0.02,
            )


RAL_STYLE = PaperPlotStyle()
