"""Matplotlib helpers for a compact house style for scientific figures.

The numbers are the defaults of a preferred look, not journal rules: an
explicit instruction or a target journal's stated requirement overrides them.

Dependencies: NumPy and Matplotlib. Pillow, which Matplotlib installs, is used
only to read the size of a raster file. The helpers rely on
`matplotlib.colormaps` and `Figure.draw_without_rendering`; if
`hasattr(matplotlib, "colormaps")` is false, the installed Matplotlib is too
old for them.

Put this folder on `sys.path`, or copy the file next to the plotting code:

    from house_style import apply_style, figure_size, save_publication_figure
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal, Sequence

import numpy as np
import matplotlib as mpl
from cycler import cycler
from matplotlib.colors import (
    BoundaryNorm,
    Colormap,
    ListedColormap,
    LogNorm,
    Normalize,
    PowerNorm,
    SymLogNorm,
    TwoSlopeNorm,
)
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

try:
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
    import matplotlib.font_manager as fm
except Exception:  # pragma: no cover - some distributions package mpl_toolkits separately
    AnchoredSizeBar = None
    fm = None

__all__ = [
    # constants
    "MM_PER_IN",
    "SINGLE_COLUMN_WIDTH_MM",
    "DOUBLE_COLUMN_WIDTH_MM",
    "SINGLE_COLUMN_WIDTH_IN",
    "DOUBLE_COLUMN_WIDTH_IN",
    "LATEX_TEXT_WIDTH_IN",
    "PALETTE",
    "FIG_SIZES",
    "BASE_TYPOGRAPHY_RCPARAMS",
    "PANEL_LABEL_FONTSIZE_PT",
    "IMAGE_ANNOTATION_FONTSIZE_PT",
    "MIN_FINAL_FONTSIZE_PT",
    "MAX_FINAL_FONTSIZE_PT",
    "MIN_FINAL_LINEWIDTH_PT",
    "RASTER_DPI",
    "CANVAS_OVERFLOW_TOLERANCE_IN",
    "SEMANTICS",
    "BINARY_MASK_BOUNDARIES",
    "PlotSemantic",
    # style
    "style_rcparams",
    "apply_style",
    "typography_rcparams",
    "typography_scale",
    # size
    "column_width",
    "figure_size",
    "matched_figure_width",
    "matched_figure_size",
    # color limits and normalization
    "robust_limits",
    "positive_floor",
    "make_norm",
    "semantic_cmap_norm",
    "extent_from_centers",
    # axes furniture
    "polish_axis",
    "add_colorbar",
    "add_panel_label",
    "panel_label_fontsize",
    "add_scalebar",
    # export
    "save_publication_figure",
    "figure_overflow_in",
    "exported_size_mm",
]

FigurePreset = Literal["single", "one_half", "double", "square_single", "tall_single", "wide_double"]
NormKind = Literal["linear", "log", "power", "symlog", "twoslope", "boundary", "cyclic", "auto"]
NonPositive = Literal["clip", "mask", "raise"]

MM_PER_IN = 25.4
SINGLE_COLUMN_WIDTH_MM = 88.0
DOUBLE_COLUMN_WIDTH_MM = 180.0
SINGLE_COLUMN_WIDTH_IN = SINGLE_COLUMN_WIDTH_MM / MM_PER_IN
DOUBLE_COLUMN_WIDTH_IN = DOUBLE_COLUMN_WIDTH_MM / MM_PER_IN
MIN_FINAL_LINEWIDTH_PT = 1.0

# Color cycle of the style, in order of use.
PALETTE: list[str] = [
    "#1B3B6F",  # deep blue
    "#D55E00",  # orange
    "#007C73",  # teal
    "#B2479A",  # magenta
    "#C99A00",  # gold
    "#4D4D4D",  # dark gray
    "#56B4E9",  # sky blue
    "#000000",  # black
]

# Preset figure sizes in inches, `(width, height)`.
FIG_SIZES: dict[str, tuple[float, float]] = {
    "single": (SINGLE_COLUMN_WIDTH_IN, SINGLE_COLUMN_WIDTH_IN * 0.72),
    "one_half": (5.2, 3.2),
    "double": (DOUBLE_COLUMN_WIDTH_IN, DOUBLE_COLUMN_WIDTH_IN * 0.64),
    "square_single": (SINGLE_COLUMN_WIDTH_IN, SINGLE_COLUMN_WIDTH_IN),
    "tall_single": (SINGLE_COLUMN_WIDTH_IN, SINGLE_COLUMN_WIDTH_IN * 1.2),
    "wide_double": (DOUBLE_COLUMN_WIDTH_IN, DOUBLE_COLUMN_WIDTH_IN * 0.445),
}

# Assumed LaTeX `\textwidth` when the document's real value is unknown.
LATEX_TEXT_WIDTH_IN = 6.5

# Font sizes at final figure size. Generate the figure at the width it will be
# displayed at, so these values are used unchanged and nothing rescales them.
BASE_TYPOGRAPHY_RCPARAMS: dict[str, float] = {
    "font.size": 8.0,
    "axes.labelsize": 7.0,
    "axes.titlesize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 8.0,
}

PANEL_LABEL_FONTSIZE_PT = 8.0
IMAGE_ANNOTATION_FONTSIZE_PT = 7.0
MIN_FINAL_FONTSIZE_PT = 5.0
MAX_FINAL_FONTSIZE_PT = 8.0
RASTER_DPI = 600

# Content further than this outside the canvas triggers a warning on export.
CANVAS_OVERFLOW_TOLERANCE_IN = 0.01

# File extensions that name a figure format. Only these are treated as an
# extension at the end of an output name; ".65" in "lens_NA0.65" is not one.
_RASTER_FORMATS = frozenset({"png", "tif", "tiff", "jpg", "jpeg", "webp"})
_VECTOR_FORMATS = frozenset({"pdf", "svg", "svgz", "eps", "ps", "pgf"})
_FIGURE_FORMATS = _RASTER_FORMATS | _VECTOR_FORMATS


def column_width(column: Literal["single", "double"]) -> float:
    """Return the default column width in inches (88 mm single, 180 mm double).

    Pass a different width to the plotting call when the target differs.
    """
    if column == "single":
        return SINGLE_COLUMN_WIDTH_IN
    if column == "double":
        return DOUBLE_COLUMN_WIDTH_IN
    raise ValueError("column must be 'single' or 'double'.")


def figure_size(preset: FigurePreset = "single", aspect: float | None = None) -> tuple[float, float]:
    """Return a preset figure size in inches (see `FIG_SIZES`).

    `aspect` replaces the preset height with `width * aspect`.
    """
    width, height = FIG_SIZES[preset]
    if aspect is not None:
        height = width * float(aspect)
    return width, height


def matched_figure_width(
    *,
    latex_width_fraction: float = 1.0,
    text_width_in: float = LATEX_TEXT_WIDTH_IN,
    final_width_in: float | None = None,
) -> float:
    """Return the width, in inches, the figure will be displayed at in LaTeX.

    Use it as the `figsize` width so the exported file already has its display
    width and LaTeX does not rescale the typography. The width is
    `final_width_in` when given, otherwise `text_width_in * latex_width_fraction`
    (`\\includegraphics[width=0.7\\textwidth]` is a fraction of 0.7). For a
    multi-panel figure this is the width of the whole figure.
    """
    if final_width_in is not None:
        width = float(final_width_in)
    else:
        width = float(text_width_in) * float(latex_width_fraction)
    if width <= 0:
        raise ValueError("The display width must be positive.")
    return width


def matched_figure_size(
    *,
    aspect: float,
    latex_width_fraction: float = 1.0,
    text_width_in: float = LATEX_TEXT_WIDTH_IN,
    final_width_in: float | None = None,
) -> tuple[float, float]:
    """Return `(width, width * aspect)` matched to the LaTeX display width."""
    width = matched_figure_width(
        latex_width_fraction=latex_width_fraction,
        text_width_in=text_width_in,
        final_width_in=final_width_in,
    )
    return width, width * float(aspect)


def typography_scale(
    total_width_in: float,
    *,
    latex_width_fraction: float = 1.0,
    text_width_in: float = LATEX_TEXT_WIDTH_IN,
    final_width_in: float | None = None,
) -> float:
    """Return `generated_width / display_width` for a figure LaTeX will rescale.

    `total_width_in` is the generated width of the whole figure, not of one
    panel. Font sizes are set in generated-figure coordinates, so multiplying
    them by this factor keeps the displayed sizes at their targets.

    Prefer generating at the display width (see `matched_figure_width`), which
    makes the factor 1. Use the factor only for a script that must keep a
    generated width different from its display width.
    """
    width = float(total_width_in)
    if width <= 0:
        raise ValueError("Generated figure width must be positive.")
    display_width = matched_figure_width(
        latex_width_fraction=latex_width_fraction,
        text_width_in=text_width_in,
        final_width_in=final_width_in,
    )
    return width / display_width


def typography_rcparams(
    total_width_in: float | None = None,
    *,
    latex_width_fraction: float = 1.0,
    text_width_in: float = LATEX_TEXT_WIDTH_IN,
    final_width_in: float | None = None,
) -> dict[str, float]:
    """Return the font-size rcParams of the style.

    Without `total_width_in` these are the final-size targets: 8 pt base,
    title and legend, 7 pt axis and tick labels. With `total_width_in` (the
    generated width of the whole figure) every size is multiplied by
    `typography_scale(...)`, so the text still has the target size after LaTeX
    rescales the figure to its display width.
    """
    sizes = dict(BASE_TYPOGRAPHY_RCPARAMS)
    if total_width_in is None:
        return sizes
    scale = typography_scale(
        total_width_in,
        latex_width_fraction=latex_width_fraction,
        text_width_in=text_width_in,
        final_width_in=final_width_in,
    )
    return {key: value * scale for key, value in sizes.items()}


def style_rcparams(
    *,
    total_width_in: float | None = None,
    latex_width_fraction: float = 1.0,
    text_width_in: float = LATEX_TEXT_WIDTH_IN,
    final_width_in: float | None = None,
) -> dict[str, object]:
    """Return the rcParams of the house style.

    The sizing arguments are passed to `typography_rcparams`; leave them out
    for a figure generated at its display width.

    `savefig.bbox` is "standard": exports keep the exact canvas size, so a
    figure created 88 mm wide is saved 88 mm wide. Cropping with
    `bbox_inches="tight"` is an explicit per-call choice; `savefig.pad_inches`
    only applies then.
    """
    typography = typography_rcparams(
        total_width_in,
        latex_width_fraction=latex_width_fraction,
        text_width_in=text_width_in,
        final_width_in=final_width_in,
    )
    return {
        "figure.figsize": FIG_SIZES["single"],
        "figure.dpi": 150,
        "figure.constrained_layout.use": True,
        "savefig.dpi": RASTER_DPI,
        "savefig.bbox": "standard",
        "savefig.pad_inches": 0.02,
        "savefig.transparent": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        **typography,
        "mathtext.fontset": "dejavusans",
        "mathtext.default": "regular",
        "axes.linewidth": MIN_FINAL_LINEWIDTH_PT,
        "axes.labelpad": 2.0,
        "lines.linewidth": 1.2,
        "lines.markersize": 3.5,
        "lines.markeredgewidth": MIN_FINAL_LINEWIDTH_PT,
        "patch.linewidth": MIN_FINAL_LINEWIDTH_PT,
        "xtick.major.width": MIN_FINAL_LINEWIDTH_PT,
        "ytick.major.width": MIN_FINAL_LINEWIDTH_PT,
        "xtick.minor.width": MIN_FINAL_LINEWIDTH_PT,
        "ytick.minor.width": MIN_FINAL_LINEWIDTH_PT,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.top": False,
        "ytick.right": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.grid": False,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.handletextpad": 0.4,
        "legend.borderaxespad": 0.3,
        "legend.labelspacing": 0.25,
        "legend.columnspacing": 0.8,
        "image.cmap": "viridis",
        "image.interpolation": "none",
        "axes.prop_cycle": cycler(color=PALETTE),
    }


def apply_style(
    *,
    total_width_in: float | None = None,
    latex_width_fraction: float = 1.0,
    text_width_in: float = LATEX_TEXT_WIDTH_IN,
    final_width_in: float | None = None,
) -> None:
    """Apply the house style to Matplotlib's global rcParams (see `style_rcparams`)."""
    mpl.rcParams.update(
        style_rcparams(
            total_width_in=total_width_in,
            latex_width_fraction=latex_width_fraction,
            text_width_in=text_width_in,
            final_width_in=final_width_in,
        )
    )


def _finite_values(data) -> np.ndarray:
    """Return the unmasked, finite samples of `data` as a flat float array.

    Entries masked in a NumPy masked array are dropped together with NaN and
    infinity, so a value the caller masked out never sets a color limit.
    """
    arr = np.ma.masked_invalid(np.ma.asarray(data, dtype=float))
    return np.asarray(arr.compressed(), dtype=float)


def robust_limits(data: np.ndarray, percentiles: tuple[float, float] = (1, 99), symmetric: bool = False) -> tuple[float, float]:
    """Return percentile limits of the unmasked finite values, optionally symmetric around zero."""
    finite = _finite_values(data)
    if finite.size == 0:
        raise ValueError("Cannot compute limits: data contain no finite values.")
    lo, hi = np.nanpercentile(finite, percentiles)
    if symmetric:
        v = max(abs(lo), abs(hi))
        return -v, v
    if lo == hi:
        eps = abs(lo) * 1e-9 + 1e-12
        return lo - eps, hi + eps
    return float(lo), float(hi)


def positive_floor(data: np.ndarray, fraction: float = 1e-4, *, vmax: float | None = None) -> float:
    """Return a positive lower limit for LogNorm, strictly below the upper limit.

    The upper limit is `vmax` when given, otherwise the largest unmasked
    positive value. The floor is `fraction * upper`, raised to the smallest
    positive value that is not above the upper limit, so the scale does not
    extend past the data.

    Fallback for a degenerate range: when that smallest value equals the upper
    limit (one positive value, or all values equal) the floor stays at
    `fraction * upper`, so the limits are always strictly ordered.
    """
    if not 0 < fraction < 1:
        raise ValueError("fraction must be greater than 0 and less than 1.")
    positive = _finite_values(data)
    positive = positive[positive > 0]
    if positive.size == 0:
        raise ValueError("LogNorm requires at least one positive finite value.")
    upper = float(np.max(positive)) if vmax is None else float(vmax)
    if not (np.isfinite(upper) and upper > 0):
        raise ValueError("A log scale needs a positive finite upper limit.")
    floor = fraction * upper
    visible = positive[positive <= upper]
    if visible.size:
        smallest = float(np.min(visible))
        if floor < smallest < upper:
            floor = smallest
    return floor


def extent_from_centers(x: Sequence[float], y: Sequence[float], *, rtol: float = 1e-6) -> tuple[float, float, float, float]:
    """Return an `imshow` extent for data sampled at pixel centres `x`, `y`.

    `imshow(extent=...)` takes the outer edges of the first and last pixels.
    Passing `[x.min(), x.max(), y.min(), y.max()]` for centre coordinates
    shrinks every pixel and shifts features by up to half a cell. This pads
    each side by half a cell: `(x0 - dx/2, x1 + dx/2, y0 - dy/2, y1 + dy/2)`.

    The coordinates must be uniformly spaced; use `pcolormesh` for a nonuniform
    grid. The result is for `origin="lower"` with ascending coordinates; the
    order of `x` and `y` is preserved, so descending input gives a flipped
    extent, as Matplotlib expects.
    """

    def _edges(values: Sequence[float], name: str) -> tuple[float, float]:
        arr = np.asarray(values, dtype=float).ravel()
        if arr.size < 2:
            raise ValueError(f"{name} needs at least two centre coordinates to infer the cell size.")
        steps = np.diff(arr)
        step = float(steps.mean())
        if step == 0 or not np.allclose(steps, step, rtol=rtol, atol=abs(step) * rtol):
            raise ValueError(f"{name} is not uniformly spaced; use pcolormesh for a nonuniform grid.")
        return float(arr[0] - step / 2), float(arr[-1] + step / 2)

    left, right = _edges(x, "x")
    bottom, top = _edges(y, "y")
    return left, right, bottom, top


def make_norm(
    data: np.ndarray,
    kind: NormKind = "auto",
    *,
    vmin: float | None = None,
    vmax: float | None = None,
    center: float | None = None,
    robust: bool = False,
    percentiles: tuple[float, float] = (1, 99),
    log_floor_fraction: float = 1e-4,
    gamma: float = 0.5,
    linthresh: float | None = None,
    boundaries: Sequence[float] | None = None,
    ncolors: int | None = None,
    cmap: str | Colormap | None = None,
    symmetric: bool = False,
    nonpositive: NonPositive = "clip",
    period: float = 2 * np.pi,
) -> Normalize:
    """Create a Matplotlib normalization object from data semantics.

    `kind='auto'` chooses:
    - `TwoSlopeNorm` if center is supplied or data span negative and positive values.
    - `LogNorm` if every finite value is strictly positive and max/min > 1e3.
    - `Normalize` otherwise. Positive data that contain zeros stay linear, so
      nothing is masked without being asked for.

    Limits come only from unmasked finite values: entries masked in a NumPy
    masked array, NaN and infinity never set `vmin` or `vmax`.

    Kind-specific behaviour:
    - `log`: the upper limit is `vmax` when given, otherwise the largest
      positive value. An explicit positive `vmin` is used as given. Otherwise
      the floor is `log_floor_fraction` times that upper limit, so an explicit
      `vmax` moves the floor with it. When the data have no zero or negative
      values the floor is raised to the smallest positive value (see
      `positive_floor`). When zeros are drawn in the floor colour it is not
      raised, because the smallest positive value would then look like zero.
      Fallback: a degenerate positive range (one positive value, or all equal)
      plots `[log_floor_fraction * upper, upper]`. Limits that are still not
      strictly ordered (an explicit `vmin` at or above the upper limit) raise.
      Zero or negative values cannot be shown on a log scale; `nonpositive`
      decides what happens to them: `"clip"` (default) draws them in the floor
      colour, `"mask"` leaves them masked (Matplotlib draws the colormap's
      "bad" colour, usually blank), `"raise"` raises. Say which in the caption
      or colorbar (`extend="min"`).
    - `cyclic`: a wrapped variable such as phase. The limits cover one full
      `period`: `[-period/2, period/2]`, or `[0, period]` when the data are
      non-negative and exceed half a period. They never shrink to the data
      range, because a cyclic colormap has the same colour at both ends.
    - `twoslope`: `symmetric=True` makes the limits equidistant from `center`,
      so equal magnitudes get equal colour saturation.
    - `boundary`: `ncolors` defaults to the size of `cmap` (or the default
      256-entry lookup table), so the bins spread across the whole colormap.
      Pass `ncolors=len(boundaries) - 1` only with a colormap that has exactly
      that many colours.
    """
    finite = _finite_values(data)
    if finite.size == 0:
        raise ValueError("Cannot normalize data with no finite values.")
    if nonpositive not in {"clip", "mask", "raise"}:
        raise ValueError("nonpositive must be 'clip', 'mask', or 'raise'.")

    user_vmin, user_vmax = vmin, vmax
    data_min = float(np.min(finite))
    data_max = float(np.max(finite))

    if kind == "auto":
        if center is not None or (data_min < 0 < data_max):
            kind = "twoslope"
            center = 0.0 if center is None else center
        elif data_min > 0 and data_max / data_min > 1e3:
            kind = "log"
        else:
            kind = "linear"

    if kind == "log":
        positive = finite[finite > 0]
        if positive.size == 0:
            raise ValueError("LogNorm requires at least one positive finite value.")
        has_nonpositive = positive.size != finite.size
        if has_nonpositive and nonpositive == "raise":
            raise ValueError("Data contain zero or negative values, which a log scale cannot show.")
        if not 0 < log_floor_fraction < 1:
            raise ValueError("log_floor_fraction must be greater than 0 and less than 1.")
        clip_nonpositive = has_nonpositive and nonpositive == "clip"
        # The upper limit comes first: the floor is measured down from the
        # limit that is actually plotted, not from the largest data value.
        upper = float(np.max(positive)) if user_vmax is None else float(user_vmax)
        if not (np.isfinite(upper) and upper > 0):
            raise ValueError(f"A log scale needs a positive finite vmax; got {upper!r}.")
        if user_vmin is not None and user_vmin > 0:
            floor = float(user_vmin)
        elif clip_nonpositive:
            # Zeros are drawn in the floor colour. Raising the floor to the
            # smallest positive value would paint that value like a zero.
            floor = log_floor_fraction * upper
        else:
            floor = positive_floor(positive, fraction=log_floor_fraction, vmax=upper)
        if not 0 < floor < upper:
            raise ValueError(
                f"A log scale needs 0 < vmin < vmax; got vmin={floor:g} and vmax={upper:g}. "
                "Pass limits that bracket the data, or leave vmin unset for the automatic floor."
            )
        return LogNorm(vmin=floor, vmax=upper, clip=clip_nonpositive)

    if kind == "cyclic":
        period = float(period)
        if period <= 0:
            raise ValueError("period must be positive.")
        tol = 1e-9 * period
        if user_vmin is None and user_vmax is None:
            if data_min >= -tol and data_max > period / 2 + tol:
                lo, hi = 0.0, period
            else:
                lo, hi = -period / 2, period / 2
        elif user_vmin is None:
            hi = float(user_vmax)
            lo = hi - period
        elif user_vmax is None:
            lo = float(user_vmin)
            hi = lo + period
        else:
            lo, hi = float(user_vmin), float(user_vmax)
        if data_min < lo - tol or data_max > hi + tol:
            warnings.warn(
                f"Cyclic data span [{data_min:g}, {data_max:g}], outside the plotted interval [{lo:g}, {hi:g}]. "
                "Wrap the data into one period first, or pass vmin/vmax (or period) explicitly.",
                UserWarning,
                stacklevel=2,
            )
        return Normalize(vmin=lo, vmax=hi)

    if kind == "boundary":
        if boundaries is None:
            raise ValueError("BoundaryNorm requires boundaries.")
        if ncolors is None:
            if cmap is not None:
                ncolors = int((mpl.colormaps[cmap] if isinstance(cmap, str) else cmap).N)
            else:
                ncolors = int(mpl.rcParams["image.lut"])
        return BoundaryNorm(boundaries, ncolors=ncolors)

    if robust:
        rvmin, rvmax = robust_limits(finite, percentiles, symmetric=(center is not None))
        vmin = rvmin if vmin is None else vmin
        vmax = rvmax if vmax is None else vmax
    else:
        vmin = data_min if vmin is None else vmin
        vmax = data_max if vmax is None else vmax

    if kind == "linear":
        return Normalize(vmin=vmin, vmax=vmax)
    if kind == "power":
        return PowerNorm(gamma=gamma, vmin=vmin, vmax=vmax)
    if kind == "symlog":
        if linthresh is None:
            linthresh = max(np.nanpercentile(np.abs(finite), 5), 1e-12)
        return SymLogNorm(linthresh=linthresh, vmin=vmin, vmax=vmax)
    if kind == "twoslope":
        if center is None:
            center = 0.0
        if symmetric or not (vmin < center < vmax):
            delta = max(abs(vmin - center), abs(vmax - center), 1e-12)
            vmin, vmax = center - delta, center + delta
        return TwoSlopeNorm(vmin=vmin, vcenter=center, vmax=vmax)
    raise ValueError(f"Unknown norm kind: {kind}")


def add_colorbar(im, ax, label: str = "", *, fig=None, pad: float = 0.02, fraction: float = 0.05, **kwargs):
    """Add a compact colorbar with tick labels at the tick-label size (7 pt by default)."""
    if fig is None:
        fig = ax.figure
    cbar = fig.colorbar(im, ax=ax, pad=pad, fraction=fraction, **kwargs)
    if label:
        cbar.set_label(label)
    cbar.ax.tick_params(
        width=MIN_FINAL_LINEWIDTH_PT,
        size=2.2,
        labelsize=mpl.rcParams.get("ytick.labelsize", BASE_TYPOGRAPHY_RCPARAMS["ytick.labelsize"]),
        direction="out",
    )
    cbar.outline.set_linewidth(MIN_FINAL_LINEWIDTH_PT)
    return cbar


def panel_label_fontsize(
    total_width_in: float | None = None,
    *,
    latex_width_fraction: float = 1.0,
    text_width_in: float = LATEX_TEXT_WIDTH_IN,
    final_width_in: float | None = None,
) -> float:
    """Return the panel-label font size (8 pt at final size).

    With `total_width_in` (the generated width of the whole figure) the size is
    multiplied by `typography_scale(...)`. Without it the size follows the
    active `font.size`, so a label added after `apply_style(total_width_in=...)`
    is scaled like the rest of the text.
    """
    if total_width_in is not None:
        return PANEL_LABEL_FONTSIZE_PT * typography_scale(
            total_width_in,
            latex_width_fraction=latex_width_fraction,
            text_width_in=text_width_in,
            final_width_in=final_width_in,
        )

    base_font = BASE_TYPOGRAPHY_RCPARAMS["font.size"]
    current_font = float(mpl.rcParams.get("font.size", base_font))
    return PANEL_LABEL_FONTSIZE_PT * current_font / base_font


def add_panel_label(ax, label: str, *, x: float = -0.16, y: float = 1.06, fontsize: float | None = None, **kwargs):
    """Add a bold panel label (lower-case by convention) in axes coordinates.

    The default size is `panel_label_fontsize()`: 8 pt under the style, scaled
    with the rest of the text after `apply_style(total_width_in=...)`.
    """
    if fontsize is None:
        fontsize = panel_label_fontsize()
    defaults = dict(transform=ax.transAxes, fontsize=fontsize, fontweight="bold", va="top", ha="left")
    defaults.update(kwargs)
    return ax.text(x, y, label, **defaults)


def polish_axis(
    ax,
    *,
    xlabel: str | None = None,
    ylabel: str | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    minor: bool = True,
    max_major_ticks: int = 5,
):
    """Apply compact house-style axis labels and ticks."""
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.tick_params(which="major", direction="out", width=MIN_FINAL_LINEWIDTH_PT, length=2.5)
    ax.tick_params(which="minor", direction="out", width=MIN_FINAL_LINEWIDTH_PT, length=1.5)
    if minor and ax.get_xscale() == "linear":
        ax.xaxis.set_minor_locator(AutoMinorLocator())
    if minor and ax.get_yscale() == "linear":
        ax.yaxis.set_minor_locator(AutoMinorLocator())
    if ax.get_xscale() == "linear":
        ax.xaxis.set_major_locator(MaxNLocator(nbins=max_major_ticks))
    if ax.get_yscale() == "linear":
        ax.yaxis.set_major_locator(MaxNLocator(nbins=max_major_ticks))
    return ax


def add_scalebar(
    ax,
    length_data: float,
    label: str = "",
    *,
    loc: str = "lower right",
    color: str = "white",
    size_vertical: float | None = None,
    fontsize: float | None = None,
    pad: float = 0.25,
    frameon: bool = False,
):
    """Add a scale bar to an image axis.

    length_data is in the axis data units. For pixel images, pass the bar
    length in pixels. This style defines scale-bar lengths in the figure legend
    rather than on the bar, so the default label is empty.
    """
    if AnchoredSizeBar is None or fm is None:
        raise RuntimeError("AnchoredSizeBar is unavailable in this Matplotlib installation.")
    if size_vertical is None:
        size_vertical = max(length_data * 0.04, 1e-12)
    if fontsize is None:
        try:
            fontsize = float(mpl.rcParams.get("axes.labelsize", IMAGE_ANNOTATION_FONTSIZE_PT))
        except (TypeError, ValueError):
            fontsize = IMAGE_ANNOTATION_FONTSIZE_PT
    fontprops = fm.FontProperties(size=fontsize)
    bar = AnchoredSizeBar(
        ax.transData,
        length_data,
        label,
        loc,
        pad=pad,
        color=color,
        frameon=frameon,
        size_vertical=size_vertical,
        fontproperties=fontprops,
    )
    ax.add_artist(bar)
    return bar


def figure_overflow_in(fig) -> tuple[float, float, float, float]:
    """Return how far drawn content extends past the canvas, in inches.

    The tuple is `(left, bottom, right, top)`; all zeros means everything fits.
    Anything outside the canvas is cut off by an exact-size export.
    """
    fig.draw_without_rendering()
    bbox = fig.get_tightbbox()
    width, height = fig.get_size_inches()
    return (
        max(0.0, -float(bbox.x0)),
        max(0.0, -float(bbox.y0)),
        max(0.0, float(bbox.x1) - float(width)),
        max(0.0, float(bbox.y1) - float(height)),
    )


def _output_path(stem: str | Path, fmt: str) -> Path:
    """Return `stem` with the extension for `fmt` appended.

    `Path.with_suffix` is not used: it would take everything after the last
    dot of the name for an extension and turn `lens_NA0.65` into `lens_NA0.pdf`.
    """
    stem = Path(stem)
    name = stem.name
    base, dot, last = name.rpartition(".")
    if dot and base and last.lower() in _FIGURE_FORMATS:
        name = base
    if not name:
        raise ValueError(f"stem must name a file, got {str(stem)!r}.")
    return stem.with_name(f"{name}.{fmt}")


def save_publication_figure(
    fig,
    stem: str | Path,
    *,
    formats: Iterable[str] = ("pdf", "svg", "png"),
    dpi: int = RASTER_DPI,
    bbox_inches: str | None = None,
    pad_inches: float = 0.02,
) -> list[Path]:
    """Save a figure in publication-friendly formats and return output paths.

    Each file is `stem` plus the format's extension. Dots inside the name are
    kept, so `lens_NA0.65` gives `lens_NA0.65.pdf`; only a trailing figure
    extension is replaced, so `figure1.pdf` gives `figure1.pdf`, `figure1.svg`
    and `figure1.png`.

    By default the exact figure canvas is saved, so the file has the physical
    size given in `figsize` (an 88 mm wide figure is saved 88 mm wide) whatever
    `savefig.bbox` is set to. If content extends past the canvas it would be
    cut off, so a warning says by how much; fix the layout (constrained layout
    is on in this style) rather than cropping.

    Pass `bbox_inches="tight"` to crop to the drawn content plus `pad_inches`.
    That changes the exported width, and the effective font size if LaTeX then
    rescales the file, so use it only when the final size does not matter.
    """
    exact_canvas = bbox_inches is None or bbox_inches == "standard"
    if exact_canvas:
        try:
            overflow = figure_overflow_in(fig)
        except Exception:  # pragma: no cover - never block an export on the check
            overflow = (0.0, 0.0, 0.0, 0.0)
        if max(overflow) > CANVAS_OVERFLOW_TOLERANCE_IN:
            sides = ", ".join(
                f"{name} {value * MM_PER_IN:.2f} mm"
                for name, value in zip(("left", "bottom", "right", "top"), overflow)
                if value > CANVAS_OVERFLOW_TOLERANCE_IN
            )
            warnings.warn(
                f"Figure content extends past the canvas ({sides}) and will be cut off in the exact-size export. "
                "Fix the layout (constrained layout, margins, label positions), or pass bbox_inches='tight' "
                "to crop instead, which changes the exported size.",
                UserWarning,
                stacklevel=2,
            )

    outputs: list[Path] = []
    for fmt in formats:
        fmt = fmt.lower().lstrip(".")
        path = _output_path(stem, fmt)
        kwargs: dict[str, object] = {}
        if fmt in _RASTER_FORMATS:
            kwargs["dpi"] = dpi
        if exact_canvas:
            # savefig(bbox_inches=None) falls back to rcParams["savefig.bbox"],
            # so pin it for this call instead of trusting the active style.
            with mpl.rc_context({"savefig.bbox": "standard"}):
                fig.savefig(path, **kwargs)
        else:
            fig.savefig(path, bbox_inches=bbox_inches, pad_inches=pad_inches, **kwargs)
        outputs.append(path)
    return outputs


def exported_size_mm(path: str | Path, *, dpi: float | None = None) -> tuple[float, float]:
    """Return the physical `(width, height)` in mm of an exported figure file.

    Use it after saving to confirm the file really has the intended size.
    PDF size comes from the page MediaBox, SVG from the root `width`/`height`,
    raster formats from pixel size and the stored resolution (or `dpi`).
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        number = rb"(-?\d+(?:\.\d+)?)"
        match = re.search(rb"/MediaBox\s*\[\s*" + rb"\s+".join([number] * 4) + rb"\s*\]", path.read_bytes())
        if match is None:
            raise ValueError(f"No MediaBox found in {path}.")
        x0, y0, x1, y1 = (float(value) for value in match.groups())
        return (x1 - x0) / 72.0 * MM_PER_IN, (y1 - y0) / 72.0 * MM_PER_IN
    if suffix == ".svg":
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            head = handle.read(8192)
        tag = re.search(r"<svg\b[^>]*>", head, re.DOTALL)
        size = {}
        for key in ("width", "height"):
            found = re.search(rf'\b{key}="([\d.]+)pt"', tag.group(0)) if tag else None
            if found is None:
                raise ValueError(f"No {key} in points found in the <svg> tag of {path}.")
            size[key] = float(found.group(1))
        return size["width"] / 72.0 * MM_PER_IN, size["height"] / 72.0 * MM_PER_IN

    from PIL import Image  # Pillow is a Matplotlib dependency

    with Image.open(path) as image:
        width_px, height_px = image.size
        stored = image.info.get("dpi")
    if dpi is not None:
        xdpi = ydpi = float(dpi)
    elif stored:
        xdpi, ydpi = float(stored[0]), float(stored[1])
    else:
        raise ValueError(f"{path} stores no resolution; pass dpi=... to convert pixels to mm.")
    return width_px / xdpi * MM_PER_IN, height_px / ydpi * MM_PER_IN


@dataclass(frozen=True)
class PlotSemantic:
    """Recommended colormap/norm semantics for common scientific map types."""

    cmap: str
    norm_kind: NormKind
    center: float | None = None
    vmin: float | None = None
    vmax: float | None = None
    symmetric: bool = False


SEMANTICS: dict[str, PlotSemantic] = {
    "magnitude": PlotSemantic("viridis", "linear"),
    "positive": PlotSemantic("viridis", "linear"),
    "intensity": PlotSemantic("magma", "auto"),
    "psf": PlotSemantic("magma", "log"),
    "field_intensity": PlotSemantic("inferno", "auto"),
    "phase": PlotSemantic("twilight", "cyclic"),
    "residual": PlotSemantic("RdBu_r", "twoslope", center=0.0, symmetric=True),
    "difference": PlotSemantic("RdBu_r", "twoslope", center=0.0, symmetric=True),
    "correlation": PlotSemantic("RdBu_r", "twoslope", center=0.0, vmin=-1.0, vmax=1.0),
    "mask": PlotSemantic("gray", "boundary"),
}

# Bin edges that put 0 and 1 (False and True) in separate bins.
BINARY_MASK_BOUNDARIES: tuple[float, float, float] = (-0.5, 0.5, 1.5)


def _sequential_auto_kind(data: np.ndarray) -> NormKind:
    """Resolve `auto` for a sequential (unsigned) semantic: log or linear only."""
    finite = _finite_values(data)
    if finite.size == 0:
        raise ValueError("Cannot normalize data with no finite values.")
    data_min = float(np.min(finite))
    data_max = float(np.max(finite))
    return "log" if data_min > 0 and data_max / data_min > 1e3 else "linear"


def semantic_cmap_norm(data: np.ndarray, semantic: str, **norm_kwargs):
    """Return `(cmap, norm)` for a named scientific semantic.

    Keyword arguments are passed to `make_norm` and override these defaults:

    - `phase`: `twilight` over one full period, `[-pi, pi]` or `[0, 2*pi]`
      (pass `period=360` for degrees), never the data range.
    - `correlation`: `RdBu_r` over `[-1, 1]` centred on 0.
    - `residual`, `difference`: `RdBu_r` centred on 0 with symmetric limits,
      unless both `vmin` and `vmax` are given.
    - `psf`: `magma` on a log scale; `log_floor_fraction` sets the floor and
      `nonpositive` the treatment of zeros (see `make_norm`).
    - `intensity`, `field_intensity`: log only when every value is positive and
      the range exceeds three decades, otherwise linear. A sequential colormap
      is never split around zero.
    - `mask`: a two-colour map (0 dark, 1 light) with one bin per value. For
      more classes pass `boundaries`; the returned colormap has one colour per
      bin, so `cmap` is a `ListedColormap`, not a name.
    """
    spec = SEMANTICS.get(semantic)
    if spec is None:
        warnings.warn(
            f"Unknown semantic {semantic!r}; using 'magnitude'. Known semantics: {', '.join(sorted(SEMANTICS))}.",
            UserWarning,
            stacklevel=2,
        )
        spec = SEMANTICS["magnitude"]
    kwargs = dict(norm_kwargs)

    if spec.norm_kind == "boundary":
        boundaries = kwargs.pop("boundaries", None)
        if boundaries is None:
            boundaries = BINARY_MASK_BOUNDARIES
        nbins = len(boundaries) - 1
        kwargs.pop("ncolors", None)
        kwargs.pop("cmap", None)
        base = mpl.colormaps[spec.cmap]
        cmap = ListedColormap(base(np.linspace(0.0, 1.0, nbins)), name=f"{spec.cmap}_{nbins}")
        return cmap, make_norm(data, "boundary", boundaries=boundaries, ncolors=nbins, **kwargs)

    if spec.center is not None and "center" not in kwargs:
        kwargs["center"] = spec.center
    caller_set_both_limits = "vmin" in kwargs and "vmax" in kwargs
    if spec.vmin is not None and "vmin" not in kwargs:
        kwargs["vmin"] = spec.vmin
    if spec.vmax is not None and "vmax" not in kwargs:
        kwargs["vmax"] = spec.vmax
    if spec.symmetric and "symmetric" not in kwargs and not caller_set_both_limits:
        kwargs["symmetric"] = True
    kind = spec.norm_kind
    if kind == "auto" and spec.center is None and kwargs.get("center") is None:
        kind = _sequential_auto_kind(data)
    norm = make_norm(data, kind, **kwargs)
    return spec.cmap, norm
