# Style foundation

The single home of the style's production specifications. Load it in full for a new figure or a substantial rewrite; for a targeted fix, read only the section you need. Then load only the relevant figure-family file or files.

The numbers are the defaults of a preferred house look, not journal rules: an explicit user instruction or a target journal's stated requirement overrides them.

## Core design rules

- Clarity first. Every style choice must make the data easier to read.
- Treat this as a general Scientific Plotting guideline. Do not assume repository-specific paths, page geometry, or manuscript conventions unless the user provides them.
- Design at final size, not notebook size.
- Use a white background for every display item.
- Size each generated figure to its intended LaTeX display width so the final displayed LaTeX PDF has consistent font sizes. Use the total figure width, not the width of one subplot.
- Use color semantically, not decoratively.
- Keep text, axes, line art, panel labels, arrows, and scale bars editable whenever possible.
- Use deterministic, reusable Matplotlib code.
- Use simple, consistent quantitative axes. Do not add decorative outer boxes or heavy frames.
- Do not change scientific processing unless the user asks or the existing code is clearly wrong.

## Default rcParams

Use these values unless the user, journal template, or target manuscript specifies otherwise. `apply_style()` in `scripts/house_style.py` and `assets/house_style.mplstyle` apply the same values; the block below is for a script that must not depend on this skill. In a `.mplstyle` file write hex colors without the leading `#`, which starts a comment there.

```python
import matplotlib as mpl
from cycler import cycler

SINGLE_COLUMN_WIDTH_IN = 88 / 25.4
DOUBLE_COLUMN_WIDTH_IN = 180 / 25.4

PALETTE = [
    "#1B3B6F",
    "#D55E00",
    "#007C73",
    "#B2479A",
    "#C99A00",
    "#4D4D4D",
    "#56B4E9",
    "#000000",
]

mpl.rcParams.update({
    "figure.figsize": (3.4646, 2.4945),
    "figure.dpi": 150,
    "figure.constrained_layout.use": True,
    "savefig.dpi": 600,
    "savefig.bbox": "standard",  # exact canvas; see Export policy
    "savefig.pad_inches": 0.02,  # only used with bbox_inches="tight"
    "savefig.transparent": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 7,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "mathtext.fontset": "dejavusans",
    "mathtext.default": "regular",
    "axes.linewidth": 1.0,
    "axes.labelpad": 2.0,
    "lines.linewidth": 1.2,
    "lines.markersize": 3.5,
    "lines.markeredgewidth": 1.0,
    "patch.linewidth": 1.0,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.minor.width": 1.0,
    "ytick.minor.width": 1.0,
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
})
```

## Typography and LaTeX-matched figure width

Use these as target final displayed font sizes unless the user specifies otherwise:

- base/title/legend: 8 pt
- axis-label/tick-label/colorbar: 7 pt
- panel label: 8 pt
- SEM/image annotation and optional in-panel scale-bar text: 7 pt
- inset, contour, and dense secondary labels: 5-6 pt

Use one typeface across all figures, Arial or Helvetica, with mathtext or Symbol for Greek letters and symbols. Keep the same sizes across the figures of one document.

The preferred workflow is to remove LaTeX width rescaling by generating each figure at the exact width it will occupy in LaTeX.

- First determine the manuscript `\textwidth` in inches. Prefer the LaTeX log or the source. If no LaTeX file or log is available, use the default `text_width_in = 6.5` in.
- Generated width = `text_width_in` times the insertion fraction: `width=\textwidth` gives the full width, `width=0.7\textwidth` gives `0.7 * text_width_in`.
- If the figure is inside a minipage and included as `width=\linewidth`, use the minipage width.
- If the user gives an absolute final display width, use that width directly.
- For multi-panel figures, this is the width of the whole figure, not of one subplot.
- With matched widths the 5-8 pt targets are used unchanged in every figure.

```python
from house_style import apply_style, matched_figure_width

# Full \textwidth: matched_figure_width(text_width_in=6.5).
# Here: 0.49\textwidth, inserted into a matching minipage.
fig_width = matched_figure_width(text_width_in=6.5, latex_width_fraction=0.49)
apply_style()
fig, ax = plt.subplots(figsize=(fig_width, 3.2), constrained_layout=True)
```

Use `text_width_in=...` when the manuscript text width is known and `final_width_in=...` when the final display width is known directly.

Fallback, only when a script must keep a generated width that differs from the display width: scale every font size by `generated_width / display_width`, which `apply_style(total_width_in=generated_width, ...)` does. Panel labels added with `add_panel_label` follow the same scale.

## Default column widths

When no LaTeX width or other target is given, use these column widths (`column_width("single")` and `column_width("double")` return them in inches). A target journal's stated widths or the user's instruction replace them.

- single-column figure: 88 mm = 3.4646 in
- double-column figure: 180 mm = 7.0866 in
- single-column bitmap minimum: 1,040 px wide, excluding peripheral whitespace
- double-column bitmap minimum: 2,080 px wide, excluding peripheral whitespace

For a manuscript where the figure is embedded in a LaTeX document, match the actual LaTeX display width instead. For a final production export, regenerate at the column width rather than relying on LaTeX scaling.

## Figure sizes

Use inches internally. `figure_size(preset)` returns these presets, and `figure_size(preset, aspect=...)` keeps the width and sets the height.

```python
FIG_SIZES = {
    "single": (3.4646, 2.49),
    "one_half": (5.2, 3.2),
    "double": (7.0866, 4.54),
    "square_single": (3.4646, 3.4646),
    "tall_single": (3.4646, 4.16),
    "wide_double": (7.0866, 3.15),
}
```

- `single`: simple line plots and profile overlays; default aspect is 0.72
- `one_half`: two related panels with compact labels or a shared colorbar
- `double`: multi-panel figures, mixed plot+image figures, or long labels
- Keep height compact. Avoid creating a large figure and shrinking it later.

## Color rules

- Do not use `jet`, `rainbow`, or arbitrary rainbow gradients for scalar scientific data.
- Do not encode the main comparison using red-vs-green alone.
- Prefer colorblind-accessible arbitrary-color pairs such as green/magenta, turquoise/red, or yellow/blue when false-color or categorical contrast is needed.
- Do not use pastel colors for thin lines unless they are clearly background references.
- Do not use heavy gray grids or colored backgrounds.

Use colormaps by data semantics:

- Positive scalar magnitude: `viridis`, `cividis`
- Optical intensity / PSF / near-field magnitude: `magma`, `inferno`
- Log-scale positive intensity: `magma` or `inferno` with `LogNorm`
- Signed residual / difference / error: `RdBu_r`, `coolwarm`, or similar centered diverging map
- Wrapped phase: `twilight` or `twilight_shifted`
- Discrete class/bin map: `ListedColormap` with `BoundaryNorm`
- Binary mask: `gray`, `Greys`, or a two-color discrete map

## Normalization rules

Choose normalization from the physical meaning of the data, not from visual taste.

```python
from matplotlib.colors import Normalize, LogNorm, PowerNorm, SymLogNorm, TwoSlopeNorm, BoundaryNorm
```

- `Normalize`: linear values with moderate range
- `LogNorm`: positive values spanning orders of magnitude
- `PowerNorm`: use sparingly and only when gamma correction is justified
- `TwoSlopeNorm(vcenter=0)`: signed data where zero is meaningful
- `SymLogNorm`: signed values spanning orders of magnitude around zero
- `BoundaryNorm`: discrete bins or classes; pass the colormap's size (`BoundaryNorm(bounds, cmap.N)`) or use one color per bin
- Cyclic variable such as wrapped phase: `Normalize` over one full period, never the data range
- Fixed-range quantities keep their full range: correlation is `-1..1`
- A log scale cannot show zero or negative values; decide and state their treatment
- Limits come from unmasked finite values only; a masked outlier or a NaN never sets a color limit

`make_norm` and `semantic_cmap_norm` in `scripts/house_style.py` implement these rules; details are in `scalar-fields-and-maps.md`.

Robust limits are acceptable only when outliers are not the scientific focus:

```python
import numpy as np
vmin, vmax = np.nanpercentile(data, [1, 99])
```

Do not clip silently if extrema matter scientifically.

## Colorbars

- Every colorbar needs a label with units where applicable.
- Keep colorbars compact.
- Use shared normalization and shared colorbars for truly comparable panels.
- Use `extend="min"`, `"max"`, or `"both"` when the plotted range is clipped.

```python
cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05)
cbar.set_label("Intensity (a.u.)")
cbar.ax.tick_params(width=1.0, size=2.2, labelsize=7)
cbar.outline.set_linewidth(1.0)
```

Colorbar tick labels and the colorbar label are 7 pt, the same as axis and tick labels. `add_colorbar(im, ax, label)` applies this.

## Export policy

- Supply line art, graphs, charts, and schematics as vector files such as PDF/EPS/AI when possible. Do not flatten vector line art into bitmap images.
- If line art cannot be supplied as vector, export it at 1,200 dpi and at final page size.
- Supply photographic and bitmapped image panels as TIFF at 300 dpi or higher, close to final page size.
- Use 600 dpi for raster-heavy scientific figures when practical, but never below 300 dpi for final bitmap output.
- Provide bitmap images in RGB color. If the journal upload system rejects alpha-channel PNG/TIFF files, convert them to RGB after export.
- Keep text editable with `pdf.fonttype=42` and `svg.fonttype="none"`.
- Rasterize only dense artists, never labels, panel letters, legends, arrows, or scale bars.
- For microscopy/image figures, keep scale bars, ROI boxes, arrows, and labels as vector overlays over the raster image.
- Keep the thinnest final line art at least 1 pt wide.
- Prefer PDF/SVG for vector or mixed figures and PNG/TIFF for raster output.

```python
fig.savefig("figure.pdf")
fig.savefig("figure.svg")
fig.savefig("figure.tif", dpi=600)
```

### Exported size

Save the exact figure canvas, so the file has the physical width set in `figsize`.

- The style sets `savefig.bbox` to `standard`. `save_publication_figure(fig, stem)` forces the exact canvas whatever the active rcParams say, and warns when content extends past the canvas and would be cut off. Fix the layout (constrained layout is on) rather than cropping.
- `bbox_inches="tight"` crops to the drawn content, so the width depends on the content (an 88 mm figure can come out about 1 mm narrower) and the font size changes when LaTeX rescales the file. Use it only when the final size does not matter: `save_publication_figure(fig, stem, bbox_inches="tight")`.
- A plain `fig.savefig(path)` follows `rcParams["savefig.bbox"]`, so it still crops if the script or another style sheet set that to `tight`.
- `save_publication_figure(fig, stem)` names each file `stem` plus the format's extension: dots inside the name are kept (`lens_NA0.65` gives `lens_NA0.65.pdf`), and only a trailing figure extension such as `.pdf` or `.png` is replaced.
- Confirm the result with `exported_size_mm(path)` (PDF, SVG, PNG, TIFF), then open the image and look at it.

## Lettering, units, and legends

- Keep figure lettering lower-case except the first letter of labels where grammar requires capitalization.
- Use SI units and leave one space between numbers and units.
- Use `ms`, not `msec`; spell out unusual units or abbreviations in the legend.
- Use comma separators for thousands, for example `1,000`.
- Prefer visual cues in legends over prose such as "open red triangles"; make line style, marker shape, and color identifiable.
- Figure legends begin with a brief title sentence, describe what is shown in each panel, and define symbols and scale-bar lengths. Keep them concise, within the target journal's word limit when there is one.

## Code-editing policy

When rewriting user code:

1. Preserve variable names and scientific calculations unless clearly broken.
2. Isolate style changes into a style block or helper function when practical.
3. Do not add new dependencies unless requested or already available in the working environment.
4. Keep the solution Matplotlib-native unless the project already requires another plotting stack.
5. Add missing labels, units, colorbars, panel labels, scale bars, and export commands.
6. Avoid optimizing for one monitor or notebook display at the expense of print readability.
