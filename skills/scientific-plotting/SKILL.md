---
name: scientific-plotting
description: >-
  Use when generating, editing, or reviewing manuscript-quality scientific figures or figure layouts in Python/Matplotlib in a compact house style (a preferred look, not a journal-compliance tool):
  spectra, PSF/intensity maps, heat maps, microscopy/SEM/TEM/AFM panels,
  statistical plots, multi-panel layouts, mixed plot+image figures, and export
  workflows for papers, theses, and talks. Not needed for quick diagnostic or
  exploratory plots unless the user wants them in this style, and not for
  decorative business graphics.
---

# Scientific plotting skill

## Purpose

Produce compact, technically correct scientific figures in one consistent house style. Preserve the scientific content while improving readability, normalization, color choice, layout, annotation, and export.

The style is a preferred look; its defaults were inspired by Nature-family figure conventions (`references/sources.md` says where each number comes from). The numbers are defaults, not journal rules: an explicit user instruction or a target journal's stated requirement overrides them. Do not assume project-specific paths, manuscript geometry, datasets, or local conventions unless the user provides them.

Use this file as a router. Load only the reference sections the active task needs.

## Pick the mode first

- **Final figure** (manuscript, thesis, talk, anything to be submitted or presented): follow the full workflow below, including the render check and final QA.
- **Targeted fix** to an existing figure (one property such as a colormap, font size, or export setting): apply the defaults below and read only the matching section of the relevant reference. Do the render check; skip the full checklist unless the result is a final figure.
- **Quick diagnostic plot**: this skill is not required. If the user wants the look, call `apply_style()` and stop; the sizing, export, and QA rules do not apply.

## Style defaults at a glance

- Preserve scientific meaning. Never silently change processing, normalization semantics, statistics, or units.
- Size: design at final size, not notebook size. Default widths are 88 mm (single column) and 180 mm (double column). For a LaTeX manuscript, generate at the width the whole figure will occupy (fraction of `\textwidth`; assume 6.5 in if unknown).
- Type: one sans-serif face (Arial or Helvetica), 5-8 pt at final size: 8 pt base, title, legend, and panel label; 7 pt axis, tick, colorbar, and image annotation; 5-6 pt dense secondary labels.
- Panel labels: lower-case bold `a`, `b`, `c`.
- Lines: thinnest final line 1 pt. White background. No heavy grids, thick borders, decorative boxes, or effects.
- Color: semantic colormaps and normalization. No rainbow or jet for scalar data; no red-vs-green-only contrast.
- Export: vector PDF/SVG with editable text for line art and mixed figures; raster at 300 dpi or more (600 dpi preferred). Save the exact canvas so the file keeps the designed width. `bbox_inches="tight"` crops and changes the width, so use it only on purpose.
- Images: scale bars and annotations stay vector overlays over the raster; scale-bar length is defined in the legend by default.

The full specifications (rcParams, figure sizes, bitmap pixel minimums, export policy, lettering) are in `references/style-foundation.md`. Read them there instead of restating them from memory.

## Using the helpers

`scripts/house_style.py` needs only NumPy and Matplotlib. Add the skill's `scripts` folder to `sys.path`, or copy the file next to the plotting code:

```python
import matplotlib.pyplot as plt
from house_style import apply_style, figure_size, save_publication_figure, exported_size_mm

apply_style()
fig, ax = plt.subplots(figsize=figure_size("single"))
# ... plotting code ...
paths = save_publication_figure(fig, "figure1")   # figure1.pdf, .svg, .png at the exact canvas size
print(exported_size_mm(paths[0]))                 # (88.0, 63.4): the designed size in mm
```

Two alternatives apply the same settings without the module: `plt.style.use("<skill folder>/assets/house_style.mplstyle")`, or the standalone rcParams block in `references/style-foundation.md` for a script that must not depend on this skill.

## Workflow for a final figure

1. Classify the figure with the checklist below.
2. Read `references/style-foundation.md` for a new figure or a substantial rewrite, then only the matching family file or files.
3. Write or edit the code. Prefer the helpers when they fit: `apply_style`, `matched_figure_width`, `figure_size`, `semantic_cmap_norm`, `extent_from_centers`, `add_colorbar`, `add_panel_label`, `save_publication_figure`.
4. Run it. Optionally lint the script with `python scripts/style_qa.py path/to/script.py`.
5. Render and look. Open the exported PNG (or a PNG preview of the PDF) and inspect the image yourself before calling the figure done: clipped or overlapping labels, wrong or substituted fonts, color-bar and panel-label placement, legibility at final size, and the physical size of the file (`exported_size_mm(path)`). Fix and re-render until it is clean. Static checks do not replace this step.
6. Go through `references/review_checklist.md`, and say what you could not verify.

## Classification checklist

- Is the primary object a 1D curve, a point cloud, a distribution, a 2D field, a microscopy image, or a mixed panel figure?
- Does the figure need shared axes, shared colorbars, inset panels, or panel labels?
- Are there hidden physical axes that require a scale bar?
- Is the data positive, signed, logarithmic, cyclic, or discrete?
- Is the task generating code, reviewing a figure, or correcting style in existing code?

## Figure-family routing

- Line, spectrum, response curve, error bars, scatter, parity, residual, calibration, log-scale line plot:
  `references/curves-and-scatter.md`
- Histogram, ECDF, box plot, violin plot, bar chart, grouped categorical comparison:
  `references/statistical-and-categorical.md`
- Heat map, pcolormesh, PSF, intensity map, phase map, residual map, contour plot, correlation matrix, confusion matrix:
  `references/scalar-fields-and-maps.md`
- Vector field, quiver, streamplot, polar plot, spectrogram, waterfall, dispersion, band structure:
  `references/specialized-plots.md`
- Microscopy, SEM, FESEM, STEM, TEM, AFM-like, optical micrograph, overview+zoom, annotated image panel:
  `references/microscopy-and-sem-panels.md`. An SEM finalizer request gets one standalone Python script with a top-level `CONFIG` dictionary and no external config files unless asked.
- More than one panel, mixed plot+image figure, shared colorbars, panel letters, GridSpec/subplot_mosaic layouts, inset axes, stacked zoom rows:
  add `references/multi-panel-layouts.md`

For a figure that spans several families, load the smallest useful combination, for example spectrum + heat map: `curves-and-scatter.md`, `scalar-fields-and-maps.md`, and `multi-panel-layouts.md`.

## Files in this skill

- `assets/house_style.mplstyle`: the style as a Matplotlib style sheet.
- `scripts/house_style.py`: helpers for style, sizing, panel labels, limits and normalization, colorbars, scale bars, exact-size export, and export-size checks.
- `scripts/style_qa.py`: static lint for common mistakes (colormaps, figure size, line weights, font sizes, cropped exports).
- `references/style-foundation.md`: rcParams, sizing, color, normalization, export, and code-editing policy.
- `references/curves-and-scatter.md`, `statistical-and-categorical.md`, `scalar-fields-and-maps.md`, `specialized-plots.md`, `microscopy-and-sem-panels.md`, `multi-panel-layouts.md`: family recipes.
- `references/review_checklist.md`: final QA checklist and anti-patterns.
- `references/sources.md`: where the defaults come from.
- `tests/`: regression tests; run `python -m unittest discover -s tests` from the skill folder (NumPy and Matplotlib only, no display needed).
