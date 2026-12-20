# Multi-panel layouts

Use this file for any figure with more than one panel, shared colorbars, inset axes, mixed plot+image layouts, panel labels, or complex GridSpec/subplot_mosaic arrangements.

Assume `style-foundation.md` is already loaded.

## Core layout rule

A multi-panel figure must read as one coherent scientific figure, not several separate plots pasted together.

By default a figure is a one- or two-column display item. Do not make a multipart figure unless the parts are logically connected, and size each panel so the whole figure can be reduced by the same amount while preserving essential details.

Prioritize:

- compact, space-efficient arrangement
- consistent typography
- consistent stroke widths
- consistent tick sizes
- consistent colorbar style
- aligned axes, labels, and image boundaries
- logical reading order

Avoid:

- random panel sizes
- inconsistent spacing
- oversized gaps
- repeated redundant legends or colorbars
- per-panel titles when panel labels and caption are sufficient
- unrelated panels grouped only to save figure count
- decorative panel boxes or heavy outer frames

## Panel labels

Use lower-case bold panel labels and keep placement consistent. They are 8 pt
when the figure is generated at its display width.

```python
from house_style import add_panel_label

for label, ax in zip("abc", axes.flat):
    add_panel_label(ax, label)   # bold, 8 pt, just outside the upper-left corner
```

Without the helper:

```python
ax.text(-0.16, 1.06, label, transform=ax.transAxes,
        fontsize=8, fontweight="bold", va="top", ha="left")
```

If the script must keep a generated width that differs from the display width,
call `apply_style(total_width_in=generated_width, ...)` first; `add_panel_label`
then scales the label with the rest of the text.

Prefer placement just outside the upper-left of each panel. If a label must go inside an image, put it in unused high-contrast space.

## Figure width for multi-panel work

Widths and the LaTeX-matching rules are in `style-foundation.md` (`Typography and LaTeX-matched figure width`, `Default column widths`). What is specific to multi-panel figures:

- Match the width of the whole figure, not of one panel: 88 mm or 180 mm by default, or the fraction of `\textwidth` the whole figure occupies.
- Use intermediate widths only when matching a manuscript LaTeX insertion size.
- Keep total height under about 6.69 in when possible.
- Keep all panels on one typography scale; do not let each subplot choose its own font sizes.

```python
from house_style import apply_style, matched_figure_width

# Whole figure inserted at 0.8\textwidth of a 6.5 in text block.
fig_width = matched_figure_width(text_width_in=6.5, latex_width_fraction=0.8)
apply_style()
fig, axes = plt.subplots(2, 3, figsize=(fig_width, 3.2), constrained_layout=True)
```

## Shared axes and shared colorbars

- Share axes when direct comparison benefits from identical scales.
- Share colorbars only when the underlying normalization is intentionally identical.
- Keep colorbars aligned and compact.

## Layout patterns

Simple side-by-side panels:

```python
fig, axes = plt.subplots(1, 2, figsize=(7.0866, 2.8), constrained_layout=True)
```

Complex layout with `GridSpec`:

```python
fig = plt.figure(figsize=(7.0866, 4.54), constrained_layout=True)
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.05], height_ratios=[1, 1])
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[0, 2])
ax_d = fig.add_subplot(gs[1, :2])
ax_e = fig.add_subplot(gs[1, 2])
```

Use `subplot_mosaic` when named layout readability matters more than manual ratio tuning.

## Insets and zoom panels

Use inset axes when a local zoom is genuinely clearer than a separate panel.

```python
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

axins = inset_axes(ax, width="38%", height="38%", loc="upper right", borderpad=0.6)
axins.plot(x, y, lw=1.0, color="#1B3B6F")
axins.set_xlim(x1, x2)
axins.set_ylim(y1, y2)
axins.tick_params(labelsize=5, width=1.0, length=2)
mark_inset(ax, axins, loc1=2, loc2=4, fc="none", ec="0.4", lw=1.0)
```

Rules:

- Keep inset tick labels readable.
- Use inset connectors only when they improve clarity.
- Avoid more than one inset per panel unless the science demands it.

## Stacked zoom rows for profile panels

For multi-column profile comparisons where an inset would obscure data or make
curves too small, prefer a dedicated stacked zoom row above the full profile row.
This is better for PSF line cuts, spectra with weak side lobes, tails,
low-intensity shoulders, or any distribution where the main peak hides the
secondary structure.

Use this pattern:

- Put the zoomed axis directly above the corresponding full-range axis.
- Keep each zoom axis the same width and horizontal position as its full axis.
- Use the same x limits for the zoom and full axes in each column.
- Hide x tick labels and x-axis labels on the zoom row; put the coordinate label only on the full row below.
- Give the zoom row its own y limits and y tick labels. Per-column y caps are acceptable when the detail scale differs.
- Omit the zoom-row vertical axis label unless it is necessary. If used, keep it short.
- Use the same curve colors, line styles, and stroke widths as the full plot.
- Use one shared legend for the full profile family, not one legend per zoom panel.
- Increase the figure height rather than squeezing the heat maps, colorbar, or full profile axes.

Example structure:

```python
mosaic = [
    ["map_a", "map_b", "map_c"],
    ["cbar", "cbar", "cbar"],
    ["zoom_a", "zoom_b", "zoom_c"],
    ["profile_a", "profile_b", "profile_c"],
    ["legend", "legend", "legend"],
]
fig, axes = plt.subplot_mosaic(
    mosaic,
    figsize=(fig_width, taller_height),
    gridspec_kw={"height_ratios": [1.0, 0.08, 0.34, 0.62, 0.16]},
)

for zoom_ax, profile_ax, xlim, zoom_ylim in profile_pairs:
    zoom_ax.plot(x, y1, color=color1, ls="-")
    zoom_ax.plot(x, y2, color=color2, ls="--")
    profile_ax.plot(x, y1, color=color1, ls="-")
    profile_ax.plot(x, y2, color=color2, ls="--")
    zoom_ax.set_xlim(xlim)
    profile_ax.set_xlim(xlim)
    zoom_ax.set_ylim(zoom_ylim)
    profile_ax.set_ylim(full_ylim)
    zoom_ax.tick_params(labelbottom=False)
```

## Legends, direct labels, and annotation

- Prefer direct labels for two or three curves if they do not clutter the panel.
- Keep legends short and unboxed unless a box is genuinely needed for readability.
- Keep arrows and callouts thin and sparse.

Minimal legend:

```python
ax.legend(
    loc="best",
    frameon=False,
    handlelength=1.5,
    handletextpad=0.4,
    borderaxespad=0.3,
    labelspacing=0.25,
)
```

## Family checklist

- Panel labels are lower-case bold and aligned.
- Panel spacing is consistent and compact.
- Shared axes and colorbars are used only when scientifically appropriate.
- Insets are justified and clearly tied to the parent panel.
- Mixed plot+image panels use one coherent visual language.
