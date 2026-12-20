# Scalar fields and maps

Use this file for heat maps, `imshow`, `pcolormesh`, PSF or intensity maps, phase maps, contour plots, and matrix-style visualizations such as correlation or confusion matrices.

Assume `style-foundation.md` is already loaded.

## Heat maps with `imshow`

Use for regular 2D arrays such as PSFs, near-field maps, correlation matrices, or parameter sweeps on a regular grid.

```python
# x and y hold the coordinates of the pixel centres (uniform spacing).
dx = x[1] - x[0]
dy = y[1] - y[0]
extent = [x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2]

fig, ax = plt.subplots(figsize=(3.4646, 3.0), constrained_layout=True)
im = ax.imshow(
    Z,
    origin="lower",
    aspect="auto",
    cmap="viridis",
    extent=extent,
    norm=Normalize(vmin=vmin, vmax=vmax),
    interpolation="none",
)
cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05)
cbar.set_label("Signal (a.u.)")
ax.set_xlabel("Wavelength (nm)")
ax.set_ylabel("Position (um)")
```

Rules:

- Use `aspect="equal"` when x and y share the same physical units.
- Use `extent` whenever the axes have physical coordinates.
- `extent` is `[left, right, bottom, top]` at the outer edges of the first and last pixels. For pixel-centre coordinates pad by half a cell as above, or call `extent_from_centers(x, y)`; `[x.min(), x.max(), ...]` shifts features by up to half a cell. In the later snippets `xmin`, `xmax`, `ymin`, `ymax` are outer edges.
- `Z` has shape `(len(y), len(x))`. For a nonuniform grid use `pcolormesh`.
- Keep interpolation off unless smoothing is intentional and stated.

## `pcolormesh` for explicit or nonuniform grids

```python
pcm = ax.pcolormesh(
    X, Y, Z,
    cmap="viridis",
    norm=Normalize(vmin, vmax),
    shading="auto",
    rasterized=True,
)
cbar = fig.colorbar(pcm, ax=ax, pad=0.02, fraction=0.05)
cbar.set_label("Field enhancement")
```

Use `pcolormesh` when the coordinate grid is explicit or nonuniform. Do not use it for simple image arrays when `imshow` is clearer.

## PSF, mode-profile, and intensity maps

Use for Airy PSFs, simulated focal spots, near-field intensity, mode intensity, or energy density.

Linear view:

```python
im = ax.imshow(
    I,
    origin="lower",
    aspect="equal",
    cmap="magma",
    extent=[xmin, xmax, ymin, ymax],
    interpolation="none",
    norm=Normalize(vmin=0, vmax=np.nanmax(I)),
)
```

Log view:

```python
I = np.ma.masked_invalid(I)      # masked, NaN and inf pixels never set a limit
Imax = float(I.max())            # or the explicit upper limit you plot
floor = Imax * 1e-4              # four decades below the plotted upper limit
# Do not raise the floor to the smallest positive value when zeros are drawn
# at the floor color: that value would then look exactly like a zero.
im = ax.imshow(
    I,
    origin="lower",
    aspect="equal",
    cmap="magma",
    extent=[xmin, xmax, ymin, ymax],
    interpolation="none",
    # clip=True draws zero and sub-floor values in the floor color.
    # Without it LogNorm masks zeros and they render as blank holes.
    norm=LogNorm(vmin=floor, vmax=Imax, clip=True),
)
cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05, extend="min")
```

The same with the helper: `norm = make_norm(I, "log", log_floor_fraction=1e-4)`. It measures the floor from the upper limit that is plotted (an explicit `vmax` when given), ignores masked and non-finite pixels, raises the floor to the smallest positive value only when no zero is drawn at the floor color, and for a degenerate range (one positive value, or all equal) plots `[log_floor_fraction * vmax, vmax]`.

Rules:

- Use `magma` or `inferno`.
- Decide explicitly between linear and log scale.
- Choose the log floor deliberately (a fraction of the plotted upper limit or a noise floor) and state it. Keep `vmin < vmax`: a single positive value still needs a range below it.
- Take limits from unmasked finite pixels only. A masked outlier or a NaN must not set `vmin` or `vmax`.
- A log scale cannot show zero or negative values. Choose floor color (`clip=True`, the helper default), masked, or an error, and mark a clipped range with `extend="min"`.
- Use shared normalization when comparing fields directly.
- Add a scale bar if axes are hidden but the panel is spatial.

## Phase maps and signed residual maps

Wrapped phase:

```python
im = ax.imshow(
    phase,
    origin="lower",
    aspect="equal",
    cmap="twilight",
    extent=[xmin, xmax, ymin, ymax],
    vmin=-np.pi,
    vmax=np.pi,
    interpolation="none",
)
```

Signed residual:

```python
v = np.nanpercentile(np.abs(residual), 99)
im = ax.imshow(
    residual,
    origin="lower",
    aspect="equal",
    cmap="RdBu_r",
    norm=TwoSlopeNorm(vmin=-v, vcenter=0, vmax=v),
    interpolation="none",
)
```

Rules:

- Use cyclic maps only for cyclic variables.
- Give a cyclic map one full period (`-pi..pi` or `0..2*pi`), never the data range: its two ends have the same color, so limits fitted to a narrow range paint both extremes alike.
- Use diverging maps for signed differences, centered on the meaningful reference value with symmetric limits.

## Contour and contourf plots

Use when level sets have physical meaning.

```python
levels = np.linspace(vmin, vmax, 9)
cf = ax.contourf(X, Y, Z, levels=levels, cmap="viridis", extend="both")
cs = ax.contour(X, Y, Z, levels=levels[::2], colors="0.15", linewidths=1.0)
ax.clabel(cs, fmt="%.2g", fontsize=5, inline=True)
```

Rules:

- Use roughly 6-10 levels for compact figures unless the science needs more.
- Label contours sparsely.
- Do not imply false precision with excessive contour density.

## Correlation and confusion matrices

Correlation matrix:

```python
im = ax.imshow(
    C,
    cmap="RdBu_r",
    norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1),
    interpolation="none",
)
ax.set_xticks(np.arange(len(names)), names, rotation=45, ha="right")
ax.set_yticks(np.arange(len(names)), names)
```

Confusion matrix:

```python
im = ax.imshow(cm, cmap="Blues", interpolation="none")
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        val = cm[i, j]
        ax.text(j, i, f"{val:g}", ha="center", va="center", fontsize=5,
                color="white" if val > 0.6 * np.nanmax(cm) else "black")
```

Rules:

- Use diverging color for signed correlations.
- Keep the correlation scale at `-1..1` even when the data span less.
- Use sequential color for counts or probabilities.
- Annotate values only when the matrix is small enough to remain legible.

## Binary masks and discrete class maps

```python
from matplotlib.colors import BoundaryNorm, ListedColormap

cmap = ListedColormap(["black", "white"])           # one color per class
norm = BoundaryNorm([-0.5, 0.5, 1.5], cmap.N)       # one bin per value
im = ax.imshow(mask, origin="lower", cmap=cmap, norm=norm, interpolation="none")
```

Rule: the color count given to `BoundaryNorm` must match the colormap. `BoundaryNorm(bounds, 2)` with the 256-entry `gray` map paints both classes almost the same black.

## Helper

`cmap, norm = semantic_cmap_norm(data, semantic)` in `scripts/house_style.py` applies the rules above for `magnitude`, `positive`, `intensity`, `field_intensity`, `psf`, `phase`, `residual`, `difference`, `correlation`, and `mask`. Keyword arguments (`vmin`, `vmax`, `log_floor_fraction`, `nonpositive`, `period`, `boundaries`) override its defaults; its docstring lists them.

## Family checklist

- `origin`, `extent`, `aspect`, `norm`, and `cmap` are chosen deliberately.
- `extent` gives pixel edges; zeros on a log scale have a stated treatment.
- Colorbars are compact and labeled.
- Shared fields use shared normalization where comparison matters.
- Spatial panels keep equal aspect unless there is a good reason not to.
- Contour and matrix annotations remain readable at final size.
