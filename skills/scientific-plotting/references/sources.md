# Where the defaults come from

The skill encodes one preferred look for scientific figures. Most of its numbers were taken from Nature-family author guidance because the resulting figures are compact and legible. The skill is not a template of any journal and does not check compliance: an explicit user instruction or a target journal's stated requirement overrides any default, and journal requirements change, so check the current instructions of the journal a figure is going to.

## Style defaults

| Default | Value | Origin |
| --- | --- | --- |
| Column widths | 88 mm single, 180 mm double | Nature Communications guide to authors (final production widths) |
| Text | one sans-serif face, Arial or Helvetica; 5-8 pt at final size; Symbol for Greek letters (the style uses mathtext) | Nature Communications submission guide |
| Thinnest line | 1 pt at final size | Nature Communications guide to authors |
| Panel labels | lower-case bold, in the same size as the other text | Nature Communications guide to authors |
| Color | distinct colors of comparable visibility; no red-vs-green contrast; no rainbow scales | Nature Communications submission guide |
| Background and decoration | white background; no excessive boxing, decorative effects, or 3D effects | Nature Communications guide to authors |
| Units and scale bars | SI units with a space between number and unit; scale bars instead of magnification factors, lengths defined in the legend | Nature Communications guide to authors |
| Line art | vector files; 1,200 dpi when it has to be raster | Nature Communications guide to authors |
| Bitmap images | RGB, 300 dpi or more; at least 1,040 px (single column) and 2,080 px (double column) wide | Nature Communications guide to authors |
| Editable text | fonts embedded as TrueType (`pdf.fonttype` 42), text not outlined | Nature Research figure guide |
| Raster export | 600 dpi | this style's choice, above the 300 dpi floor |
| Palette, the 8/7 pt split, tick and marker sizes, preset aspect ratios | listed in `style-foundation.md` | this style's choices, inside the ranges above |

Documents:

- Nature Communications, brief guide for submission (2019 revision) and the figure section of the online guide to authors ("How to submit").
- Nature Research figure guide: https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/

## Matplotlib behaviour the helpers rely on

The links go to the documentation of the current stable release. If the installed Matplotlib behaves differently, the installed version decides: check it with `python -c "import matplotlib; print(matplotlib.__version__)"` and read that version's documentation.

- Normalization maps data to `[0, 1]` before the colormap is applied. `LogNorm` suits data spanning decades, `TwoSlopeNorm` centers a map on a reference value such as zero, and `BoundaryNorm` maps intervals to color indices.
  https://matplotlib.org/stable/users/explain/colors/colormapnorms.html
- `savefig(bbox_inches="tight")` saves only the bounding box of the drawn content, so the file size differs from `figsize`; `bbox_inches=None` falls back to `rcParams["savefig.bbox"]`.
  https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.savefig.html
- `imshow(extent=...)` gives the outer edges of the image; pixel centres are half a cell inside those edges.
  https://matplotlib.org/stable/users/explain/artists/imshow_extent.html
- In an rc or `.mplstyle` file an unquoted `#` starts a comment, so hex colors are written without it.
  https://matplotlib.org/stable/users/explain/customizing.html
