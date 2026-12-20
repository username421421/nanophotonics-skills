"""style_qa.py must flag font sizes and cropped exports, and stay quiet on clean code."""

from __future__ import annotations

import ast
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import _support  # noqa: F401  (sets the import path)

import style_qa

BAD_SOURCE = '''
import matplotlib as mpl
import matplotlib.pyplot as plt

plt.rcParams["font.size"] = 16
mpl.rcParams.update({"axes.labelsize": 14, "xtick.labelsize": 7})
plt.rc("font", size=16)
plt.rc("axes", labelsize=7, titlesize=18)
fig, ax = plt.subplots(figsize=(3.4, 2.4))
ax.plot([0, 1], [0, 1], lw=1.2)
ax.set_title("Title", fontsize=24)
ax.set_xlabel("x", size=12)
ax.text(0.5, 0.5, "tiny", fontsize=3)
ax.text(0.5, 0.5, "dict", fontdict={"size": 20})
ax.legend(fontsize=18, title_fontsize="x-large", frameon=False)
ax.tick_params(labelsize=7, size=2.2)
fig.savefig("out.png", dpi=600, bbox_inches="tight")
'''

GOOD_SOURCE = '''
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600,
    "font.size": 8, "axes.labelsize": 7, "legend.fontsize": 8,
})
rng = np.random.default_rng(0)
noise = rng.normal(size=100)
fig, ax = plt.subplots(figsize=(3.4646, 2.4))
ax.plot([0, 1], [0, 1], lw=1.2, label="a")
ax.set_xlabel("x (nm)", fontsize=7)
ax.text(0.1, 0.9, "note", fontsize=5)
ax.tick_params(labelsize=7, size=2.2)
ax.legend(fontsize=8, frameon=False)
fig.savefig("out.pdf")
'''


def _by_code(source: str) -> dict[str, list[int]]:
    found: dict[str, list[int]] = {}
    for line, code, _message in style_qa.scan_text(source):
        found.setdefault(code, []).append(line)
    return found


class FontSizeTests(unittest.TestCase):
    def test_oversize_fonts_are_flagged(self):
        found = _by_code(BAD_SOURCE)
        self.assertIn("LARGE_FONT", found)
        large_lines = set(found["LARGE_FONT"])
        lines = BAD_SOURCE.splitlines()
        expected_snippets = [
            'plt.rcParams["font.size"] = 16',
            '"axes.labelsize": 14',
            'plt.rc("font", size=16)',
            "titlesize=18",
            "fontsize=24",
            'ax.set_xlabel("x", size=12)',
            'fontdict={"size": 20}',
            "fontsize=18",
        ]
        for snippet in expected_snippets:
            with self.subTest(snippet=snippet):
                (line_number,) = [i + 1 for i, text in enumerate(lines) if snippet in text]
                self.assertIn(line_number, large_lines)
        # The 24 pt title, 18 pt legend, and named 'x-large' title on the legend line.
        self.assertGreaterEqual(len(found["LARGE_FONT"]), 9)

    def test_undersize_font_is_flagged(self):
        found = _by_code(BAD_SOURCE)
        (line_number,) = [i + 1 for i, text in enumerate(BAD_SOURCE.splitlines()) if "fontsize=3" in text]
        self.assertEqual(found.get("SMALL_FONT"), [line_number])

    def test_in_range_sizes_and_non_font_size_keywords_pass(self):
        found = _by_code(GOOD_SOURCE)
        self.assertNotIn("LARGE_FONT", found)
        self.assertNotIn("SMALL_FONT", found)
        self.assertEqual(found, {})
        # tick length (size=2.2) and array size (size=100) are not font sizes.
        only_sizes = _by_code("import numpy as np\nx = np.zeros(shape=3)\nrng.normal(size=100)\nax.tick_params(size=12)\n")
        self.assertNotIn("LARGE_FONT", only_sizes)

    def test_rc_group_call_is_reported_once(self):
        found = _by_code('import matplotlib.pyplot as plt\nplt.rc("axes", labelsize=14)\n')
        self.assertEqual(found.get("LARGE_FONT"), [2])


class ExportTests(unittest.TestCase):
    def test_tight_bbox_is_flagged(self):
        self.assertIn("TIGHT_BBOX", _by_code(BAD_SOURCE))
        self.assertIn("TIGHT_BBOX", _by_code('import matplotlib as mpl\nmpl.rcParams["savefig.bbox"] = "tight"\n'))
        self.assertIn("TIGHT_BBOX", _by_code('import matplotlib as mpl\nmpl.rcParams.update({"savefig.bbox": "tight"})\n'))
        self.assertNotIn("TIGHT_BBOX", _by_code(GOOD_SOURCE))

    def test_a_decimal_point_is_not_a_figure_extension(self):
        def codes(name):
            return _by_code(f'import matplotlib.pyplot as plt\nfig.savefig("{name}")\n')

        # Matplotlib would take ".65" for the format and fail; the lint must say so.
        for name in ("lens_NA0.65", "out", "notes.txt"):
            with self.subTest(name=name):
                self.assertIn("SAVEFIG_EXT", codes(name))
        for name in ("lens_NA0.65.pdf", "out.PNG", "panel.svgz", "scan.tif"):
            with self.subTest(name=name):
                self.assertNotIn("SAVEFIG_EXT", codes(name))

    def test_size_colormap_line_and_resolution_checks_fire(self):
        source = (
            "import matplotlib.pyplot as plt\n"
            "fig, ax = plt.subplots(figsize=(12, 8))\n"
            "ax.imshow(z, cmap='jet')\n"
            "ax.plot(x, y, linewidth=0.5)\n"
            "fig.savefig('out.png', dpi=100)\n"
        )
        found = _by_code(source)
        for code in ("LARGE_FIGSIZE", "BANNED_CMAP", "THIN_LINE", "LOW_DPI", "IMSHOW_ORIGIN", "MISSING_RCPARAM"):
            with self.subTest(code=code):
                self.assertIn(code, found)


PLOT_BODY = '''
fig, ax = plt.subplots(figsize=(3.4646, 2.4))
ax.plot([0, 1], [0, 1], label="a")
ax.legend()
'''

# The top of a script; PLOT_BODY follows it. Every entry really applies the style.
STYLED = {
    "apply_style imported by name": '''
import matplotlib.pyplot as plt
from house_style import apply_style
apply_style()
''',
    "module import": '''
import matplotlib.pyplot as plt
import house_style
house_style.apply_style()
''',
    "module alias, with a sizing argument": '''
import matplotlib.pyplot as plt
import house_style as hs
hs.apply_style(total_width_in=7.0)
''',
    "renamed import": '''
import matplotlib.pyplot as plt
from house_style import apply_style as use_house_style
use_house_style()
''',
    "star import": '''
import matplotlib.pyplot as plt
from house_style import *
apply_style()
''',
    "module inside a package": '''
import matplotlib.pyplot as plt
from figures.house_style import apply_style
apply_style()
''',
    "module taken from a package": '''
import matplotlib.pyplot as plt
from figures import house_style
house_style.apply_style()
''',
    "style sheet literal": '''
import matplotlib.pyplot as plt
plt.style.use("assets/house_style.mplstyle")
''',
    "style sheet with a Windows path": r'''
import matplotlib.pyplot as plt
plt.style.use(r"C:\skills\assets\house_style.mplstyle")
''',
    "matplotlib.style.use with a built path": '''
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
matplotlib.style.use(str(Path("skills") / "assets" / "house_style.mplstyle"))
''',
    "style sheet through a variable, in a list": '''
import matplotlib as mpl
import matplotlib.pyplot as plt
sheet = "assets/house_style.mplstyle"
mpl.style.use(["default", sheet])
''',
    "style context": '''
import matplotlib.pyplot as plt
sheet = "assets/house_style.mplstyle"
with plt.style.context(sheet):
    pass
''',
    "style imported from matplotlib": '''
import matplotlib.pyplot as plt
from matplotlib import style
style.use("assets/house_style.mplstyle")
''',
    "matplotlib.style under an alias": '''
import matplotlib.pyplot as plt
import matplotlib.style as mplstyle
mplstyle.use("assets/house_style.mplstyle")
''',
    "use imported from matplotlib.style": '''
import matplotlib.pyplot as plt
from matplotlib.style import use
use("assets/house_style.mplstyle")
''',
    "rcParams.update with the call": '''
import matplotlib.pyplot as plt
from house_style import style_rcparams
plt.rcParams.update(style_rcparams())
''',
    "rcParams.update through a variable": '''
import matplotlib as mpl
import matplotlib.pyplot as plt
import house_style as hs
params = hs.style_rcparams(total_width_in=7.0)
mpl.rcParams.update(params)
''',
    "mpl.rc_context with the call": '''
import matplotlib as mpl
import matplotlib.pyplot as plt
from house_style import style_rcparams
with mpl.rc_context(style_rcparams()):
    pass
''',
    "plt.rc_context keyword through a variable": '''
import matplotlib.pyplot as plt
from house_style import style_rcparams
params = style_rcparams()
with plt.rc_context(rc=params):
    pass
''',
    "bare rc_context with overrides on top": '''
import matplotlib.pyplot as plt
from matplotlib import rc_context
import house_style as hs
with rc_context({**hs.style_rcparams(), "lines.linewidth": 1.5}):
    pass
''',
    "rc_context reading the style sheet file": '''
import matplotlib.pyplot as plt
with plt.rc_context(fname="assets/house_style.mplstyle"):
    pass
''',
    "sheet path joined with os.path.join": '''
import os
import matplotlib.pyplot as plt
plt.style.use(os.path.join(os.path.dirname(__file__), "assets", "house_style.mplstyle"))
''',
    "sheet path in an f-string, resolved": '''
import matplotlib.pyplot as plt
from pathlib import Path
assets = "skills/assets"
plt.style.use(Path(f"{assets}/house_style.mplstyle").resolve())
''',
    "style_rcparams merged with overrides": '''
import matplotlib.pyplot as plt
from house_style import style_rcparams
plt.rcParams.update(style_rcparams() | {"lines.linewidth": 1.5})
''',
    "style context as a decorator": '''
import matplotlib.pyplot as plt
@plt.style.context("assets/house_style.mplstyle")
def make_figure():
    pass
''',
    "a copy of the style_rcparams result": '''
import matplotlib.pyplot as plt
from house_style import style_rcparams
plt.rcParams.update(style_rcparams().copy())
''',
    "a deep copy of the parameters, with an override": '''
import copy
import matplotlib.pyplot as plt
from house_style import style_rcparams
params = copy.deepcopy(style_rcparams())
params["lines.linewidth"] = 1.5
plt.rcParams.update(params)
''',
    "style context entered through its name": '''
import matplotlib.pyplot as plt
ctx = plt.style.context("assets/house_style.mplstyle")
with ctx:
    pass
''',
    "rc_context entered through its name": '''
import matplotlib.pyplot as plt
from house_style import style_rcparams
ctx = plt.rc_context(style_rcparams())
with ctx:
    pass
''',
    "a copy kept while the original is cleared": '''
import matplotlib.pyplot as plt
from house_style import style_rcparams
p = style_rcparams()
q = p.copy()
p.clear()
plt.rcParams.update(q)
''',
    "a context built from the parameters keeps them when the name is reused": '''
import matplotlib.pyplot as plt
from house_style import style_rcparams
p = style_rcparams()
ctx = plt.rc_context(p)
p = {}
with ctx:
    pass
''',
}

# The names appear, but nothing applies the style.
UNSTYLED = {
    "style sheet name assigned but never used": '''
import matplotlib.pyplot as plt
sheet = "house_style.mplstyle"
''',
    "style_rcparams result never applied": '''
import matplotlib.pyplot as plt
from house_style import style_rcparams
params = style_rcparams()
''',
    "helpers imported but not called": '''
import matplotlib.pyplot as plt
from house_style import apply_style, style_rcparams
''',
    "names only in a comment and a string": '''
import matplotlib.pyplot as plt
# apply_style()
print("plt.style.use('house_style.mplstyle'); apply_style()")
''',
    "a local function with the same name": '''
import matplotlib.pyplot as plt
def apply_style():
    pass
apply_style()
''',
    "the same names from another module": '''
import matplotlib.pyplot as plt
from lab_tools import apply_style, style_rcparams
apply_style()
plt.rcParams.update(style_rcparams())
''',
    "another style sheet is the one applied": '''
import matplotlib.pyplot as plt
sheet = "house_style.mplstyle"
plt.style.use("ggplot")
''',
    "other values passed to rcParams.update": '''
import matplotlib.pyplot as plt
from house_style import style_rcparams
params = style_rcparams()
plt.rcParams.update({"lines.linewidth": 1.5})
''',
    "a backend call is not a style call": '''
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use("house_style.mplstyle")
''',
    "style context created but never entered": '''
import matplotlib.pyplot as plt
plt.style.context("assets/house_style.mplstyle")
''',
    "rc_context created but never entered": '''
import matplotlib.pyplot as plt
from house_style import style_rcparams
plt.rc_context(style_rcparams())
''',
    "a sheet whose name only ends like the house sheet": '''
import matplotlib.pyplot as plt
plt.style.use("assets/not_house_style.mplstyle")
''',
    "a sheet name glued to an unknown prefix": '''
import matplotlib.pyplot as plt
prefix = "not_"
plt.style.use(f"{prefix}house_style.mplstyle")
''',
    "one value taken out of style_rcparams": '''
import matplotlib.pyplot as plt
from house_style import style_rcparams
plt.rcParams.update({"font.size": style_rcparams()["font.size"]})
''',
    "parameters cleared before use": '''
import matplotlib.pyplot as plt
from house_style import style_rcparams
params = style_rcparams()
params.clear()
plt.rcParams.update(params)
''',
    "a key deleted from the parameters": '''
import matplotlib.pyplot as plt
from house_style import style_rcparams
params = style_rcparams()
del params["font.size"]
plt.rcParams.update(params)
''',
    "parameters emptied through another name": '''
import matplotlib.pyplot as plt
from house_style import style_rcparams
params = style_rcparams()
alias = params
alias.pop("font.size")
plt.rcParams.update(params)
''',
    "context name bound to something else before it is entered": '''
import contextlib
import matplotlib.pyplot as plt
ctx = plt.style.context("assets/house_style.mplstyle")
ctx = contextlib.nullcontext()
with ctx:
    pass
''',
    "a context built from an empty mapping whose name later holds the parameters": '''
import matplotlib.pyplot as plt
from house_style import style_rcparams
p = {}
ctx = plt.rc_context(p)
p = style_rcparams()
with ctx:
    pass
''',
    "the mapping a context reads is cleared before it is entered": '''
import matplotlib.pyplot as plt
from house_style import style_rcparams
p = style_rcparams()
ctx = plt.rc_context(p)
p.clear()
with ctx:
    pass
''',
    "a style context built while its name held another sheet": '''
import matplotlib.pyplot as plt
sheet = "ggplot"
ctx = plt.style.context(sheet)
sheet = "assets/house_style.mplstyle"
with ctx:
    pass
''',
    "two names from one assignment, one of them cleared": '''
import matplotlib.pyplot as plt
from house_style import style_rcparams
p = q = style_rcparams()
p.clear()
plt.rcParams.update(q)
''',
}


class StyleSourceTests(unittest.TestCase):
    """Only a script that really applies the house style is excused from the export and legend notes."""

    def test_real_applications_are_accepted(self):
        for form, top in STYLED.items():
            with self.subTest(form=form):
                self.assertEqual(_by_code(top + PLOT_BODY), {})

    def test_mentions_without_an_application_are_reported_as_unstyled(self):
        for case, top in UNSTYLED.items():
            with self.subTest(case=case):
                found = _by_code(top + PLOT_BODY)
                self.assertEqual(len(found.get("MISSING_RCPARAM", [])), 3)
                self.assertIn("LEGEND_FRAME", found)

    def test_applies_house_style_reads_the_syntax_tree(self):
        for form, top in STYLED.items():
            with self.subTest(form=form):
                self.assertTrue(style_qa.applies_house_style(ast.parse(top)))
        for case, top in UNSTYLED.items():
            with self.subTest(case=case):
                self.assertFalse(style_qa.applies_house_style(ast.parse(top)))

    def test_the_style_does_not_excuse_other_findings(self):
        source = STYLED["apply_style imported by name"] + PLOT_BODY.replace(
            "ax.legend()", 'ax.legend(fontsize=18)\nfig.savefig("out.png", bbox_inches="tight")'
        )
        found = _by_code(source)
        self.assertIn("LARGE_FONT", found)
        self.assertIn("TIGHT_BBOX", found)
        self.assertNotIn("MISSING_RCPARAM", found)


class CommandLineTests(unittest.TestCase):
    def test_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.py"
            good = Path(tmp) / "good.py"
            bad.write_text(BAD_SOURCE, encoding="utf-8")
            good.write_text(GOOD_SOURCE, encoding="utf-8")
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                self.assertEqual(style_qa.main([str(good)]), 0)
                self.assertEqual(style_qa.main([str(bad)]), 1)
            output = buffer.getvalue()
        self.assertIn("OK", output)
        self.assertIn("LARGE_FONT", output)


if __name__ == "__main__":
    unittest.main()
