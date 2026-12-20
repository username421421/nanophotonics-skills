"""The bundled style sheet must load strictly and match the helper module."""

from __future__ import annotations

import re
import unittest
import warnings

from _support import ASSETS_DIR, REFERENCES_DIR, STYLE_FILE, matplotlib_log_records

import matplotlib as mpl
import matplotlib.pyplot as plt

import house_style as hs


def _colors(cycle) -> list[str]:
    return [str(color).upper() for color in cycle.by_key()["color"]]


def _same(a, b) -> bool:
    """Compare two validated rcParams values, tolerating rounding in the files."""
    if hasattr(a, "by_key") or hasattr(b, "by_key"):
        return _colors(a) == _colors(b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-3
    return a == b


def _helper_rc() -> mpl.RcParams:
    rc = mpl.RcParams()
    rc.update(hs.style_rcparams())
    return rc


def _sheet_rc() -> mpl.RcParams:
    return mpl.rc_params_from_file(STYLE_FILE, fail_on_error=True, use_default_template=False)


class StyleSheetTests(unittest.TestCase):
    def test_it_is_the_only_style_sheet_shipped(self):
        # Every shipped style sheet must be covered by the agreement tests below.
        self.assertEqual(sorted(ASSETS_DIR.glob("*.mplstyle")), [STYLE_FILE])

    def test_strict_load_raises_nothing(self):
        self.assertIn("axes.prop_cycle", _sheet_rc())

    def test_style_use_is_silent_and_sets_the_palette(self):
        with mpl.rc_context(), matplotlib_log_records() as records, warnings.catch_warnings():
            warnings.simplefilter("error")
            plt.style.use(str(STYLE_FILE))
            applied = _colors(mpl.rcParams["axes.prop_cycle"])
        self.assertEqual([record.getMessage() for record in records], [])
        self.assertEqual(applied, [color.upper() for color in hs.PALETTE])
        self.assertEqual(len(applied), 8)

    def test_no_unquoted_hash_inside_a_value(self):
        # In an rc file an unquoted "#" starts a comment and truncates the value.
        for number, line in enumerate(STYLE_FILE.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            with self.subTest(line=number):
                self.assertNotIn("#", stripped)

    def test_export_keeps_the_exact_canvas(self):
        self.assertIsNone(_sheet_rc()["savefig.bbox"])  # "standard" validates to None
        self.assertIsNone(_helper_rc()["savefig.bbox"])

    def test_style_sheet_agrees_with_style_rcparams(self):
        helper = _helper_rc()
        sheet = _sheet_rc()
        self.assertEqual(sorted(sheet), sorted(helper))
        for key in sheet:
            with self.subTest(key=key):
                self.assertTrue(_same(sheet[key], helper[key]), f"{key}: {sheet[key]!r} != {helper[key]!r}")

    def test_style_foundation_block_agrees_with_style_rcparams(self):
        text = (REFERENCES_DIR / "style-foundation.md").read_text(encoding="utf-8")
        section = text.split("## Default rcParams", 1)[1]
        block = re.search(r"```python\n(.*?)```", section, re.DOTALL).group(1)
        helper = _helper_rc()
        namespace: dict[str, object] = {}
        with mpl.rc_context():
            mpl.rcdefaults()
            exec(compile(block, "style-foundation.md", "exec"), namespace)
            documented = {key: mpl.rcParams[key] for key in helper}
        for key in helper:
            with self.subTest(key=key):
                self.assertTrue(_same(documented[key], helper[key]), f"{key}: {documented[key]!r} != {helper[key]!r}")
        self.assertEqual(namespace["PALETTE"], hs.PALETTE)
        self.assertAlmostEqual(namespace["SINGLE_COLUMN_WIDTH_IN"], hs.SINGLE_COLUMN_WIDTH_IN)
        self.assertAlmostEqual(namespace["DOUBLE_COLUMN_WIDTH_IN"], hs.DOUBLE_COLUMN_WIDTH_IN)


if __name__ == "__main__":
    unittest.main()
