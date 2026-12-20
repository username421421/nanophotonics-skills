"""Figure widths, presets, and the font scaling for figures LaTeX will resize."""

from __future__ import annotations

import unittest

import _support  # noqa: F401  (sets the backend and the import path)

import matplotlib as mpl
import matplotlib.pyplot as plt

import house_style as hs


class WidthTests(unittest.TestCase):
    def test_column_widths(self):
        self.assertAlmostEqual(hs.column_width("single") * hs.MM_PER_IN, 88.0)
        self.assertAlmostEqual(hs.column_width("double") * hs.MM_PER_IN, 180.0)
        with self.assertRaises(ValueError):
            hs.column_width("triple")

    def test_figure_size_presets(self):
        width, height = hs.figure_size()
        self.assertAlmostEqual(width * hs.MM_PER_IN, 88.0)
        self.assertAlmostEqual(height / width, 0.72)
        self.assertEqual(hs.figure_size("single"), hs.FIG_SIZES["single"])
        width, height = hs.figure_size("double", aspect=0.5)
        self.assertAlmostEqual(width * hs.MM_PER_IN, 180.0)
        self.assertAlmostEqual(height, width * 0.5)
        with self.assertRaises(KeyError):
            hs.figure_size("poster")

    def test_matched_width_follows_the_latex_insertion(self):
        self.assertAlmostEqual(hs.matched_figure_width(), hs.LATEX_TEXT_WIDTH_IN)
        self.assertAlmostEqual(hs.matched_figure_width(text_width_in=6.0, latex_width_fraction=0.5), 3.0)
        # An explicit display width wins over the text width and fraction.
        self.assertAlmostEqual(hs.matched_figure_width(text_width_in=6.0, latex_width_fraction=0.5, final_width_in=4.2), 4.2)
        for bad in ({"final_width_in": 0.0}, {"latex_width_fraction": -0.5}, {"text_width_in": 0.0}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                hs.matched_figure_width(**bad)

    def test_matched_size_applies_the_aspect(self):
        width, height = hs.matched_figure_size(aspect=0.6, text_width_in=5.0, latex_width_fraction=0.8)
        self.assertAlmostEqual(width, 4.0)
        self.assertAlmostEqual(height, 2.4)


class TypographyScaleTests(unittest.TestCase):
    def setUp(self):
        context = mpl.rc_context()
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        self.addCleanup(plt.close, "all")

    def test_scale_is_generated_width_over_display_width(self):
        self.assertAlmostEqual(hs.typography_scale(hs.LATEX_TEXT_WIDTH_IN), 1.0)
        self.assertAlmostEqual(hs.typography_scale(13.0), 2.0)
        self.assertAlmostEqual(hs.typography_scale(6.0, text_width_in=6.0, latex_width_fraction=0.5), 2.0)
        self.assertAlmostEqual(hs.typography_scale(6.0, final_width_in=4.0), 1.5)
        with self.assertRaises(ValueError):
            hs.typography_scale(0.0)

    def test_typography_rcparams_are_the_targets_unless_a_width_is_given(self):
        sizes = hs.typography_rcparams()
        self.assertEqual(sizes, hs.BASE_TYPOGRAPHY_RCPARAMS)
        sizes["font.size"] = 99.0  # a copy: the module constant must not change
        self.assertEqual(hs.BASE_TYPOGRAPHY_RCPARAMS["font.size"], 8.0)
        self.assertEqual(hs.typography_rcparams(hs.LATEX_TEXT_WIDTH_IN), hs.BASE_TYPOGRAPHY_RCPARAMS)
        doubled = hs.typography_rcparams(13.0)
        for key, value in hs.BASE_TYPOGRAPHY_RCPARAMS.items():
            with self.subTest(key=key):
                self.assertAlmostEqual(doubled[key], 2 * value)

    def test_apply_style_sets_the_documented_values(self):
        hs.apply_style()
        self.assertEqual(mpl.rcParams["font.size"], 8.0)
        self.assertEqual(mpl.rcParams["axes.labelsize"], 7.0)
        self.assertEqual(mpl.rcParams["axes.linewidth"], hs.MIN_FINAL_LINEWIDTH_PT)
        self.assertTrue(mpl.rcParams["figure.constrained_layout.use"])
        self.assertEqual(mpl.rcParams["savefig.dpi"], hs.RASTER_DPI)
        colors = [color.upper() for color in mpl.rcParams["axes.prop_cycle"].by_key()["color"]]
        self.assertEqual(colors, [color.upper() for color in hs.PALETTE])
        self.assertAlmostEqual(hs.panel_label_fontsize(), hs.PANEL_LABEL_FONTSIZE_PT)

    def test_apply_style_scales_text_and_panel_labels_together(self):
        hs.apply_style(total_width_in=13.0)
        self.assertAlmostEqual(mpl.rcParams["font.size"], 16.0)
        self.assertAlmostEqual(mpl.rcParams["xtick.labelsize"], 14.0)
        # Everything that is not a font size is unchanged.
        self.assertEqual(mpl.rcParams["axes.linewidth"], hs.MIN_FINAL_LINEWIDTH_PT)
        self.assertAlmostEqual(hs.panel_label_fontsize(), 16.0)
        fig, ax = plt.subplots()
        label = hs.add_panel_label(ax, "a")
        self.assertAlmostEqual(label.get_fontsize(), 16.0)
        self.assertEqual(label.get_fontweight(), "bold")

    def test_panel_label_size_for_an_explicit_width(self):
        self.assertAlmostEqual(hs.panel_label_fontsize(total_width_in=13.0), 16.0)
        self.assertAlmostEqual(hs.panel_label_fontsize(total_width_in=5.2, latex_width_fraction=0.8), 8.0)
        self.assertAlmostEqual(hs.panel_label_fontsize(total_width_in=6.0, final_width_in=3.0), 16.0)


if __name__ == "__main__":
    unittest.main()
