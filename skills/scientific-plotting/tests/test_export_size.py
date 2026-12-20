"""Exports must keep the physical size the figure was designed at."""

from __future__ import annotations

import tempfile
import unittest
import warnings
from pathlib import Path

from _support import STYLE_FILE

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import house_style as hs

WIDTH_MM = 88.0
WIDTH_IN = WIDTH_MM / 25.4
HEIGHT_IN = 2.4
DPI = 600


class ExportSizeTests(unittest.TestCase):
    def setUp(self):
        context = mpl.rc_context()
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        self.addCleanup(plt.close, "all")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        hs.apply_style()

    def _figure(self):
        fig, ax = plt.subplots(figsize=(WIDTH_IN, HEIGHT_IN))
        x = np.linspace(0, 1, 50)
        ax.plot(x, x**2, label="Measured")
        ax.plot(x, x**3, label="Simulated")
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Transmission")
        ax.legend()
        return fig

    def test_default_export_is_exactly_88_mm_wide(self):
        fig = self._figure()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            paths = hs.save_publication_figure(fig, self.out / "fig", formats=("pdf", "svg", "png"), dpi=DPI)
        self.assertEqual([path.suffix for path in paths], [".pdf", ".svg", ".png"])
        for path in paths[:2]:
            with self.subTest(format=path.suffix):
                width_mm, height_mm = hs.exported_size_mm(path)
                self.assertAlmostEqual(width_mm, WIDTH_MM, delta=0.01)
                self.assertAlmostEqual(height_mm, HEIGHT_IN * 25.4, delta=0.01)
        with Image.open(paths[2]) as image:
            width_px = image.size[0]
        self.assertLessEqual(abs(width_px - WIDTH_IN * DPI), 1.0)
        self.assertAlmostEqual(hs.exported_size_mm(paths[2])[0], WIDTH_MM, delta=25.4 / DPI)
        self.assertAlmostEqual(hs.exported_size_mm(paths[2], dpi=DPI)[0], WIDTH_MM, delta=25.4 / DPI)

    def test_tight_rcparam_does_not_leak_into_the_default_export(self):
        fig = self._figure()
        mpl.rcParams["savefig.bbox"] = "tight"
        (path,) = hs.save_publication_figure(fig, self.out / "leak", formats=("pdf",))
        self.assertAlmostEqual(hs.exported_size_mm(path)[0], WIDTH_MM, delta=0.01)
        (path,) = hs.save_publication_figure(fig, self.out / "standard", formats=("pdf",), bbox_inches="standard")
        self.assertAlmostEqual(hs.exported_size_mm(path)[0], WIDTH_MM, delta=0.01)

    def test_tight_cropping_is_opt_in_and_changes_the_width(self):
        fig = self._figure()
        (path,) = hs.save_publication_figure(fig, self.out / "tight", formats=("pdf",), bbox_inches="tight")
        self.assertGreater(abs(hs.exported_size_mm(path)[0] - WIDTH_MM), 0.1)

    def test_style_sheet_plain_savefig_is_exact(self):
        with mpl.rc_context():
            mpl.rcdefaults()
            plt.style.use(str(STYLE_FILE))
            fig = self._figure()
            path = self.out / "style_sheet.pdf"
            fig.savefig(path)
            self.assertAlmostEqual(hs.exported_size_mm(path)[0], WIDTH_MM, delta=0.01)

    def test_panel_labels_and_colorbar_fit_inside_the_canvas(self):
        fig, axes = plt.subplots(1, 2, figsize=(180 / 25.4, 2.6))
        for label, ax in zip("ab", axes):
            image = ax.imshow(np.random.default_rng(0).random((8, 8)), origin="lower", aspect="equal", cmap="viridis")
            hs.add_colorbar(image, ax, "Signal (a.u.)")
            hs.add_panel_label(ax, label)
            ax.set_xlabel("x (um)")
            ax.set_ylabel("y (um)")
        self.assertLessEqual(max(hs.figure_overflow_in(fig)), hs.CANVAS_OVERFLOW_TOLERANCE_IN)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            (path,) = hs.save_publication_figure(fig, self.out / "panels", formats=("pdf",))
        self.assertAlmostEqual(hs.exported_size_mm(path)[0], 180.0, delta=0.01)

    def test_content_outside_the_canvas_warns_instead_of_vanishing(self):
        # Manual axes placement without a layout engine: nothing keeps the text inside.
        mpl.rcParams["figure.constrained_layout.use"] = False
        fig = plt.figure(figsize=(2.0, 2.0))
        ax = fig.add_axes([0.2, 0.2, 0.7, 0.7])
        ax.text(1.4, 0.5, "outside the canvas", transform=ax.transAxes)
        left, bottom, right, top = hs.figure_overflow_in(fig)
        self.assertGreater(right, 0.1)
        with self.assertWarnsRegex(UserWarning, "extends past the canvas"):
            hs.save_publication_figure(fig, self.out / "overflow", formats=("png",), dpi=100)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            hs.save_publication_figure(fig, self.out / "overflow_tight", formats=("png",), dpi=100, bbox_inches="tight")

    def test_a_decimal_point_in_the_stem_is_not_an_extension(self):
        # Two parameter values must not collapse onto one file name.
        fig = self._figure()
        written = []
        for stem in ("lens_NA0.65", "lens_NA0.95"):
            written += hs.save_publication_figure(fig, self.out / stem, formats=("pdf", "png"), dpi=100)
        self.assertEqual(
            [path.name for path in written],
            ["lens_NA0.65.pdf", "lens_NA0.65.png", "lens_NA0.95.pdf", "lens_NA0.95.png"],
        )
        self.assertEqual(len(set(written)), 4)
        for path in written:
            with self.subTest(path=path.name):
                self.assertTrue(path.is_file())
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), sorted(p.name for p in written))

    def test_only_a_trailing_figure_extension_is_replaced(self):
        fig = self._figure()
        cases = {
            "figure1.pdf": ["figure1.pdf", "figure1.png"],
            "scan.TIF": ["scan.pdf", "scan.png"],
            "sweep_v1.5.svg": ["sweep_v1.5.pdf", "sweep_v1.5.png"],
            "run.2026.12.20": ["run.2026.12.20.pdf", "run.2026.12.20.png"],
            "plain": ["plain.pdf", "plain.png"],
        }
        for stem, expected in cases.items():
            with self.subTest(stem=stem):
                paths = hs.save_publication_figure(fig, self.out / stem, formats=(".PDF", "png"), dpi=100)
                self.assertEqual([path.name for path in paths], expected)
                self.assertTrue(all(path.parent == self.out and path.is_file() for path in paths))
        # A string stem with a directory part works the same way as a Path.
        (path,) = hs.save_publication_figure(fig, str(self.out / "as_text_0.5"), formats=("png",), dpi=100)
        self.assertEqual(path, self.out / "as_text_0.5.png")

    def test_a_stem_without_a_file_name_is_an_error(self):
        fig = self._figure()
        for stem in ("", "."):
            with self.subTest(stem=stem), self.assertRaises(ValueError):
                hs.save_publication_figure(fig, stem, formats=("png",), dpi=100)

    def test_exported_size_needs_a_resolution_for_bare_rasters(self):
        path = self.out / "bare.png"
        Image.new("RGB", (600, 300), "white").save(path)
        with self.assertRaises(ValueError):
            hs.exported_size_mm(path)
        width_mm, height_mm = hs.exported_size_mm(path, dpi=300)
        self.assertAlmostEqual(width_mm, 50.8, places=6)
        self.assertAlmostEqual(height_mm, 25.4, places=6)


if __name__ == "__main__":
    unittest.main()
