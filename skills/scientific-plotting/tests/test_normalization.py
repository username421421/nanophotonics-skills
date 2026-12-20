"""Normalization helpers must not hide information the data contain."""

from __future__ import annotations

import math
import unittest
import warnings

import _support  # noqa: F401  (sets the backend and the import path)

import matplotlib as mpl
import numpy as np
from matplotlib.colors import BoundaryNorm, LogNorm, Normalize, TwoSlopeNorm

import house_style as hs


def _rgb(cmap, norm, values) -> np.ndarray:
    cmap = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
    return np.asarray(cmap(norm(np.asarray(values, dtype=float))))[:, :3]


class BinaryMaskTests(unittest.TestCase):
    def test_mask_semantic_uses_two_distinct_colors(self):
        mask = np.array([[0, 1], [1, 0]])
        cmap, norm = hs.semantic_cmap_norm(mask, "mask")
        self.assertEqual(cmap.N, 2)
        self.assertIsInstance(norm, BoundaryNorm)
        dark, light = _rgb(cmap, norm, [0, 1])
        np.testing.assert_allclose(dark, [0, 0, 0], atol=1e-6)
        np.testing.assert_allclose(light, [1, 1, 1], atol=1e-6)

    def test_boundary_norm_defaults_to_the_colormap_size(self):
        mask = np.array([0, 1])
        bounds = [-0.5, 0.5, 1.5]
        norm = hs.make_norm(mask, "boundary", boundaries=bounds, cmap="gray")
        self.assertEqual(norm.Ncmap, mpl.colormaps["gray"].N)
        dark, light = _rgb("gray", norm, [0, 1])
        self.assertGreater(float(np.abs(light - dark).max()), 0.9)
        # No colormap given: assume the standard lookup-table size, not the bin count.
        self.assertEqual(hs.make_norm(mask, "boundary", boundaries=bounds).Ncmap, mpl.rcParams["image.lut"])
        # An explicit count is still honoured for a colormap with one color per bin.
        self.assertEqual(hs.make_norm(mask, "boundary", boundaries=bounds, ncolors=2).Ncmap, 2)

    def test_more_classes_get_one_color_each(self):
        classes = np.array([0, 1, 2, 3])
        cmap, norm = hs.semantic_cmap_norm(classes, "mask", boundaries=[-0.5, 0.5, 1.5, 2.5, 3.5])
        self.assertEqual(cmap.N, 4)
        colors = _rgb(cmap, norm, classes)
        self.assertEqual(len({tuple(np.round(c, 6)) for c in colors}), 4)


class CyclicPhaseTests(unittest.TestCase):
    def test_partial_phase_range_keeps_the_full_period(self):
        phase = np.linspace(0.2, 0.8, 64)
        cmap, norm = hs.semantic_cmap_norm(phase, "phase")
        self.assertEqual(cmap, "twilight")
        self.assertIsInstance(norm, Normalize)
        self.assertAlmostEqual(norm.vmin, -math.pi)
        self.assertAlmostEqual(norm.vmax, math.pi)
        low, high = _rgb(cmap, norm, [0.2, 0.8])
        self.assertGreater(float(np.abs(high - low).max()), 0.05)

    def test_non_negative_phase_uses_zero_to_two_pi(self):
        phase = np.linspace(0.0, 6.2, 64)
        _, norm = hs.semantic_cmap_norm(phase, "phase")
        self.assertAlmostEqual(norm.vmin, 0.0)
        self.assertAlmostEqual(norm.vmax, 2 * math.pi)

    def test_degrees_and_explicit_limits(self):
        _, norm = hs.semantic_cmap_norm(np.linspace(-170, 170, 10), "phase", period=360)
        self.assertEqual((norm.vmin, norm.vmax), (-180.0, 180.0))
        _, norm = hs.semantic_cmap_norm(np.linspace(0.2, 0.8, 10), "phase", vmin=0.0, vmax=1.0)
        self.assertEqual((norm.vmin, norm.vmax), (0.0, 1.0))

    def test_unwrapped_phase_warns(self):
        with self.assertWarnsRegex(UserWarning, "outside the plotted interval"):
            hs.semantic_cmap_norm(np.linspace(-1.0, 12.0, 10), "phase")


class DivergingTests(unittest.TestCase):
    def test_correlation_keeps_minus_one_to_one(self):
        corr = np.linspace(0.1, 0.5, 9)
        cmap, norm = hs.semantic_cmap_norm(corr, "correlation")
        self.assertEqual(cmap, "RdBu_r")
        self.assertIsInstance(norm, TwoSlopeNorm)
        self.assertEqual((norm.vmin, norm.vcenter, norm.vmax), (-1.0, 0.0, 1.0))

    def test_residual_limits_are_symmetric_about_zero(self):
        _, norm = hs.semantic_cmap_norm(np.array([-0.1, 0.5]), "residual")
        self.assertEqual((norm.vmin, norm.vcenter, norm.vmax), (-0.5, 0.0, 0.5))
        # Explicit limits from the caller are respected.
        _, norm = hs.semantic_cmap_norm(np.array([-0.1, 0.5]), "residual", vmin=-0.2, vmax=0.6)
        self.assertEqual((norm.vmin, norm.vmax), (-0.2, 0.6))

    def test_plain_twoslope_is_unchanged_unless_symmetric_is_requested(self):
        data = np.array([-0.1, 0.5])
        norm = hs.make_norm(data, "twoslope", center=0.0)
        self.assertEqual((norm.vmin, norm.vmax), (-0.1, 0.5))
        norm = hs.make_norm(data, "twoslope", center=0.0, symmetric=True)
        self.assertEqual((norm.vmin, norm.vmax), (-0.5, 0.5))


class LogScaleTests(unittest.TestCase):
    def setUp(self):
        self.psf = np.geomspace(1e-9, 1.0, 200)

    def test_requested_log_floor_is_applied(self):
        norm = hs.make_norm(self.psf, "log", log_floor_fraction=1e-2)
        self.assertIsInstance(norm, LogNorm)
        self.assertAlmostEqual(norm.vmin, 1e-2)
        self.assertAlmostEqual(norm.vmax, 1.0)
        _, norm = hs.semantic_cmap_norm(self.psf, "psf", log_floor_fraction=1e-2)
        self.assertAlmostEqual(norm.vmin, 1e-2)

    def test_default_floor_and_explicit_vmin(self):
        self.assertAlmostEqual(hs.make_norm(self.psf, "log").vmin, 1e-4)
        self.assertAlmostEqual(hs.make_norm(self.psf, "log", vmin=1e-6).vmin, 1e-6)
        # The floor never extends below the smallest positive value.
        narrow = np.geomspace(1e-2, 1.0, 20)
        self.assertAlmostEqual(hs.make_norm(narrow, "log").vmin, 1e-2)

    def test_zeros_are_drawn_at_the_floor_by_default(self):
        data = np.concatenate([[0.0], self.psf])
        norm = hs.make_norm(data, "log")
        mapped = norm(np.array([0.0, 1e-9, 1.0]))
        self.assertFalse(np.ma.is_masked(mapped))
        np.testing.assert_allclose(np.asarray(mapped), [0.0, 0.0, 1.0])

    def test_zero_treatment_can_be_mask_or_raise(self):
        data = np.concatenate([[0.0], self.psf])
        masked = hs.make_norm(data, "log", nonpositive="mask")(np.array([0.0, 1.0]))
        self.assertTrue(np.ma.is_masked(masked))
        with self.assertRaises(ValueError):
            hs.make_norm(data, "log", nonpositive="raise")
        with self.assertRaises(ValueError):
            hs.make_norm(data, "log", nonpositive="ignore")

    def test_auto_does_not_pick_log_when_zeros_are_present(self):
        data = np.concatenate([[0.0], self.psf])
        self.assertIsInstance(hs.make_norm(self.psf, "auto"), LogNorm)
        norm = hs.make_norm(data, "auto")
        self.assertNotIsInstance(norm, LogNorm)
        self.assertFalse(np.ma.is_masked(norm(data)))
        _, norm = hs.semantic_cmap_norm(data, "intensity")
        self.assertNotIsInstance(norm, LogNorm)
        self.assertFalse(np.ma.is_masked(norm(data)))

    def test_intensity_with_negative_noise_is_not_split_around_zero(self):
        data = np.array([-1e-12, 0.25, 0.5, 1.0])
        cmap, norm = hs.semantic_cmap_norm(data, "intensity")
        self.assertEqual(cmap, "magma")
        self.assertNotIsInstance(norm, TwoSlopeNorm)
        self.assertAlmostEqual(float(norm(0.5)), 0.5, places=6)


class LogBoundsTests(unittest.TestCase):
    """Log limits stay strictly ordered and never merge distinct values."""

    def test_zero_and_one_psf_keeps_two_colors(self):
        data = np.array([0.0, 1.0])
        cmap, norm = hs.semantic_cmap_norm(data, "psf")
        self.assertIsInstance(norm, LogNorm)
        self.assertAlmostEqual(norm.vmin, 1e-4)
        self.assertAlmostEqual(norm.vmax, 1.0)
        np.testing.assert_allclose(np.asarray(norm(data)), [0.0, 1.0])
        dark, bright = _rgb(cmap, norm, data)
        self.assertGreater(float(np.abs(bright - dark).max()), 0.5)

    def test_zero_is_not_painted_like_the_smallest_positive_value(self):
        data = np.array([0.0, 0.5, 1.0])
        norm = hs.make_norm(data, "log")
        zero, half, one = np.asarray(norm(data))
        self.assertLess(zero, half)
        self.assertLess(half, one)
        # Without zeros the scale still stops at the data.
        self.assertAlmostEqual(hs.make_norm(data[1:], "log").vmin, 0.5)
        # Masked zeros are not drawn, so the floor may sit on the data again.
        self.assertAlmostEqual(hs.make_norm(data, "log", nonpositive="mask").vmin, 0.5)

    def test_degenerate_positive_range_falls_back_to_the_floor_fraction(self):
        for data in (np.array([2.0]), np.full(5, 2.0), np.array([0.0, 2.0])):
            for mode in ("clip", "mask"):
                with self.subTest(data=data.tolist(), nonpositive=mode):
                    norm = hs.make_norm(data, "log", nonpositive=mode)
                    self.assertAlmostEqual(norm.vmin, 2e-4)
                    self.assertAlmostEqual(norm.vmax, 2.0)
        self.assertAlmostEqual(hs.make_norm(np.full(5, 2.0), "log", log_floor_fraction=1e-2).vmin, 2e-2)
        self.assertAlmostEqual(hs.positive_floor(np.full(5, 2.0)), 2e-4)

    def test_explicit_vmax_moves_the_floor(self):
        data = np.array([1e-6, 1e7])
        cmap, norm = hs.semantic_cmap_norm(data, "psf", vmax=1.0)
        self.assertAlmostEqual(norm.vmin, 1e-4)
        self.assertAlmostEqual(norm.vmax, 1.0)
        self.assertAlmostEqual(float(norm(1e-2)), 0.5)
        self.assertTrue(np.isfinite(_rgb(cmap, norm, [1e-6, 1e-2, 1.0, 1e7])).all())
        # The floor is raised only to data that the plotted range contains.
        self.assertAlmostEqual(hs.make_norm(np.array([1e-2, 0.5, 1e7]), "log", vmax=1.0).vmin, 1e-2)
        self.assertAlmostEqual(hs.positive_floor(data, vmax=1.0), 1e-4)

    def test_unordered_or_nonpositive_log_limits_raise_clearly(self):
        data = np.geomspace(1e-6, 1.0, 20)
        with self.assertRaisesRegex(ValueError, "vmin < vmax"):
            hs.make_norm(data, "log", vmin=10.0)
        with self.assertRaisesRegex(ValueError, "vmin < vmax"):
            hs.make_norm(data, "log", vmin=1.0, vmax=1.0)
        with self.assertRaisesRegex(ValueError, "positive finite vmax"):
            hs.make_norm(data, "log", vmax=0.0)
        with self.assertRaisesRegex(ValueError, "log_floor_fraction"):
            hs.make_norm(data, "log", log_floor_fraction=1.0)
        with self.assertRaises(ValueError):
            hs.positive_floor(data, fraction=0.0)


class MaskedDataTests(unittest.TestCase):
    """A sample the caller masked out must not set a color limit."""

    def test_masked_outlier_does_not_set_the_intensity_limit(self):
        data = np.ma.masked_array([0.0, 1.0, 1e5], mask=[False, False, True])
        _, norm = hs.semantic_cmap_norm(data, "intensity")
        self.assertNotIsInstance(norm, LogNorm)
        self.assertEqual((norm.vmin, norm.vmax), (0.0, 1.0))
        self.assertAlmostEqual(float(norm(1.0)), 1.0)
        mapped = norm(data)
        self.assertTrue(np.ma.is_masked(mapped))
        np.testing.assert_allclose(mapped.compressed(), [0.0, 1.0])

    def test_masks_apply_to_every_limit_helper(self):
        data = np.ma.masked_array([1e-3, 1.0, 1e5], mask=[False, False, True])
        self.assertAlmostEqual(hs.make_norm(data, "log").vmax, 1.0)
        self.assertAlmostEqual(hs.make_norm(data, "log").vmin, 1e-3)
        self.assertAlmostEqual(hs.positive_floor(data), 1e-3)
        self.assertEqual(hs.make_norm(data, "linear").vmax, 1.0)
        lo, hi = hs.robust_limits(data, (0, 100))
        self.assertEqual((lo, hi), (1e-3, 1.0))
        _, norm = hs.semantic_cmap_norm(np.ma.masked_array([-0.2, 0.1, 50.0], mask=[0, 0, 1]), "residual")
        self.assertEqual((norm.vmin, norm.vmax), (-0.2, 0.2))

    def test_nan_and_inf_are_ignored_like_masked_values(self):
        data = np.array([0.0, 1.0, np.nan, np.inf, -np.inf])
        _, norm = hs.semantic_cmap_norm(data, "intensity")
        self.assertEqual((norm.vmin, norm.vmax), (0.0, 1.0))
        with self.assertRaises(ValueError):
            hs.make_norm(np.ma.masked_all(3), "linear")


class MiscTests(unittest.TestCase):
    def test_unknown_semantic_warns(self):
        with self.assertWarnsRegex(UserWarning, "Unknown semantic"):
            cmap, _ = hs.semantic_cmap_norm(np.array([0.0, 1.0]), "residuals")
        self.assertEqual(cmap, "viridis")

    def test_known_semantics_run_without_warnings(self):
        rng = np.random.default_rng(1)
        samples = {
            "magnitude": rng.random(16),
            "positive": rng.random(16),
            "intensity": rng.random(16) + 0.1,
            "psf": np.geomspace(1e-6, 1.0, 16),
            "field_intensity": rng.random(16) + 0.1,
            "phase": rng.uniform(-3.0, 3.0, 16),
            "residual": rng.normal(size=16),
            "difference": rng.normal(size=16),
            "correlation": rng.uniform(-1, 1, 16),
            "mask": rng.integers(0, 2, 16),
        }
        self.assertEqual(sorted(samples), sorted(hs.SEMANTICS))
        for name, data in samples.items():
            with self.subTest(semantic=name), warnings.catch_warnings():
                warnings.simplefilter("error")
                cmap, norm = hs.semantic_cmap_norm(data, name)
                colors = _rgb(cmap, norm, data)
                self.assertTrue(np.isfinite(colors).all())

    def test_extent_from_centers_pads_half_a_cell(self):
        x = np.arange(5.0)                 # centres 0..4, dx = 1
        y = np.linspace(-1.0, 1.0, 5)      # centres -1..1, dy = 0.5
        self.assertEqual(hs.extent_from_centers(x, y), (-0.5, 4.5, -1.25, 1.25))
        with self.assertRaises(ValueError):
            hs.extent_from_centers([0.0, 1.0, 3.0], y)
        with self.assertRaises(ValueError):
            hs.extent_from_centers([0.0], y)

    def test_extent_puts_pixel_centres_on_their_coordinates(self):
        import matplotlib.pyplot as plt

        x = np.linspace(10.0, 20.0, 6)
        y = np.linspace(0.0, 4.0, 3)
        fig, ax = plt.subplots()
        try:
            image = ax.imshow(np.zeros((y.size, x.size)), origin="lower", extent=hs.extent_from_centers(x, y))
            left, right, bottom, top = image.get_extent()
            centres_x = left + (np.arange(x.size) + 0.5) * (right - left) / x.size
            centres_y = bottom + (np.arange(y.size) + 0.5) * (top - bottom) / y.size
            np.testing.assert_allclose(centres_x, x)
            np.testing.assert_allclose(centres_y, y)
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
