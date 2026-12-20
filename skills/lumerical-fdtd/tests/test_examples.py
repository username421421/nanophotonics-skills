"""Physics and bookkeeping of the bundled examples, checked without a solver."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import _support
from _support import load_module, make_install, silence

grating = load_module(_support.EXAMPLES / "periodic_grating.py", "example_periodic_grating")
dipole = load_module(_support.EXAMPLES / "dipole_farfield.py", "example_dipole_farfield")
waveguide = load_module(_support.EXAMPLES / "waveguide_transmission.py", "example_waveguide")


# ---------------------------------------------------------------------------
# periodic_grating.py
# ---------------------------------------------------------------------------

class BlochAngleTests(unittest.TestCase):
    def center_nm(self, cfg):
        return cfg.center_wavelength_m / grating.NM

    def test_polar_angle_is_independent_of_azimuth(self):
        for phi in (0.0, 45.0, 90.0, 137.0, 225.0, 300.0):
            with self.subTest(phi=phi):
                cfg = grating.Config(angle_theta_deg=30.0, angle_phi_deg=phi)
                self.assertAlmostEqual(grating.bloch_angle_at(cfg, self.center_nm(cfg)), 30.0, places=9)

    def test_rectangular_cell_and_incident_index(self):
        cfg = grating.Config(angle_theta_deg=30.0, angle_phi_deg=45.0, pitch_x_nm=900.0,
                             pitch_y_nm=500.0, pillar_x_nm=300.0, pillar_y_nm=300.0,
                             background_index=1.5)
        self.assertAlmostEqual(grating.bloch_angle_at(cfg, self.center_nm(cfg)), 30.0, places=9)
        # Each component carries its own pitch and the incident index.
        kx, ky = cfg.bloch_k_bandstructure()
        k_par = 1.5 * math.sin(math.radians(30.0)) / cfg.center_wavelength_m
        self.assertAlmostEqual(kx / cfg.pitch_x_m, k_par * math.cos(math.radians(45.0)), delta=1e-3)
        self.assertAlmostEqual(ky / cfg.pitch_y_m, k_par * math.sin(math.radians(45.0)), delta=1e-3)

    def test_solver_values_are_used_when_given(self):
        cfg = grating.Config(angle_theta_deg=30.0, angle_phi_deg=90.0)
        # At phi = 90 deg the whole in-plane wavevector is ky; kx is zero.
        k = (0.0, cfg.pitch_y_m * math.sin(math.radians(30.0)) / cfg.center_wavelength_m)
        self.assertAlmostEqual(grating.bloch_angle_at(cfg, self.center_nm(cfg), k), 30.0, places=9)

    def test_angle_follows_wavelength_under_bloch(self):
        cfg = grating.Config(angle_theta_deg=30.0, angle_phi_deg=60.0)
        for wavelength in (cfg.wavelength_start_nm, cfg.wavelength_stop_nm):
            expected = math.degrees(math.asin(wavelength / self.center_nm(cfg) * 0.5))
            self.assertAlmostEqual(grating.bloch_angle_at(cfg, wavelength), expected, places=9)

    def test_evanescent_wavevector_is_nan(self):
        cfg = grating.Config(angle_theta_deg=80.0, wavelength_start_nm=1000.0,
                             wavelength_stop_nm=2500.0, z_min_nm=-4000.0, z_max_nm=4000.0)
        self.assertTrue(math.isnan(grating.bloch_angle_at(cfg, 2500.0)))


class DiffractionOrderTests(unittest.TestCase):
    def test_normal_incidence_cutoff_is_index_times_longest_pitch(self):
        self.assertAlmostEqual(grating.Config().first_order_cutoff_nm(), 700.0, places=9)
        cfg = grating.Config(pitch_x_nm=900.0, pitch_y_nm=500.0, pillar_x_nm=300.0,
                             pillar_y_nm=300.0, background_index=1.5)
        self.assertAlmostEqual(cfg.first_order_cutoff_nm(), 1350.0, places=9)
        # A higher-index output medium opens orders at longer wavelengths.
        self.assertAlmostEqual(cfg.first_order_cutoff_nm(index=2.0), 1800.0, places=9)

    def test_fixed_angle_cutoff_matches_the_grating_equation(self):
        cfg = grating.Config(angle_theta_deg=30.0, angle_phi_deg=0.0, use_bfast=True)
        # phi = 0, m = -1: lambda = pitch * (n + n sin(theta))
        self.assertAlmostEqual(grating.order_cutoff_nm(cfg, -1, 0), 700.0 * 1.5, places=9)
        self.assertAlmostEqual(grating.order_cutoff_nm(cfg, +1, 0), 700.0 * 0.5, places=9)

    def test_off_axis_azimuth_couples_both_lattice_directions(self):
        # phi = 90 deg: the x orders see no incident kx, but the incident ky still
        # shortens their cutoff to pitch_x * cos(theta). Two independent 1-D
        # gratings would say 900 nm.
        cfg = grating.Config(angle_theta_deg=30.0, angle_phi_deg=90.0, pitch_x_nm=900.0,
                             pitch_y_nm=500.0, pillar_x_nm=300.0, pillar_y_nm=300.0,
                             use_bfast=True)
        self.assertAlmostEqual(grating.order_cutoff_nm(cfg, 1, 0),
                               900.0 * math.cos(math.radians(30.0)), places=9)
        self.assertAlmostEqual(grating.order_cutoff_nm(cfg, 0, -1), 500.0 * 1.5, places=9)
        self.assertAlmostEqual(cfg.first_order_cutoff_nm(),
                               900.0 * math.cos(math.radians(30.0)), places=9)

    def test_cutoff_agrees_with_the_propagating_order_list(self):
        for bfast in (True, False):
            cfg = grating.Config(angle_theta_deg=20.0, angle_phi_deg=30.0, pitch_x_nm=800.0,
                                 pitch_y_nm=600.0, wavelength_start_nm=500.0,
                                 wavelength_stop_nm=1500.0, use_bfast=bfast)
            cutoff = cfg.first_order_cutoff_nm()
            with self.subTest(bfast=bfast):
                self.assertEqual(grating.propagating_orders(cfg, cutoff * 1.001), [(0, 0)])
                self.assertGreater(len(grating.propagating_orders(cfg, cutoff * 0.999)), 1)


def brute_force_orders(cfg, wavelength_nm, reach):
    """Every (m, p) with |m|, |p| <= reach that satisfies |q_mp| <= n / lambda."""
    qx, qy = grating.in_plane_q(cfg, wavelength_nm)
    limit = cfg.background_index / (wavelength_nm * grating.NM)
    return sorted(
        (m, p)
        for m in range(-reach, reach + 1) for p in range(-reach, reach + 1)
        if math.hypot(qx + m / cfg.pitch_x_m, qy + p / cfg.pitch_y_m) <= limit * (1.0 + 1e-12)
    )


class LargeCellOrderTests(unittest.TestCase):
    """A cell many wavelengths wide: the order search must not stop at a fixed order."""

    WIDE = dict(pitch_x_nm=12000.0, pitch_y_nm=12000.0, pillar_x_nm=4000.0, pillar_y_nm=4000.0,
                wavelength_start_nm=1400.0, wavelength_stop_nm=1700.0,
                z_min_nm=-4000.0, z_max_nm=4000.0)

    def test_there_is_no_fixed_maximum_order(self):
        self.assertFalse(hasattr(grating, "MAX_ORDER"))

    def test_high_orders_of_a_12_um_cell_are_listed_at_1550_nm(self):
        cfg = grating.Config(**self.WIDE)
        orders = grating.propagating_orders(cfg, 1550.0)
        # 12000 / 1550 = 7.74: orders up to |m| = 7 propagate on each axis.
        self.assertIn((-4, 0), orders)
        self.assertIn((7, 0), orders)
        self.assertIn((0, -7), orders)
        self.assertNotIn((8, 0), orders)
        self.assertEqual(sorted(orders), brute_force_orders(cfg, 1550.0, reach=40))
        self.assertAlmostEqual(cfg.first_order_cutoff_nm(), 12000.0, places=6)

    def test_bloch_cutoff_comes_from_the_nearest_reciprocal_lattice_vector(self):
        cfg = grating.Config(angle_theta_deg=30.0, angle_phi_deg=0.0, **self.WIDE)
        self.assertFalse(cfg.fixed_angle)
        center_nm = cfg.center_wavelength_m / grating.NM
        # q_incident = sin(30 deg) / lambda_c along x. Order (-4, 0) lands nearest to
        # zero in-plane wavevector, so it has the longest cutoff - about 130 um,
        # not the 13.2 um a search capped at |m| = 3 reports.
        expected = 1.0 / abs(0.5 / center_nm - 4.0 / 12000.0)
        self.assertAlmostEqual(cfg.first_order_cutoff_nm(), expected, delta=expected * 1e-9)
        self.assertGreater(cfg.first_order_cutoff_nm(), 120000.0)
        self.assertAlmostEqual(grating.order_cutoff_nm(cfg, -4, 0), expected, delta=expected * 1e-9)
        self.assertIn((-4, 0), grating.propagating_orders(cfg, 1550.0))
        self.assertEqual(sorted(grating.propagating_orders(cfg, 1550.0)),
                         brute_force_orders(cfg, 1550.0, reach=40))

    def test_longest_cutoff_matches_a_brute_force_search(self):
        cases = (
            dict(angle_theta_deg=30.0, angle_phi_deg=0.0, use_bfast=True, **self.WIDE),
            dict(angle_theta_deg=30.0, angle_phi_deg=0.0, **self.WIDE),
            dict(angle_theta_deg=55.0, angle_phi_deg=37.0, **{**self.WIDE, "pitch_y_nm": 7000.0}),
            dict(angle_theta_deg=70.0, angle_phi_deg=20.0, use_bfast=True,
                 **{**self.WIDE, "pitch_y_nm": 5000.0}),
        )
        for overrides in cases:
            cfg = grating.Config(**overrides)
            brute = max(grating.order_cutoff_nm(cfg, m, p)
                        for m in range(-60, 61) for p in range(-60, 61) if (m, p) != (0, 0))
            with self.subTest(bfast=cfg.use_bfast, theta=cfg.angle_theta_deg):
                self.assertAlmostEqual(cfg.first_order_cutoff_nm(), brute, delta=brute * 1e-9)

    def test_fixed_angle_cutoff_of_the_wide_cell(self):
        cfg = grating.Config(angle_theta_deg=30.0, angle_phi_deg=0.0, use_bfast=True, **self.WIDE)
        # m = -1 at phi = 0: pitch * (n + n sin(theta)) = 12000 * 1.5
        self.assertAlmostEqual(cfg.first_order_cutoff_nm(), 18000.0, places=6)


class DiffractionReportTests(unittest.TestCase):
    """The specular / INSIDE / WHOLE band verdict, with the order lists at both band ends."""

    def test_wide_bloch_cell_diffracts_across_the_whole_band(self):
        cfg = grating.Config(angle_theta_deg=30.0, angle_phi_deg=0.0,
                             **LargeCellOrderTests.WIDE)
        report = grating.diffraction_report(cfg)
        self.assertEqual(report["status"], "whole band")
        self.assertIn((-4, 0), report["orders_at_short"])
        self.assertIn((-4, 0), report["orders_at_long"])
        self.assertGreater(report["cutoff_nm"], report["long_nm"])

    def test_subwavelength_cell_is_specular(self):
        report = grating.diffraction_report(grating.Config())
        self.assertEqual(report["status"], "specular")
        self.assertEqual(report["orders_at_short"], [])
        self.assertEqual(report["orders_at_long"], [])
        self.assertAlmostEqual(report["cutoff_nm"], 700.0, places=9)

    def test_cutoff_inside_the_band_is_reported_as_inside(self):
        cfg = grating.Config(pitch_x_nm=1500.0, pitch_y_nm=1500.0)
        report = grating.diffraction_report(cfg)
        self.assertLess(report["short_nm"], report["cutoff_nm"])
        self.assertLess(report["cutoff_nm"], report["long_nm"])
        self.assertEqual(report["status"], "inside")
        self.assertEqual(sorted(report["orders_at_short"]), [(-1, 0), (0, -1), (0, 1), (1, 0)])
        self.assertEqual(report["orders_at_long"], [])

    def test_band_given_long_end_first_is_still_checked_at_both_ends(self):
        cfg = grating.Config(pitch_x_nm=1600.0, pitch_y_nm=1600.0,
                             wavelength_start_nm=1700.0, wavelength_stop_nm=1400.0)
        report = grating.diffraction_report(cfg)
        self.assertEqual((report["short_nm"], report["long_nm"]), (1400.0, 1700.0))
        self.assertEqual(report["status"], "inside")

    def test_long_order_lists_are_summarized_with_a_count(self):
        cfg = grating.Config(**LargeCellOrderTests.WIDE)
        orders = [o for o in grating.propagating_orders(cfg, 1550.0) if o != (0, 0)]
        text = grating.format_orders(orders)
        self.assertIn("%d in total" % len(orders), text)
        self.assertTrue(text.startswith("(-1, 0)"))
        self.assertEqual(grating.format_orders([]), "none")

    def test_printed_lines_follow_the_verdict(self):
        specular = grating.diffraction_lines(grating.diffraction_report(grating.Config()))
        self.assertEqual(len(specular), 1)
        self.assertIn("no order other than (0, 0) propagates anywhere in the 1400-1700 nm band",
                      specular[0])
        self.assertIn("700 nm", specular[0])
        inside = grating.diffraction_lines(grating.diffraction_report(
            grating.Config(pitch_x_nm=1500.0, pitch_y_nm=1500.0)))
        self.assertIn("INSIDE the 1400-1700 nm band, over 1400-1500 nm", inside[0])
        self.assertIn("at 1400 nm: (m, p) = (-1, 0), (0, -1), (0, 1), (1, 0)", inside[1])
        self.assertIn("at 1700 nm: (m, p) = none", inside[2])
        self.assertEqual(len(inside), 3)   # every order here is listed at a band end
        whole = grating.diffraction_lines(grating.diffraction_report(
            grating.Config(angle_theta_deg=30.0, **LargeCellOrderTests.WIDE)))
        self.assertIn("across the WHOLE 1400-1700 nm band", whole[0])


# Fixed angle, incident index 2, and an output medium of index 1: n_inc*sin(theta)
# = 1.73 exceeds the output index, so an order propagates there only between two
# wavelengths. For order (-1, 0) both lie inside the 1400-1700 nm band.
INTERIOR_ORDER = dict(use_bfast=True, background_index=2.0, pitch_x_nm=1095.0,
                      pitch_y_nm=400.0, angle_theta_deg=60.0, angle_phi_deg=35.2)
INTERIOR_INDEX = 1.0


def scan_band(cfg, index, samples=801):
    """Brute force over wavelength: {(m, p): mask of the samples where it propagates}.

    Written from the propagation inequality alone, |q_incident + g| <= index /
    lambda at every sampled wavelength, so it shares nothing with
    order_interval_nm() or the candidate search of orders_in_band().
    """
    short_nm = min(cfg.wavelength_start_nm, cfg.wavelength_stop_nm)
    long_nm = max(cfg.wavelength_start_nm, cfg.wavelength_stop_nm)
    wavelengths = np.linspace(short_nm, long_nm, samples)
    s = cfg.background_index * math.sin(math.radians(cfg.angle_theta_deg))
    phi = math.radians(cfg.angle_phi_deg)
    if cfg.use_bfast or cfg.angle_theta_deg == 0.0:
        at_nm = wavelengths                                   # the angle is held
    else:
        l1, l2 = cfg.wavelength_start_nm, cfg.wavelength_stop_nm
        at_nm = np.full(samples, 2.0 * l1 * l2 / (l1 + l2))   # the wavevector is held
    qx, qy = s * math.cos(phi) / at_nm, s * math.sin(phi) / at_nm
    reach = int(math.ceil((index + abs(s)) * max(cfg.pitch_x_nm, cfg.pitch_y_nm) / short_nm)) + 2
    orders = np.arange(-reach, reach + 1)
    gx = orders[:, None, None] / cfg.pitch_x_nm
    gy = orders[None, :, None] / cfg.pitch_y_nm
    propagating = np.hypot(qx[None, None, :] + gx, qy[None, None, :] + gy) <= index / wavelengths
    seen = {}
    for i, j in zip(*np.nonzero(propagating.any(axis=2))):
        order = (int(orders[i]), int(orders[j]))
        if order != (0, 0):
            seen[order] = propagating[i, j]
    return wavelengths, seen


class OrderIntervalTests(unittest.TestCase):
    """An order propagates on a wavelength INTERVAL; the band ends alone can miss it."""

    def test_order_that_propagates_only_inside_the_band_is_reported(self):
        cfg = grating.Config(**INTERIOR_ORDER)
        self.assertEqual((cfg.wavelength_start_nm, cfg.wavelength_stop_nm), (1400.0, 1700.0))
        # The order is there at 1550 nm and at neither band end.
        self.assertIn((-1, 0), grating.propagating_orders(cfg, 1550.0, INTERIOR_INDEX))
        report = grating.diffraction_report(cfg, index=INTERIOR_INDEX)
        self.assertEqual(report["orders_at_short"], [])
        self.assertEqual(report["orders_at_long"], [])
        self.assertEqual(report["status"], "inside")       # was "specular"
        self.assertEqual(report["orders_in_band"], [(-1, 0)])
        low, high = report["order_ranges_nm"][(-1, 0)]
        self.assertAlmostEqual(low, 1488.07, delta=0.01)
        self.assertAlmostEqual(high, 1611.52, delta=0.01)
        self.assertEqual(report["diffracting_nm"], [(low, high)])
        lines = grating.diffraction_lines(report)
        self.assertIn("INSIDE the 1400-1700 nm band, over 1488-1612 nm", lines[0])
        self.assertIn("at neither end, only in between: (m, p) = (-1, 0) over 1488-1612 nm",
                      lines[-1])

    def test_interval_ends_are_the_two_roots_of_the_propagation_condition(self):
        cfg = grating.Config(**INTERIOR_ORDER)
        low, high = grating.order_interval_nm(cfg, -1, 0, INTERIOR_INDEX)
        s = 2.0 * math.sin(math.radians(60.0))
        for edge in (low, high):
            # |s + lambda * g| = index exactly at both ends
            magnitude = math.hypot(s * math.cos(math.radians(35.2)) - edge / 1095.0,
                                   s * math.sin(math.radians(35.2)))
            self.assertAlmostEqual(magnitude, INTERIOR_INDEX, places=9)
        for wavelength, expected in ((low * 0.999, False), (low * 1.001, True),
                                     (high * 0.999, True), (high * 1.001, False)):
            with self.subTest(wavelength=wavelength):
                found = (-1, 0) in grating.propagating_orders(cfg, wavelength, INTERIOR_INDEX)
                self.assertEqual(found, expected)
        # The cutoff is the upper end, and only the upper end.
        self.assertEqual(grating.order_cutoff_nm(cfg, -1, 0, INTERIOR_INDEX), high)

    def test_interval_starts_at_zero_in_the_incident_medium(self):
        cfg = grating.Config(angle_theta_deg=30.0, angle_phi_deg=0.0, use_bfast=True)
        low, high = grating.order_interval_nm(cfg, -1, 0)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 700.0 * 1.5, places=9)
        # The same geometry seen from its own incident medium: no lower limit, so
        # the order that is there at the long end is there across the whole band.
        cfg = grating.Config(**INTERIOR_ORDER)
        report = grating.diffraction_report(cfg)
        self.assertEqual(report["status"], "whole band")
        self.assertTrue(all(span[0] == 1400.0 for span in report["order_ranges_nm"].values()))

    def test_orders_and_media_with_no_propagation_at_all(self):
        cfg = grating.Config(**INTERIOR_ORDER)
        self.assertIsNone(grating.order_interval_nm(cfg, 1, 0, INTERIOR_INDEX))
        self.assertEqual(grating.order_cutoff_nm(cfg, 1, 0, INTERIOR_INDEX), 0.0)
        # The zeroth order is totally internally reflected: n_inc*sin(theta) > index.
        self.assertIsNone(grating.order_interval_nm(cfg, 0, 0, INTERIOR_INDEX))
        self.assertEqual(grating.order_interval_nm(cfg, 0, 0), (0.0, float("inf")))

    def test_band_outside_the_interval_is_specular_whatever_the_cutoff_says(self):
        # Order (-1, 0) propagates over 1488-1612 nm only. A band below that is
        # specular in the output medium although the cutoff lies above the band.
        cfg = grating.Config(wavelength_start_nm=1250.0, wavelength_stop_nm=1450.0,
                             **INTERIOR_ORDER)
        report = grating.diffraction_report(cfg, index=INTERIOR_INDEX)
        self.assertEqual(report["status"], "specular")
        self.assertEqual(report["orders_in_band"], [])
        self.assertGreater(report["cutoff_nm"], report["long_nm"])
        self.assertEqual(scan_band(cfg, INTERIOR_INDEX)[1], {})
        line, = grating.diffraction_lines(report)
        self.assertIn("no order other than (0, 0) propagates anywhere in the 1250-1450 nm band",
                      line)
        # A band that reaches the interval from below sees the order at its long end only.
        cfg = grating.Config(wavelength_start_nm=1300.0, wavelength_stop_nm=1550.0,
                             **INTERIOR_ORDER)
        report = grating.diffraction_report(cfg, index=INTERIOR_INDEX)
        self.assertEqual(report["status"], "inside")
        self.assertEqual(report["orders_at_short"], [])
        self.assertEqual(report["orders_at_long"], [(-1, 0)])
        low, high = report["order_ranges_nm"][(-1, 0)]
        self.assertAlmostEqual(low, 1488.07, delta=0.01)
        self.assertEqual(high, 1550.0)

    def test_bloch_run_has_a_single_upper_cutoff(self):
        # Same geometry under Bloch boundaries: the in-plane wavevector is held,
        # |q + g| <= index / lambda has one upper cutoff, and an order present at
        # the long end is present at every shorter wavelength.
        cfg = grating.Config(**{**INTERIOR_ORDER, "use_bfast": False})
        self.assertFalse(cfg.fixed_angle)
        for m, p in ((-1, 0), (-2, 0), (0, -1), (1, 1)):
            low, high = grating.order_interval_nm(cfg, m, p, INTERIOR_INDEX)
            self.assertEqual(low, 0.0)
            self.assertEqual(high, grating.order_cutoff_nm(cfg, m, p, INTERIOR_INDEX))
        for index in (INTERIOR_INDEX, 1.5, None):
            report = grating.diffraction_report(cfg, index=index)
            wavelengths, seen = scan_band(cfg, cfg.background_index if index is None else index)
            with self.subTest(index=index):
                self.assertEqual(sorted(seen), report["orders_in_band"])
                for order, mask in seen.items():
                    self.assertTrue(mask[0], "a Bloch order must reach the short end of the band")
                    self.assertEqual(report["order_ranges_nm"][order][0], 1400.0)
                at_an_end = bool(report["orders_at_short"] or report["orders_at_long"])
                self.assertEqual(report["status"] != "specular", at_an_end)


class BandScanTests(unittest.TestCase):
    """diffraction_report() against a brute-force scan over wavelength."""

    CASES = 60
    SAMPLES = 801

    def broad_case(self, rng):
        """Angle, azimuth, both pitches, both indices and the band, all independent."""
        short = rng.uniform(500.0, 1500.0)
        cfg = grating.Config(
            use_bfast=rng.random() < 0.5, background_index=rng.uniform(1.0, 2.5),
            angle_theta_deg=rng.uniform(5.0, 80.0), angle_phi_deg=rng.uniform(0.0, 360.0),
            pitch_x_nm=rng.uniform(300.0, 2500.0), pitch_y_nm=rng.uniform(300.0, 2500.0),
            pillar_x_nm=100.0, pillar_y_nm=100.0,
            wavelength_start_nm=short, wavelength_stop_nm=short + rng.uniform(100.0, 600.0))
        return cfg, rng.uniform(1.0, 2.5)

    def aimed_case(self, rng):
        """A fixed-angle case of the kind the two band ends cannot see.

        The output index is below s = n_inc*sin(theta), where order (-1, 0)
        propagates over pitch_x * (s*cos(phi) -/+ sqrt(index^2 - s^2*sin(phi)^2)).
        The azimuth is chosen so that this interval is middle * (1 -/+ spread)
        with a spread comparable to the band's own, and pitch_x puts its middle
        somewhere in the band: inside it, across one end, or across both. A short
        pitch_y keeps most other orders out of the band.
        """
        while True:
            n_inc = rng.uniform(1.4, 2.5)
            theta = rng.uniform(50.0, 80.0)
            s = n_inc * math.sin(math.radians(theta))            # at least 1.07
            index = rng.uniform(1.0, s)
            short = rng.uniform(500.0, 1500.0)
            long = short + rng.uniform(100.0, 600.0)
            spread = min((long - short) / (long + short) * rng.uniform(0.1, 1.5), 0.9 * index / s)
            u = math.sqrt((index ** 2 - (spread * s) ** 2) / (index ** 2 * (1.0 - spread ** 2)))
            phi = math.degrees(math.asin(u * index / s)) * rng.choice((-1, 1))
            pitch_x = rng.uniform(short, long) / (s * math.cos(math.radians(phi)))
            if pitch_x <= 2500.0:
                break
        cfg = grating.Config(
            use_bfast=True, background_index=n_inc, angle_theta_deg=theta, angle_phi_deg=phi,
            pitch_x_nm=pitch_x, pitch_y_nm=short / rng.uniform(1.5, 6.0),
            pillar_x_nm=100.0, pillar_y_nm=100.0,
            wavelength_start_nm=short, wavelength_stop_nm=long)
        return cfg, index

    def random_case(self, rng, case):
        return self.aimed_case(rng) if case % 2 else self.broad_case(rng)

    def test_random_configurations_match_the_scan(self):
        rng = random.Random(20261220)
        missed_by_the_band_ends = 0
        bloch_cases = 0
        for case in range(self.CASES):
            cfg, index = self.random_case(rng, case)
            report = grating.diffraction_report(cfg, index=index)
            wavelengths, seen = scan_band(cfg, index, self.SAMPLES)
            step = wavelengths[1] - wavelengths[0]
            ranges = report["order_ranges_nm"]
            with self.subTest(case=case, bfast=cfg.use_bfast):
                # Every order the scan sees is reported, over the samples the scan saw it at.
                for order, mask in seen.items():
                    self.assertIn(order, ranges)
                    hits = np.nonzero(mask)[0]
                    self.assertEqual(hits[-1] - hits[0] + 1, hits.size, "one interval per order")
                    low, high = ranges[order]
                    self.assertLessEqual(low, wavelengths[hits[0]] + 1e-6)
                    self.assertGreater(low, wavelengths[hits[0]] - step - 1e-6)
                    self.assertGreaterEqual(high, wavelengths[hits[-1]] - 1e-6)
                    self.assertLess(high, wavelengths[hits[-1]] + step + 1e-6)
                # Nothing is reported that the scan would have had to see.
                for order, (low, high) in ranges.items():
                    if high - low > 1.001 * step:
                        self.assertIn(order, seen)
                # The merged ranges are the wavelengths at which the scan finds an order.
                covered = np.zeros(self.SAMPLES, dtype=bool)
                near_an_edge = np.zeros(self.SAMPLES, dtype=bool)
                for low, high in report["diffracting_nm"]:
                    covered |= (wavelengths >= low) & (wavelengths <= high)
                    near_an_edge |= (np.abs(wavelengths - low) < 1e-6) | (np.abs(wavelengths - high) < 1e-6)
                scanned = np.zeros(self.SAMPLES, dtype=bool)
                for mask in seen.values():
                    scanned |= mask
                self.assertTrue(np.array_equal(covered[~near_an_edge], scanned[~near_an_edge]))
                # ... and the verdict says the same thing as those ranges.
                if seen:
                    self.assertNotEqual(report["status"], "specular")
                if report["status"] == "specular":
                    self.assertEqual(seen, {})
                    self.assertEqual(report["diffracting_nm"], [])
                if report["status"] == "whole band":
                    self.assertTrue(scanned.all())
                    self.assertEqual(report["diffracting_nm"],
                                     [(report["short_nm"], report["long_nm"])])
                if not cfg.fixed_angle:
                    bloch_cases += 1
                    self.assertTrue(all(span[0] == report["short_nm"] for span in ranges.values()))
            if seen and not report["orders_at_short"] and not report["orders_at_long"]:
                missed_by_the_band_ends += 1
        # The sample must contain what this guards against: bands that the two
        # band ends alone would have called specular.
        self.assertGreaterEqual(missed_by_the_band_ends, 3)
        self.assertGreaterEqual(bloch_cases, 10)

    def test_incident_medium_orders_always_reach_the_short_end(self):
        rng = random.Random(4)
        for case in range(20):
            cfg, _index = self.random_case(rng, case)
            report = grating.diffraction_report(cfg)
            wavelengths, seen = scan_band(cfg, cfg.background_index, self.SAMPLES)
            with self.subTest(case=case):
                self.assertEqual(sorted(seen), report["orders_in_band"])
                self.assertTrue(all(mask[0] for mask in seen.values()))
                self.assertTrue(all(span[0] == report["short_nm"]
                                    for span in report["order_ranges_nm"].values()))


# ---------------------------------------------------------------------------
# dipole_farfield.py
# ---------------------------------------------------------------------------

class PatternMetricTests(unittest.TestCase):
    def setUp(self):
        self.theta = np.linspace(0.0, math.pi, 721)
        self.phi = np.linspace(0.0, 2.0 * math.pi, 73)

    def test_isotropic_pattern(self):
        radiance = np.full((self.phi.size, self.theta.size), 3.7)
        metrics = dipole.pattern_metrics(radiance, self.theta, self.phi, 60.0)
        self.assertTrue(np.allclose(metrics["directivity"], 1.0, atol=1e-5))
        self.assertAlmostEqual(metrics["upper_fraction"], 0.5, places=5)
        # A 60 degree cone holds (1 - cos 60)/2 = 1/4 of an isotropic pattern,
        # and half of the upper hemisphere - neither number is a directivity.
        self.assertAlmostEqual(metrics["cone_of_radiated"], 0.25, places=5)
        self.assertAlmostEqual(metrics["cone_of_upper"], 0.5, places=5)

    def test_dipole_pattern_has_directivity_three_halves(self):
        radiance = np.repeat((np.sin(self.theta) ** 2)[None, :], self.phi.size, axis=0)
        metrics = dipole.pattern_metrics(radiance, self.theta, self.phi, 30.0)
        self.assertAlmostEqual(float(metrics["directivity"].max()), 1.5, places=4)
        c = math.cos(math.radians(30.0))
        self.assertAlmostEqual(metrics["cone_of_radiated"], (2.0 / 3.0 - c + c ** 3 / 3.0) / (4.0 / 3.0),
                               places=5)


class ConeIntegrationTests(unittest.TestCase):
    """Collection fractions on the example's own 2 degree grid.

    An isotropic emitter puts (1 - cos a) / 2 of its power into a cone of half
    angle a. The tolerance is 0.1 % of that value: what trapezoidal integration
    on a 2 degree grid delivers when the last, partial interval is integrated
    from an interpolated integrand.
    """

    RELATIVE_TOLERANCE = 1e-3

    def setUp(self):
        cfg = dipole.Config()
        self.theta, self.phi = dipole.sphere_grid(cfg)[:2]
        self.assertEqual(self.theta.size, 91)  # 2 degree steps
        self.isotropic = np.full((self.phi.size, self.theta.size), 3.7)

    def cone(self, half_angle_deg, radiance=None):
        radiance = self.isotropic if radiance is None else radiance
        return dipole.pattern_metrics(radiance, self.theta, self.phi, half_angle_deg)

    def test_isotropic_cone_fractions_match_the_closed_form(self):
        # 1 and 0.5 degrees end inside the first 2 degree interval; 31 degrees
        # ends between two samples; 30 and 90 degrees land on samples.
        for half_angle in (0.5, 1.0, 30.0, 31.0, 90.0):
            expected = (1.0 - math.cos(math.radians(half_angle))) / 2.0
            with self.subTest(half_angle=half_angle):
                got = self.cone(half_angle)["cone_of_radiated"]
                self.assertAlmostEqual(got / expected, 1.0, delta=self.RELATIVE_TOLERANCE)

    def test_one_degree_cone_is_not_doubled(self):
        # Interpolating the cumulative integral gave 0.00015229 here, twice the
        # true (1 - cos 1 deg) / 2 = 0.00007615.
        self.assertAlmostEqual(self.cone(1.0)["cone_of_radiated"], 0.00007615, delta=1e-7)

    def test_ninety_degree_cone_is_the_upper_hemisphere(self):
        metrics = self.cone(90.0)
        self.assertAlmostEqual(metrics["cone_of_upper"], 1.0, places=12)
        self.assertAlmostEqual(metrics["cone_of_radiated"], metrics["upper_fraction"], places=12)

    def test_share_of_the_upper_hemisphere_never_exceeds_one(self):
        for half_angle in (0.5, 1.0, 17.3, 45.0, 89.0, 90.0):
            with self.subTest(half_angle=half_angle):
                self.assertLessEqual(self.cone(half_angle)["cone_of_upper"], 1.0 + 1e-12)

    def test_cone_wider_than_the_hemisphere_is_an_error(self):
        # Taken at face value, a 120 degree "cone" would hold 1.5 of the upper hemisphere.
        for half_angle in (120.0, 90.001, 180.0, 0.0, -10.0, float("nan")):
            with self.subTest(half_angle=half_angle):
                with self.assertRaises(ValueError):
                    self.cone(half_angle)

    def test_command_line_rejects_the_angle_before_anything_is_built(self):
        for value in ("120", "0", "-5"):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit) as raised:
                    dipole.parse_args(["--cone-half-angle-deg=" + value])
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("(0, 90]", stderr.getvalue())
        self.assertEqual(dipole.parse_args(["--cone-half-angle-deg", "90"]).cone_half_angle_deg, 90.0)

    def test_powers_that_cannot_normalize_are_errors(self):
        dark = np.zeros_like(self.isotropic)
        with self.assertRaises(ValueError):
            self.cone(30.0, dark)                      # P_rad = 0
        lower_only = self.isotropic * (self.theta > 0.5 * math.pi)[None, :]
        with self.assertRaises(ValueError):
            self.cone(30.0, lower_only)                # P_upper = 0
        for bad in (float("nan"), float("inf"), -1.0):
            spoiled = self.isotropic.copy()
            spoiled[3, 40] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.cone(30.0, spoiled)

    def test_partial_sphere_is_not_normalized_as_if_it_were_whole(self):
        half = self.theta <= 0.5 * math.pi + 1e-12
        with self.assertRaises(ValueError):
            dipole.pattern_metrics(self.isotropic[:, half], self.theta[half], self.phi, 30.0)
        with self.assertRaises(ValueError):                 # phi over half a turn
            dipole.pattern_metrics(self.isotropic[:37, :], self.theta, self.phi[:37], 30.0)

    def test_radiated_power_is_returned_in_absolute_units(self):
        # 3.7 W/sr over 4 pi sr
        self.assertAlmostEqual(self.cone(30.0)["p_rad"] / (3.7 * 4.0 * math.pi), 1.0, delta=2e-4)


BASE_BCS = {"x min bc": "PML", "x max bc": "PML", "y min bc": "PML", "y max bc": "PML",
            "z min bc": "PML", "z max bc": "PML"}


class FakeDipoleSession:
    """A solved project whose far field is that of a z dipole, all through ff_z2."""

    def __init__(self, bcs, status=2.0, dipole_power=3.0, disk_radius=1.8e-7,
                 source_power=2.0, emitter_theta=0.0, emitter_phi=0.0, unreadable=()):
        self.bcs = bcs
        self.status = status
        self.dipole_power = dipole_power
        self.disk_radius = disk_radius
        self.source_power = source_power
        # What the project's dipole source reads back: 0, 0 is a z dipole.
        self.emitter = {"theta": emitter_theta, "phi": emitter_phi, "x": 0.0, "y": 0.0}
        self.unreadable = set(unreadable)  # (object, property) pairs that raise
        self.frequencies = np.linspace(4.3e14, 5.0e14, 5)
        self.symmetric = any(bcs[k] != "PML" for k in ("x min bc", "y min bc"))
        self.closed = False

    def getnamed(self, name, prop):
        if (name, prop) in self.unreadable:
            raise RuntimeError("the requested property %r could not be read" % prop)
        if name == "FDTD" and prop in self.bcs:
            return self.bcs[prop]
        if name == "emitter" and prop in self.emitter:
            return self.emitter[prop]
        if prop == "material":
            return "TiO2 (Titanium Dioxide) - Devore"
        if prop == "index":
            raise RuntimeError("the requested property 'index' is inactive")
        if name == "disk_tio2" and prop == "radius":
            return self.disk_radius
        if prop in ("background material", "dipole type"):
            return "text value"
        return 1.25

    def getresult(self, name, result):
        return self.status

    def getdata(self, name, key):
        return self.frequencies.reshape(-1, 1)

    def havedata(self, name):
        omitted = self.symmetric and name in ("ff_x1", "ff_y1")
        return 0.0 if omitted else 1.0

    def farfieldexact(self, name, x, y, z, findex):
        field = np.zeros((x.size, 3), dtype=complex)
        if name != "ff_z2":
            return field
        r = np.sqrt(x * x + y * y + z * z)
        rho = np.sqrt(x * x + y * y)
        cos_t, sin_t = z / r, rho / r
        cos_p = np.where(rho > 0, x / np.where(rho > 0, rho, 1.0), 1.0)
        sin_p = np.where(rho > 0, y / np.where(rho > 0, rho, 1.0), 0.0)
        # E = sin(theta) theta_hat
        field[:, 0] = sin_t * cos_t * cos_p
        field[:, 1] = sin_t * cos_t * sin_p
        field[:, 2] = -sin_t * sin_t
        return field

    def transmission(self, name):
        return np.full(self.frequencies.size, 1.0 if name == "ff_z2" else 0.0)

    def sourcepower(self, f):
        return np.full(np.asarray(f).size, self.source_power)

    def dipolepower(self, f):
        return np.full(np.asarray(f).size, self.dipole_power)

    def close(self):
        self.closed = True


class XDipoleSession(FakeDipoleSession):
    """The same project with the far field of an x dipole, which depends on phi:
    U ~ 1 - sin^2(theta) cos^2(phi), so D = 1.5 at every theta on the phi = 90 deg cut."""

    def farfieldexact(self, name, x, y, z, findex):
        field = np.zeros((x.size, 3), dtype=complex)
        if name != "ff_z2":
            return field
        r = np.sqrt(x * x + y * y + z * z)
        sx, sy, sz = x / r, y / r, z / r
        # E = (r_hat . x_hat) r_hat - x_hat
        field[:, 0] = sx * sx - 1.0
        field[:, 1] = sx * sy
        field[:, 2] = sx * sz
        return field


class FakeLumapi:
    def __init__(self, session):
        self.session = session

    def FDTD(self, filename=None, hide=True):
        return self.session


class PhiGridTests(unittest.TestCase):
    """The stored cuts are read at phi = 0 and 90 deg, so the grid has to hold them."""

    def phi_deg(self, step):
        return np.rad2deg(dipole.sphere_grid(dipole.Config(phi_step_deg=step))[1])

    def test_default_step_is_kept(self):
        phi = self.phi_deg(dipole.Config.phi_step_deg)
        self.assertEqual(phi.size, 73)
        self.assertTrue(np.allclose(np.diff(phi), 5.0, atol=1e-9))

    def test_forty_degree_request_becomes_thirty(self):
        self.assertTrue(np.allclose(self.phi_deg(40.0), np.arange(0.0, 361.0, 30.0), atol=1e-9))
        # A literal 40 degree grid (0, 40, 80, ...) has no sample at 90 deg; its nearest is 80.
        literal = np.linspace(0.0, 360.0, int(round(360.0 / 40.0)) + 1)
        self.assertAlmostEqual(float(literal[np.argmin(np.abs(literal - 90.0))]), 80.0, places=9)

    def test_every_step_gives_a_uniform_grid_with_the_cardinal_azimuths(self):
        for step in (0.5, 1.0, 3.0, 5.0, 7.0, 13.0, 22.5, 40.0, 45.0, 60.0, 89.0, 90.0, 120.0, 400.0):
            phi = self.phi_deg(step)
            intervals = phi.size - 1
            with self.subTest(step=step):
                self.assertEqual(intervals % 4, 0)
                self.assertEqual(intervals, dipole.phi_intervals(step))
                self.assertTrue(np.allclose(np.diff(phi), 360.0 / intervals, atol=1e-9))
                # At most the requested step, and no finer than that requires.
                self.assertLessEqual(360.0 / intervals, min(step, 90.0) + 1e-9)
                if intervals > 4:
                    self.assertGreater(360.0 / (intervals - 4), step + 1e-9)
                for azimuth in (0.0, 90.0, 180.0, 270.0, 360.0):
                    self.assertLess(float(np.min(np.abs(phi - azimuth))), 1e-9)
                self.assertEqual(dipole.cut_samples(np.deg2rad(phi)),
                                 {"phi_0_deg": 0, "phi_90_deg": intervals // 4})

    def test_steps_that_are_not_positive_numbers_are_errors(self):
        for step in (0.0, -5.0, float("nan"), float("inf")):
            with self.subTest(step=step), self.assertRaises(ValueError):
                dipole.phi_intervals(step)
        for value in ("0", "-5", "nan", "inf"):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit) as raised:
                    dipole.parse_args(["--phi-step-deg=" + value])
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("--phi-step-deg", stderr.getvalue())
        self.assertEqual(dipole.parse_args(["--phi-step-deg", "40"]).phi_step_deg, 40.0)

    def test_a_grid_without_ninety_degrees_is_refused_not_relabelled(self):
        coarse = np.linspace(0.0, 2.0 * math.pi, 10)       # 40 degree steps
        with self.assertRaises(ValueError) as caught:
            dipole.cut_samples(coarse)
        self.assertIn("phi_90_deg", str(caught.exception))
        self.assertIn("the nearest is 80 deg", str(caught.exception))
        # Within the tolerance is the azimuth; outside it is not.
        grid = np.deg2rad(np.array([0.0, 90.0 + 5e-7, 180.0, 270.0, 360.0]))
        self.assertEqual(dipole.cut_samples(grid)["phi_90_deg"], 1)
        with self.assertRaises(ValueError):
            dipole.cut_samples(np.deg2rad(np.array([0.0, 90.001, 180.0, 270.0, 360.0])))


class DipoleAnalysisTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.cfg = dipole.Config()
        silence(self)

    def run_analysis(self, label, use_symmetry, cfg=None, session_class=FakeDipoleSession,
                     **session_kwargs):
        bcs = dict(BASE_BCS)
        if use_symmetry:
            bcs.update({"x min bc": "Symmetric", "y min bc": "Symmetric"})
        session = session_class(bcs, **session_kwargs)
        out_dir = self.tmp / label
        with mock.patch.object(dipole, "load_lumapi", lambda explicit=None: FakeLumapi(session)):
            summary = dipole.analyze(cfg or self.cfg, self.tmp / (label + ".fsp"), "z",
                                     use_symmetry, out_dir)
        self.assertTrue(session.closed)
        return summary, out_dir / "summary.json"

    def valid_pair(self):
        """Paths of a symmetric and a full-domain summary that compare() accepts."""
        _, sym = self.run_analysis("sym", use_symmetry=True)
        _, full = self.run_analysis("full", use_symmetry=False)
        return sym, full

    def altered(self, path, name, change):
        """A copy of the summary at `path` after change(summary) edited it."""
        summary = json.loads(path.read_text(encoding="utf-8"))
        change(summary)
        other = self.tmp / (name + ".json")
        other.write_text(json.dumps(summary), encoding="utf-8")
        return other

    def blockers(self, path_a, path_b):
        a, b = (json.loads(p.read_text(encoding="utf-8")) for p in (path_a, path_b))
        return dipole.comparison_blockers(a, b)

    def test_quantities_are_named_for_what_they_are(self):
        summary, path = self.run_analysis("full", use_symmetry=False)
        self.assertAlmostEqual(summary["peak_directivity"], 1.5, places=3)
        self.assertAlmostEqual(summary["upper_hemisphere_fraction"], 0.5, places=3)
        self.assertLess(summary["cone_fraction_of_radiated"], 0.02)  # a share, not a directivity
        # P_rad = box flux * sourcepower; P_injected = dipolepower; they differ here.
        self.assertAlmostEqual(summary["p_rad_box_w"], 2.0)
        self.assertAlmostEqual(summary["p_injected_w"], 3.0)
        self.assertAlmostEqual(summary["p_homogeneous_w"], 2.0)
        self.assertAlmostEqual(summary["radiative_efficiency"], 2.0 / 3.0)
        self.assertAlmostEqual(summary["emission_enhancement_at_projection"], 1.5)
        self.assertAlmostEqual(summary["extraction_efficiency_cone"],
                               summary["cone_fraction_of_radiated"] * 2.0 / 3.0)
        self.assertEqual(summary["termination"]["status"], 2)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["boundary_conditions"], BASE_BCS)

    def test_boundaries_come_from_the_project_not_the_command_line(self):
        summary, _ = self.run_analysis("sym", use_symmetry=True)
        self.assertTrue(summary["use_symmetry"])
        self.assertEqual(summary["boundary_conditions"]["x min bc"], "Symmetric")
        session = FakeDipoleSession(dict(BASE_BCS))
        with mock.patch.object(dipole, "load_lumapi", lambda explicit=None: FakeLumapi(session)):
            with self.assertRaises(ValueError):
                dipole.analyze(self.cfg, self.tmp / "x.fsp", "z", True, self.tmp / "x")
        self.assertTrue(session.closed)

    def test_compare_validates_a_symmetric_and_full_domain_pair(self):
        _, sym = self.run_analysis("sym", use_symmetry=True)
        _, full = self.run_analysis("full", use_symmetry=False)
        self.assertEqual(dipole.compare(sym, full), 0)
        self.assertEqual(dipole.compare(full, sym), 0)

    def test_compare_rejects_two_runs_with_the_same_symmetry_state(self):
        _, sym = self.run_analysis("sym", use_symmetry=True)
        _, full = self.run_analysis("full", use_symmetry=False)
        self.assertEqual(dipole.compare(sym, sym), 2)
        self.assertEqual(dipole.compare(full, full), 2)

    def test_compare_rejects_models_that_differ_beyond_the_boundaries(self):
        _, sym = self.run_analysis("sym", use_symmetry=True)
        _, full = self.run_analysis("full", use_symmetry=False, disk_radius=2.0e-7)
        self.assertEqual(dipole.compare(sym, full), 2)
        a, b = (json.loads(p.read_text(encoding="utf-8")) for p in (sym, full))
        self.assertTrue(any("disk_tio2.radius" in reason for reason in dipole.comparison_blockers(a, b)))

    def test_compare_requires_completed_runs_and_matching_grids(self):
        _, sym = self.run_analysis("sym", use_symmetry=True)
        _, bad = self.run_analysis("full_bad", use_symmetry=False, status=0.0)
        self.assertEqual(dipole.compare(sym, bad), 2)
        _, full = self.run_analysis("full", use_symmetry=False)
        shifted = json.loads(full.read_text(encoding="utf-8"))
        shifted["frequencies_hz"] = [f * 1.01 for f in shifted["frequencies_hz"]]
        other = self.tmp / "shifted.json"
        other.write_text(json.dumps(shifted), encoding="utf-8")
        self.assertEqual(dipole.compare(sym, other), 2)

    def test_compare_reports_a_metric_mismatch(self):
        _, sym = self.run_analysis("sym", use_symmetry=True)
        _, full = self.run_analysis("full", use_symmetry=False, dipole_power=3.3)
        self.assertEqual(dipole.compare(sym, full), 1)

    def test_compare_reports_a_pattern_mismatch(self):
        _, sym = self.run_analysis("sym", use_symmetry=True)
        _, full = self.run_analysis("full", use_symmetry=False)
        skewed = json.loads(full.read_text(encoding="utf-8"))
        cut = skewed["directivity_cuts"]["phi_90_deg"]
        skewed["directivity_cuts"]["phi_90_deg"] = [value * 0.8 for value in cut]
        other = self.tmp / "skewed.json"
        other.write_text(json.dumps(skewed), encoding="utf-8")
        self.assertEqual(dipole.compare(sym, other), 1)

    def test_summary_without_the_recorded_evidence_is_not_comparable(self):
        bare = {"use_symmetry": True, "boundary_conditions": BASE_BCS, "peak_directivity": 1.5}
        path = self.tmp / "bare.json"
        path.write_text(json.dumps(bare), encoding="utf-8")
        self.assertEqual(dipole.compare(path, path), 2)

    # ---- insufficient evidence is exit 2, never a pass -----------------------
    # Each case below starts from a pair that compare() accepts and removes or
    # falsifies one piece of evidence. The fingerprints still match, so only a
    # check of the summary's own read-backs can catch it.

    def test_missing_directivity_cuts_are_not_a_pass(self):
        sym, full = self.valid_pair()
        without = self.altered(full, "no_cuts", lambda s: s.pop("directivity_cuts"))
        self.assertEqual(dipole.compare(sym, without), 2)
        self.assertEqual(dipole.compare(without, sym), 2)
        self.assertTrue(any("directivity_cuts" in reason for reason in self.blockers(sym, without)))
        one_cut = self.altered(full, "one_cut", lambda s: s["directivity_cuts"].pop("phi_90_deg"))
        self.assertEqual(dipole.compare(sym, one_cut), 2)
        no_theta = self.altered(full, "no_theta", lambda s: s["directivity_cuts"].pop("theta_deg"))
        self.assertEqual(dipole.compare(sym, no_theta), 2)

    def test_a_cut_containing_nan_is_not_a_pass(self):
        sym, full = self.valid_pair()

        def spoil(summary):
            summary["directivity_cuts"]["phi_0_deg"][10] = float("nan")

        spoiled = self.altered(full, "nan_cut", spoil)
        self.assertEqual(dipole.compare(sym, spoiled), 2)
        self.assertEqual(dipole.compare(spoiled, sym), 2)
        self.assertTrue(any("phi_0_deg" in reason for reason in self.blockers(sym, spoiled)))
        # The same NaN in both files must not cancel out.
        spoiled_sym = self.altered(sym, "nan_cut_sym", spoil)
        self.assertEqual(dipole.compare(spoiled_sym, spoiled), 2)

    def test_two_full_domain_runs_with_different_symmetry_flags_are_not_a_pass(self):
        _sym, full = self.valid_pair()
        # Both projects are PML on all four lateral faces; one summary merely
        # claims to be the symmetric run.
        mislabeled = self.altered(full, "mislabeled", lambda s: s.update(use_symmetry=True))
        self.assertEqual(dipole.compare(mislabeled, full), 2)
        self.assertEqual(dipole.compare(full, mislabeled), 2)
        reasons = self.blockers(mislabeled, full)
        self.assertTrue(any("boundary read-back" in reason for reason in reasons), reasons)

    def test_parity_that_does_not_match_the_dipole_is_not_a_pass(self):
        sym, full = self.valid_pair()
        # A z dipole needs Symmetric on both planes. This is the x-dipole parity.
        wrong = self.altered(sym, "wrong_parity", lambda s: s["boundary_conditions"].update(
            dipole.SYMMETRY_BC["x"]))
        self.assertEqual(dipole.compare(wrong, full), 2)
        self.assertEqual(dipole.compare(full, wrong), 2)
        reasons = self.blockers(wrong, full)
        self.assertTrue(any("Anti-Symmetric" in reason for reason in reasons), reasons)
        # Declaring the other orientation in both files does not rescue it: the
        # emitter read-back still says z.
        def relabel(summary):
            summary["orientation"] = "x"
        relabeled_sym = self.altered(wrong, "relabeled_sym", relabel)
        relabeled_full = self.altered(full, "relabeled_full", relabel)
        self.assertEqual(dipole.compare(relabeled_sym, relabeled_full), 2)
        self.assertTrue(any("emitter reads back" in reason
                            for reason in self.blockers(relabeled_sym, relabeled_full)))

    def test_emitter_that_points_another_way_is_not_a_pass(self):
        # The project holds an x dipole (theta 90, phi 0) but was analyzed as z.
        _, sym = self.run_analysis("sym", use_symmetry=True, emitter_theta=90.0)
        _, full = self.run_analysis("full", use_symmetry=False, emitter_theta=90.0)
        self.assertEqual(dipole.compare(sym, full), 2)
        self.assertTrue(any("emitter reads back" in reason for reason in self.blockers(sym, full)))

    def test_missing_essential_read_back_is_not_a_pass(self):
        unreadable = {("disk_tio2", "radius")}
        _, sym = self.run_analysis("sym", use_symmetry=True, unreadable=unreadable)
        _, full = self.run_analysis("full", use_symmetry=False, unreadable=unreadable)
        # Both fingerprints hash the same None, so they agree with each other.
        self.assertEqual(dipole.compare(sym, full), 2)
        self.assertTrue(any("disk_tio2.radius" in reason for reason in self.blockers(sym, full)))
        sym, full = self.valid_pair()
        gutted = self.altered(full, "gutted", lambda s: s["model_state"].pop("emitter"))
        self.assertEqual(dipole.compare(sym, gutted), 2)

    def test_inactive_index_read_back_is_not_treated_as_missing(self):
        sym, full = self.valid_pair()
        summary = json.loads(full.read_text(encoding="utf-8"))
        self.assertIsNone(summary["model_state"]["disk_tio2"]["index"])  # database material
        self.assertEqual(dipole.compare(sym, full), 0)

    def test_non_finite_or_non_positive_metrics_are_not_a_pass(self):
        sym, full = self.valid_pair()
        for key, value in (("peak_directivity", float("nan")), ("p_rad_box_w", 0.0),
                           ("p_injected_w", float("inf")), ("upper_hemisphere_fraction", None),
                           ("emission_enhancement_at_projection", -1.0),
                           ("directivity_at_theta0", "n/a")):
            def spoil(summary, key=key, value=value):
                summary[key] = value
            with self.subTest(key=key):
                # Spoiled identically in both files: the two values agree.
                a = self.altered(sym, "a_" + key, spoil)
                b = self.altered(full, "b_" + key, spoil)
                self.assertEqual(dipole.compare(a, b), 2)

    def test_cuts_on_different_or_partial_grids_are_not_a_pass(self):
        sym, full = self.valid_pair()

        def truncate(summary):
            cuts = summary["directivity_cuts"]
            for key in cuts:
                cuts[key] = cuts[key][:46]              # theta 0..90 only

        self.assertEqual(dipole.compare(self.altered(sym, "half_a", truncate),
                                        self.altered(full, "half_b", truncate)), 2)

        def shorten_one(summary):
            summary["directivity_cuts"]["phi_90_deg"] = summary["directivity_cuts"]["phi_90_deg"][:-1]

        self.assertEqual(dipole.compare(sym, self.altered(full, "short", shorten_one)), 2)

        def coarsen(summary):
            cuts = summary["directivity_cuts"]
            for key in cuts:
                cuts[key] = cuts[key][::2]              # 4 degree grid, still 0..180

        self.assertEqual(dipole.compare(sym, self.altered(full, "coarse", coarsen)), 2)
        self.assertTrue(math.isnan(dipole.pattern_difference(
            json.loads(sym.read_text(encoding="utf-8")),
            json.loads(self.altered(full, "coarse2", coarsen).read_text(encoding="utf-8")))))

    def test_pattern_null_on_axis_is_compared_against_the_peak(self):
        # D(theta = 0) of a z dipole is a null: numerical noise there must not
        # read as a 100 % mismatch, and two exact zeros must not be "no evidence".
        sym, full = self.valid_pair()
        noisy = self.altered(full, "noisy", lambda s: s.update(directivity_at_theta0=3e-9))
        self.assertEqual(dipole.compare(sym, noisy), 0)
        lifted = self.altered(full, "lifted", lambda s: s.update(directivity_at_theta0=0.2))
        self.assertEqual(dipole.compare(sym, lifted), 1)

    # ---- recorded metadata is checked, not trusted -----------------------------

    def test_fingerprint_is_recomputed_from_the_stored_summary(self):
        summary, path = self.run_analysis("full", use_symmetry=False)
        stored = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(stored["model_fingerprint"],
                         dipole.fingerprint(summary["model_state"], self.cfg, "z"))
        # The JSON round trip does not change what the hash is taken over.
        self.assertEqual(dipole.summary_fingerprint(stored), stored["model_fingerprint"])
        self.assertIsNone(dipole.summary_fingerprint({"model_state": {}}))

    def test_edited_model_state_with_the_old_fingerprint_is_not_a_pass(self):
        sym, full = self.valid_pair()

        def resize(summary):
            summary["model_state"]["disk_tio2"]["radius"] = 2.0e-7   # fingerprint left alone

        edited = self.altered(full, "resized", resize)
        fingerprints = [json.loads(p.read_text(encoding="utf-8"))["model_fingerprint"]
                        for p in (sym, full, edited)]
        self.assertEqual(len(set(fingerprints)), 1)    # the stored ones all still agree
        self.assertEqual(dipole.compare(sym, edited), 2)
        self.assertEqual(dipole.compare(edited, sym), 2)
        reasons = self.blockers(sym, edited)
        self.assertTrue(any(reason.startswith("B carries model fingerprint") for reason in reasons),
                        reasons)
        # The same edit in both files: the two recorded models agree with each
        # other and so do the two stored fingerprints, but neither fingerprint
        # is that of the model its file records.
        self.assertEqual(dipole.compare(self.altered(sym, "resized_sym", resize), edited), 2)
        for name, change in (
                ("config", lambda s: s["config"].update(disk_radius_nm=200.0)),
                ("fingerprint", lambda s: s.update(model_fingerprint="0" * 16))):
            with self.subTest(changed=name):
                self.assertEqual(dipole.compare(self.altered(sym, "a_" + name, change),
                                                self.altered(full, "b_" + name, change)), 2)

    def test_termination_status_and_completed_flag_must_agree(self):
        sym, full = self.valid_pair()
        records = (
            ("status_3_completed", {"status": 3, "meaning": "auto shutoff", "completed": True}),
            ("status_0_completed", {"status": 0, "completed": True}),
            ("status_2_not_completed", {"status": 2, "meaning": "auto shutoff", "completed": False}),
            ("status_0_not_completed", {"status": 0, "completed": False}),
            ("no_status", {"completed": True}),
            ("status_as_text", {"status": "2", "completed": True}),
            ("status_as_flag", {"status": True, "completed": True}),
            ("no_flag", {"status": 2}),
            ("flag_as_text", {"status": 2, "completed": "yes"}),
            ("not_a_record", "completed"),
        )
        for name, record in records:
            def replace(summary, record=record):
                summary["termination"] = record
            with self.subTest(record=name):
                self.assertIsNotNone(dipole.termination_defect("A", record))
                # In both files alike, so nothing differs between the two runs.
                self.assertEqual(dipole.compare(self.altered(sym, "a_" + name, replace),
                                                self.altered(full, "b_" + name, replace)), 2)
                self.assertEqual(dipole.compare(sym, self.altered(full, "c_" + name, replace)), 2)
        three = self.altered(full, "three", lambda s: s["termination"].update(status=3))
        reasons = self.blockers(sym, three)
        self.assertTrue(any("status 3" in reason and "contradicts itself" in reason
                            for reason in reasons), reasons)

    def test_both_completed_statuses_are_accepted(self):
        for status in (1, 2):
            self.assertIsNone(dipole.termination_defect("A", {"status": status, "completed": True}))
        _, sym = self.run_analysis("sym", use_symmetry=True, status=1.0)   # full simulation time
        _, full = self.run_analysis("full", use_symmetry=False)             # auto shutoff
        self.assertEqual(json.loads(sym.read_text(encoding="utf-8"))["termination"],
                         {"status": 1, "meaning": dipole.STATUS_MEANING[1], "completed": True})
        self.assertEqual(dipole.compare(sym, full), 0)

    # ---- the cut named 90 degrees is the cut at 90 degrees ----------------------

    def test_cut_named_ninety_degrees_is_read_at_ninety_degrees(self):
        # An x dipole has D = 1.5 (1 - sin^2(theta) cos^2(phi)): 1.5 at every theta
        # on the phi = 90 deg cut, 1.5 cos^2(theta) on the phi = 0 cut. At phi = 80
        # deg, the nearest sample to 90 on a 40 degree grid, D falls to 1.455 in
        # the horizontal plane.
        for step, used in ((40.0, 30.0), (dipole.Config.phi_step_deg, 5.0)):
            with self.subTest(step=step), contextlib.redirect_stdout(io.StringIO()) as printed:
                summary, path = self.run_analysis(
                    "x_%g" % step, use_symmetry=False, cfg=dipole.Config(phi_step_deg=step),
                    session_class=XDipoleSession)
                self.assertEqual(summary["directivity_cut_azimuth_deg"],
                                 {"phi_0_deg": 0.0, "phi_90_deg": 90.0})
                self.assertEqual(summary["phi_step_used_deg"], used)
                self.assertEqual(summary["config"]["phi_step_deg"], step)   # the request
                self.assertEqual("NOTE: the phi grid uses 30 deg steps" in printed.getvalue(),
                                 step != used)
                cuts = summary["directivity_cuts"]
                theta = np.deg2rad(cuts["theta_deg"])
                self.assertTrue(np.allclose(cuts["phi_90_deg"], 1.5, atol=2e-3))
                self.assertTrue(np.allclose(cuts["phi_0_deg"], 1.5 * np.cos(theta) ** 2, atol=2e-3))
                at_80 = 1.5 * (1.0 - math.cos(math.radians(80.0)) ** 2)
                self.assertGreater(abs(at_80 - 1.5), 0.04)      # far outside that tolerance
                # The pattern file holds a row of samples at 90 degrees too.
                with (path.parent / "directivity.csv").open(encoding="utf-8") as handle:
                    azimuths = {round(float(line.split(",")[0]), 6) for line in list(handle)[1:]}
                self.assertIn(90.0, azimuths)
                self.assertEqual(80.0 in azimuths, used == 5.0)

    def test_pair_on_a_reduced_phi_step_validates(self):
        cfg = dipole.Config(phi_step_deg=40.0)
        _, sym = self.run_analysis("sym40", use_symmetry=True, cfg=cfg)
        _, full = self.run_analysis("full40", use_symmetry=False, cfg=cfg)
        self.assertEqual(dipole.compare(sym, full), 0)

    def test_cut_recorded_at_another_azimuth_is_not_a_pass(self):
        sym, full = self.valid_pair()

        def off_axis(summary):
            summary["directivity_cut_azimuth_deg"]["phi_90_deg"] = 80.0

        a, b = self.altered(sym, "a_80", off_axis), self.altered(full, "b_80", off_axis)
        self.assertEqual(dipole.compare(a, b), 2)           # the same wrong azimuth in both
        self.assertTrue(any("phi_90_deg is recorded at phi = 80 deg, not 90 deg" in reason
                            for reason in self.blockers(a, b)))
        unlabelled = self.altered(full, "no_azimuth",
                                  lambda s: s.pop("directivity_cut_azimuth_deg"))
        self.assertEqual(dipole.compare(sym, unlabelled), 2)
        self.assertTrue(any("directivity_cut_azimuth_deg" in reason
                            for reason in self.blockers(sym, unlabelled)))
        for name, change in (
                ("one_azimuth", lambda s: s["directivity_cut_azimuth_deg"].pop("phi_0_deg")),
                ("text", lambda s: s["directivity_cut_azimuth_deg"].update(phi_90_deg="ninety")),
                ("a_list", lambda s: s.update(directivity_cut_azimuth_deg=[0.0, 90.0]))):
            with self.subTest(changed=name):
                self.assertEqual(dipole.compare(sym, self.altered(full, name, change)), 2)

    # ---- powers --------------------------------------------------------------

    def test_powers_that_cannot_normalize_stop_the_analysis(self):
        for label, kwargs in (("zero_injected", {"dipole_power": 0.0}),
                              ("nan_injected", {"dipole_power": float("nan")}),
                              ("zero_source", {"source_power": 0.0}),
                              ("negative_source", {"source_power": -2.0})):
            with self.subTest(label=label), self.assertRaises(ValueError):
                self.run_analysis(label, use_symmetry=False, **kwargs)

    def test_farfield_power_is_compared_with_the_box_flux(self):
        # The fake far field is E = sin(theta) theta_hat at the projection radius,
        # so U = R^2 sin^2(theta) / (2 eta0) and its integral is R^2 (8 pi / 3) / (2 eta0).
        radiated = self.cfg.projection_radius_m ** 2 * (8.0 * math.pi / 3.0) / (2.0 * dipole.ETA0)
        summary, _ = self.run_analysis("closed", use_symmetry=False, source_power=radiated,
                                       dipole_power=1.5 * radiated)
        self.assertAlmostEqual(summary["p_rad_farfield_w"] / radiated, 1.0, delta=1e-3)
        self.assertAlmostEqual(summary["farfield_over_box_power"], 1.0, delta=1e-3)
        # Absorption inside the box leaves that ratio at 1 and shows up here instead.
        self.assertAlmostEqual(summary["radiative_efficiency"], 1.0 / 1.5, places=9)
        # A box flux that does not match the far field is visible in the ratio
        # although the directivity still integrates to 4 pi.
        summary, _ = self.run_analysis("open", use_symmetry=False, source_power=2.0 * radiated,
                                       dipole_power=3.0 * radiated)
        self.assertAlmostEqual(summary["farfield_over_box_power"], 0.5, delta=1e-3)
        self.assertAlmostEqual(summary["peak_directivity"], 1.5, places=3)


class MaterialFallbackTests(unittest.TestCase):
    class Session:
        def __init__(self):
            self.calls = []

        def set(self, prop, value):
            self.calls.append(("set", prop, value))
            if prop == "material" and not str(value).startswith("<"):
                raise RuntimeError("material not found")

        def setnamed(self, name, prop, value):
            self.calls.append(("setnamed", name, prop, value))
            if "material" in prop and not str(value).startswith("<"):
                raise RuntimeError("material not found")

    def setUp(self):
        silence(self)

    def test_missing_material_stops_the_build_by_default(self):
        session = self.Session()
        with self.assertRaises(RuntimeError):
            dipole.set_material(session, "Unobtainium", 2.4)
        self.assertEqual(len(session.calls), 1)  # nothing was substituted
        session = self.Session()
        with self.assertRaises(RuntimeError):
            waveguide.set_material(session, "waveguide_core", "material", "Unobtainium", 3.4)
        self.assertEqual(len(session.calls), 1)

    def test_substitution_is_opt_in(self):
        session = self.Session()
        self.assertEqual(dipole.set_material(session, "Unobtainium", 2.4, allow_fallback=True),
                         "<Object defined dielectric>")
        self.assertIn(("set", "index", 2.4), session.calls)
        session = self.Session()
        waveguide.set_material(session, "waveguide_core", "material", "Unobtainium", 3.4,
                               allow_fallback=True)
        self.assertIn(("setnamed", "waveguide_core", "index", 3.4), session.calls)


# ---------------------------------------------------------------------------
# install discovery shared by the three examples
# ---------------------------------------------------------------------------

class ExampleDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.modules = (grating, dipole, waveguide)

    def test_examples_have_no_hard_coded_drive_lists(self):
        for module in self.modules:
            with self.subTest(module=module.__name__):
                self.assertFalse(hasattr(module, "LUMAPI_GLOBS"))
                source = Path(module.__file__).read_text(encoding="utf-8")
                self.assertNotRegex(source, r"[C-F]:[/\\]+Program Files")

    def test_explicit_path_uses_the_shared_resolver(self):
        root = make_install(self.tmp)
        expected = root / "api" / "python" / "lumapi.py"
        for module in self.modules:
            with self.subTest(module=module.__name__):
                self.assertEqual(module.find_lumapi(str(expected)), expected)
                with self.assertRaises(FileNotFoundError):
                    module.find_lumapi(str(self.tmp / "nope" / "lumapi.py"))

    def test_standalone_fallback_follows_the_same_order(self):
        old = make_install(self.tmp, version="v241")
        new = make_install(self.tmp, version="v261")
        lumapi = Path("api") / "python" / "lumapi.py"
        awp = {"AWP_ROOT241": str(old.parent), "AWP_ROOT261": str(new.parent)}
        for module in self.modules:
            with self.subTest(module=module.__name__):
                with mock.patch.object(module, "_shared_resolver", lambda: None):
                    # explicit beats everything
                    with mock.patch.dict(os.environ, {"LUMERICAL_HOME": str(new), **awp}):
                        self.assertEqual(module.find_lumapi(str(old)), old / lumapi)
                    # LUMERICAL_HOME beats AWP_ROOT
                    with mock.patch.dict(os.environ, {"LUMERICAL_HOME": str(old), **awp}):
                        self.assertEqual(module.find_lumapi(), old / lumapi)
                    # an invalid LUMERICAL_HOME is an error, not a fall-through
                    with mock.patch.dict(os.environ, {"LUMERICAL_HOME": str(self.tmp / "nope"), **awp}):
                        with self.assertRaises(FileNotFoundError):
                            module.find_lumapi()
                    # AWP_ROOT: newest release, compared numerically
                    env = {k: v for k, v in os.environ.items()
                           if k.upper() != "LUMERICAL_HOME" and not k.upper().startswith("AWP_ROOT")}
                    with mock.patch.dict(os.environ, {**env, **awp}, clear=True):
                        self.assertEqual(module.find_lumapi(), new / lumapi)
                self.assertGreater(module._version(r"C:\x\v261\Lumerical"),
                                   module._version(r"E:\x\v241\Lumerical"))


if __name__ == "__main__":
    unittest.main()
