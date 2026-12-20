#!/usr/bin/env python3
"""Periodic unit cell under plane-wave illumination: reflection and transmission.

One square-lattice cell of dielectric pillars in air, periodic in x and y, PML
above and below, illuminated by a plane wave from below. Writes a .fsp and, with
--run, prints R, T and R+T per wavelength so an energy-conservation failure is
visible on the first screen of output instead of three plots later.

    python periodic_grating.py --out grating.fsp
    python periodic_grating.py --out grating.fsp --run
    python periodic_grating.py --out g30.fsp --angle 30 --run           # Bloch
    python periodic_grating.py --out g30.fsp --angle 30 --bfast --run   # fixed angle

Every property name, enum string and default quoted in the comments below was
read back from the application (Lumerical 2026 R1) with getnamed/setnamed, or
taken from references/generated/fdtd-objects.json. Re-check any edit, and any
other release, the same way:

    python scripts/lum_docs.py props addfdtd --grep bfast
    python scripts/lint_lumerical.py examples/periodic_grating.py
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import math
import os
import re
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

UM = 1e-6
NM = 1e-9
FS = 1e-15
C0_M_PER_S = 299_792_458.0

# mesh accuracy is an integer 1-8; these are the cells per wavelength it buys.
MESH_CELLS_PER_WAVELENGTH = {1: 6, 2: 10, 3: 14, 4: 18, 5: 22, 6: 26, 7: 30, 8: 34}

# Safety stop for the fixed-angle cutoff search, in lattice shells. The search
# normally ends after one or two shells, on a bound derived from the
# propagation inequality; this only matters when the incident wave is itself
# evanescent in the output medium and no order may propagate at all.
ORDER_SEARCH_SHELLS = 200
# Orders printed before the list is abbreviated. Listing is not truncated.
ORDERS_PRINTED = 12


@dataclass
class Config:
    """Every physical number in one place. Units are in the field names."""

    # --- lattice ---------------------------------------------------------
    # The solver's x span and y span are set to exactly these. See build().
    pitch_x_nm: float = 700.0
    pitch_y_nm: float = 700.0

    # --- structure -------------------------------------------------------
    # Lossless on purpose: with an absorbing database material R + T < 1
    # legitimately, and the energy check below stops being a test of the setup.
    pillar_x_nm: float = 350.0
    pillar_y_nm: float = 350.0
    pillar_height_nm: float = 300.0
    pillar_material: str = "<Object defined dielectric>"
    pillar_index: float = 3.48
    background_index: float = 1.0

    # --- band ------------------------------------------------------------
    # lambda >= 2 * pitch in air, so at normal incidence every diffraction order
    # except m = 0 is evanescent and R + T is the entire energy budget.
    wavelength_start_nm: float = 1400.0
    wavelength_stop_nm: float = 1700.0
    frequency_points: int = 31

    # --- illumination ----------------------------------------------------
    # angle theta is measured from the injection axis (+z here); angle phi is
    # the azimuth in the xy plane, so phi = 0 puts the in-plane wavevector on x.
    angle_theta_deg: float = 0.0
    angle_phi_deg: float = 0.0
    polarization_angle_deg: float = 0.0
    use_bfast: bool = False
    # Only meaningful once "plane wave type" is "BFAST". Installed defaults.
    bfast_alpha: float = 1.0
    bfast_dt_multiplier: float = 0.5

    # --- vertical layout, z = 0 is the base of the pillar ----------------
    source_z_nm: float = -1200.0
    r_monitor_z_nm: float = -1600.0
    t_monitor_z_nm: float = 1600.0
    z_min_nm: float = -2500.0
    z_max_nm: float = 2500.0

    # --- solver ----------------------------------------------------------
    # Installed defaults, read back from a fresh addfdtd: mesh accuracy 2,
    # simulation time 1e-12 s, auto shutoff min 1e-5, use early shutoff 1,
    # pml profile 1 (8 layers, kappa 2, sigma 1, alpha 0).
    mesh_accuracy: int = 3
    simulation_time_fs: float = 2000.0
    auto_shutoff_min: float = 1e-5
    # "pml profile" is NUMERIC, not a string: setnamed("FDTD", "pml profile",
    # "steep angle") raises 'the value supplied is the wrong type for the
    # property ... Expected type is: Matrix'. The mapping, found on 2026 R1 by
    # setting the profile and reading pml layers/kappa/sigma/alpha back:
    #   1 standard     8 layers, kappa 2, sigma 1.0, alpha 0.0   (default)
    #   2 stabilized  42 layers, kappa 5, sigma 1.0, alpha 0.9
    #   3 steep angle 12 layers, kappa 3, sigma 1.5, alpha 0.0
    #   4 custom      (leaves the individual knobs editable)
    # Out-of-range values clamp silently: 0 becomes 1, 5 becomes 4. A grating
    # wants 3 as soon as a diffraction order runs near grazing, because a
    # grazing order is exactly what the standard profile absorbs worst.
    pml_profile: int = 3

    # --- --run reporting --------------------------------------------------
    energy_tolerance: float = 0.02
    # Keep every plane this far from the PML. Half the longest wavelength is the
    # working rule; closer than that, the PML eats evanescent field the monitor
    # still needs to integrate.
    pml_clearance_factor: float = 0.5

    # ---- derived, all in meters -----------------------------------------

    @property
    def pitch_x_m(self) -> float:
        return self.pitch_x_nm * NM

    @property
    def pitch_y_m(self) -> float:
        return self.pitch_y_nm * NM

    @property
    def lambda_max_m(self) -> float:
        return max(self.wavelength_start_nm, self.wavelength_stop_nm) * NM

    @property
    def center_wavelength_m(self) -> float:
        """Wavelength of the source CENTER FREQUENCY - a harmonic mean, not a mean.

        Lumerical centers the pulse on (f_start + f_stop)/2, so the wavelength
        that matters is 2*l1*l2/(l1+l2), not (l1+l2)/2. This is the wavelength at
        which the Bloch wavevector is computed, and the two differ by 16 nm on a
        1400-1700 nm band - enough to move a narrow resonance off the grid.

        Verified: pitch 400 nm, band 500-700 nm, source angle theta 30 deg,
        x min bc = "Bloch" gives getnamed("FDTD", "kx") == 0.3428571428571428 in
        "bandstructure" units, which is pitch*sin(30 deg)/583.33 nm to every
        printed digit. The arithmetic mean, 600 nm, would give 0.3333. Note that
        getnamed("FDTD", "global source center wavelength") reports 600 nm - the
        arithmetic one - so that property is not the one to use here.
        """
        l1 = self.wavelength_start_nm * NM
        l2 = self.wavelength_stop_nm * NM
        return 2.0 * l1 * l2 / (l1 + l2)

    @property
    def angled(self) -> bool:
        return abs(self.angle_theta_deg) > 0.0

    @property
    def needs_bloch(self) -> bool:
        """Bloch is required for off-normal incidence and used for BFAST."""
        return self.angled or self.use_bfast

    @property
    def fixed_angle(self) -> bool:
        """True when the ANGLE is held across the band (BFAST, or normal
        incidence); False when Bloch boundaries hold the in-plane wavevector."""
        return self.use_bfast or not self.angled

    def bloch_k_bandstructure(self) -> tuple[float, float]:
        """(kx, ky) in "bandstructure" units, k_i * pitch_i / 2pi, at the center frequency.

        The in-plane wavevector of a plane wave at polar angle theta and azimuth
        phi in a medium of index n is n*k0*sin(theta)*(cos phi, sin phi), so

            kx = pitch_x * n * sin(theta) * cos(phi) / lambda_c
            ky = pitch_y * n * sin(theta) * sin(phi) / lambda_c

        Each component is scaled by ITS OWN pitch. The n = 1 form was checked
        against getnamed("FDTD", "kx") (see center_wavelength_m); the factor n is
        the physics of the incident medium and was not read back here, so
        build() returns the solver's own kx, ky and main() compares the two.
        """
        s = self.background_index * math.sin(math.radians(self.angle_theta_deg))
        phi = math.radians(self.angle_phi_deg)
        lam_c = self.center_wavelength_m
        return (self.pitch_x_m * s * math.cos(phi) / lam_c,
                self.pitch_y_m * s * math.sin(phi) / lam_c)

    def first_order_cutoff_nm(self, index: float | None = None,
                              k_bandstructure: tuple[float, float] | None = None) -> float:
        """Longest wavelength at which some order (m, p) != (0, 0) still propagates
        in a medium of refractive index `index` (default: the background).

        Taken over the full two-dimensional reciprocal lattice - see
        order_cutoff_nm() - with no cap on the order index: a cell many
        wavelengths wide has its longest cutoff at a high order. Above this
        wavelength the cell is zeroth-order only in that medium and R or T
        there is pure specular reflectance or transmittance rather than a sum
        over orders. With a substrate or superstrate, call it once per output
        medium: orders open first in the higher-index one.

        It is an upper limit only. In the incident medium some order propagates
        at every wavelength below it. In an output medium of lower index, at a
        fixed angle, an order can propagate on an interval that starts above 0
        (order_interval_nm()), so use diffraction_report(cfg, index) to ask
        whether a band is specular there, not a comparison with this number.
        """
        return longest_order_cutoff_nm(self, index, k_bandstructure)

    def validate(self) -> None:
        if self.pillar_x_nm > self.pitch_x_nm or self.pillar_y_nm > self.pitch_y_nm:
            raise ValueError(
                f"pillar footprint {self.pillar_x_nm:g} x {self.pillar_y_nm:g} nm exceeds the "
                f"cell {self.pitch_x_nm:g} x {self.pitch_y_nm:g} nm; it would wrap through the "
                "periodic boundary and merge with its own image"
            )
        if not self.z_min_nm < self.r_monitor_z_nm < self.source_z_nm:
            raise ValueError(
                f"the reflection monitor must sit BEHIND the source: need z_min "
                f"({self.z_min_nm:g}) < r_monitor_z ({self.r_monitor_z_nm:g}) < source_z "
                f"({self.source_z_nm:g}) nm"
            )
        if self.source_z_nm >= 0.0:
            raise ValueError(
                f"source_z_nm = {self.source_z_nm:g} is inside or above the pillar (base at "
                "z = 0). A plane wave must be injected into uniform background; a source "
                "plane cutting a structure injects a field that is not the plane wave the "
                "normalization assumes."
            )
        if self.t_monitor_z_nm <= self.pillar_height_nm:
            raise ValueError(
                f"the transmission monitor at {self.t_monitor_z_nm:g} nm is not above the "
                f"pillar top at {self.pillar_height_nm:g} nm"
            )
        clearance_nm = self.pml_clearance_factor * self.lambda_max_m / NM
        for label, z_nm in (
            ("reflection monitor", self.r_monitor_z_nm),
            ("source", self.source_z_nm),
            ("transmission monitor", self.t_monitor_z_nm),
        ):
            for edge, edge_nm in (("z min", self.z_min_nm), ("z max", self.z_max_nm)):
                if abs(z_nm - edge_nm) < clearance_nm:
                    raise ValueError(
                        f"{label} at z = {z_nm:g} nm is only {abs(z_nm - edge_nm):g} nm from "
                        f"{edge} = {edge_nm:g} nm; keep at least {clearance_nm:g} nm "
                        f"({self.pml_clearance_factor:g} * lambda_max)"
                    )
        if self.mesh_accuracy not in MESH_CELLS_PER_WAVELENGTH:
            raise ValueError("mesh accuracy must be an integer 1-8")


# --------------------------------------------------------------------------
# lumapi loading
# --------------------------------------------------------------------------
# Inside the skill, installation discovery is scripts/_lumerical_install.py - one
# resolver shared with every helper. The fallback below exists so this file
# still runs when copied out on its own, and follows the same order: --lumapi,
# LUMERICAL_HOME, AWP_ROOT<ver> (set by the Ansys installer), then a search of
# every fixed drive with versions compared numerically. A --lumapi or
# LUMERICAL_HOME that does not point at an installation is an error; it never
# falls through to a different install.

_LUMAPI = Path("api") / "python" / "lumapi.py"
_INSTALL_SHAPES = ("Program Files/ANSYS Inc/v*/Lumerical", "Program Files/Lumerical/v*",
                   "ANSYS Inc/v*/Lumerical", "Lumerical/v*")
_POSIX_SHAPES = ("/opt/lumerical/v*", "/opt/ansys_inc/v*/Lumerical",
                 "/Applications/Lumerical/v*")


def _shared_resolver():
    """scripts/_lumerical_install.py, when this file still sits inside the skill."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "_lumerical_install.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_lumerical_install", str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up while it loads
    spec.loader.exec_module(module)
    return module


def _version(path) -> int:
    """The newer release outranks the older on any drive; sorting whole paths
    would rank the drive letter instead."""
    found = re.findall(r"[/\\]v(\d+)", str(path))
    return max(map(int, found)) if found else 0


def _standalone_find_lumapi(explicit: str | None) -> Path:
    for label, value in (("--lumapi", explicit),
                         ("LUMERICAL_HOME", os.environ.get("LUMERICAL_HOME"))):
        if not value:
            continue
        start = Path(value)
        for root in (start, *start.parents):
            if (root / _LUMAPI).is_file():
                return root / _LUMAPI
        raise FileNotFoundError(f"{label}={value} is not a Lumerical installation "
                                f"(no {_LUMAPI.as_posix()} at or above it)")
    releases = sorted(((int(name[8:]), value) for name, value in os.environ.items()
                       if name.upper().startswith("AWP_ROOT") and name[8:].isdigit() and value),
                      reverse=True)
    for _release, value in releases:
        for root in (Path(value) / "Lumerical", Path(value)):
            if (root / _LUMAPI).is_file():
                return root / _LUMAPI
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        mask = kernel32.GetLogicalDrives()
        # Fixed (3) and removable (2) volumes only: a dead network mapping blocks a glob.
        drives = [f"{chr(65 + i)}:/" for i in range(26)
                  if mask >> i & 1 and kernel32.GetDriveTypeW(f"{chr(65 + i)}:\\") in (2, 3)]
        patterns = [drive + shape for drive in drives for shape in _INSTALL_SHAPES]
    else:
        patterns = list(_POSIX_SHAPES)
    roots = [Path(hit) for pattern in patterns for hit in glob.glob(pattern)
             if (Path(hit) / _LUMAPI).is_file()]
    if not roots:
        raise FileNotFoundError(
            "cannot find lumapi.py; pass --lumapi or set LUMERICAL_HOME to the install "
            "root (the directory containing api/python)")
    return max(roots, key=_version) / _LUMAPI


def find_lumapi(explicit: str | None = None) -> Path:
    """lumapi.py of ONE installation: explicit, LUMERICAL_HOME, AWP_ROOT<ver>, search."""
    shared = _shared_resolver()
    if shared is not None:
        return shared.resolve_install(lumapi=explicit).lumapi
    return _standalone_find_lumapi(explicit)


def load_lumapi(explicit: str | None = None):
    """lumapi.py is not on sys.path and is not a package; load it by exact path."""
    path = find_lumapi(explicit)
    spec = importlib.util.spec_from_file_location("lumapi", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot build an import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    print(f"lumapi          {path}")
    return module


def require_result(session, obj: str, key: str):
    """getresult that says what the object actually has when the key is wrong."""
    try:
        return session.getresult(obj, key)
    except Exception as exc:
        listing = ""
        try:
            listing = str(session.getresult(obj)).replace("\n", ", ").strip(", ")
        except Exception:
            pass
        raise KeyError(
            f"{obj!r} has no result {key!r}. getresult({obj!r}) reports: "
            + (listing or "<nothing; a monitor has no results until the solver has run>")
        ) from exc


# --------------------------------------------------------------------------
# Bloch angle bookkeeping
# --------------------------------------------------------------------------

def in_plane_q(cfg: Config, wavelength_nm: float,
               k_bandstructure: tuple[float, float] | None = None) -> tuple[float, float]:
    """In-plane spatial frequency of the incident wave, k_parallel / 2pi, in 1/m.

    Fixed-angle runs (BFAST, normal incidence) carry n*sin(theta)/lambda along
    the azimuth at every wavelength. Bloch runs carry the wavevector the solver
    fixed at the center frequency: (kx / pitch_x, ky / pitch_y) in
    "bandstructure" units, the same at every wavelength.
    """
    if cfg.fixed_angle:
        s = cfg.background_index * math.sin(math.radians(cfg.angle_theta_deg))
        phi = math.radians(cfg.angle_phi_deg)
        lam = wavelength_nm * NM
        return (s * math.cos(phi) / lam, s * math.sin(phi) / lam)
    kx, ky = cfg.bloch_k_bandstructure() if k_bandstructure is None else k_bandstructure
    return (kx / cfg.pitch_x_m, ky / cfg.pitch_y_m)


def bloch_angle_at(cfg: Config, wavelength_nm: float,
                   k_bandstructure: tuple[float, float] | None = None) -> float:
    """Physical polar incidence angle at one wavelength under Bloch boundaries.

    Bloch boundaries pin the IN-PLANE WAVEVECTOR, not the angle. With
    "bloch units" = "bandstructure" (the installed default) the solver stores
    kx = k_x * pitch_x / 2pi and ky = k_y * pitch_y / 2pi, computed once at the
    center frequency. The polar angle follows from the MAGNITUDE of the
    transverse wavevector, each component converted with its own pitch:

        sin(theta(lambda)) = lambda * hypot(kx / pitch_x, ky / pitch_y) / n_incident

    Using kx alone is right only at azimuth 0: at phi = 45 deg it reports
    20.7 deg for a 30 deg beam, and at phi = 90 deg it reports 0. For any phi
    this reduces to sin(theta(lambda)) = (lambda / lambda_c) * sin(theta).
    Returns NaN at a wavelength where that in-plane wavevector is evanescent.

    `k_bandstructure` is the (kx, ky) read back from the solver; None uses
    Config.bloch_k_bandstructure().
    """
    kx, ky = cfg.bloch_k_bandstructure() if k_bandstructure is None else k_bandstructure
    q = math.hypot(kx / cfg.pitch_x_m, ky / cfg.pitch_y_m)
    s = q * (wavelength_nm * NM) / cfg.background_index
    if s > 1.0 + 1e-12:
        return float("nan")
    return math.degrees(math.asin(min(s, 1.0)))


def order_interval_nm(cfg: Config, m: int, p: int, index: float | None = None,
                      k_bandstructure: tuple[float, float] | None = None
                      ) -> tuple[float, float] | None:
    """Wavelength interval (from_nm, to_nm) on which diffraction order (m, p)
    propagates in a medium of refractive index `index` (default: the
    background), or None if it propagates at no wavelength.

    Order (m, p) of a rectangular lattice has in-plane spatial frequency

        q_mp = q_incident + (m / pitch_x, p / pitch_y)

    and propagates while |q_mp| <= index / lambda. Both lattice directions enter
    together: treating x and y as two independent 1-D gratings is wrong as soon
    as the azimuth is off-axis or the cell is not square.

      Bloch run     q_incident is fixed, so the order propagates from 0 up to
                    the single cutoff index / |q_mp|.
      fixed angle   q_incident = s / lambda with s = n_inc*sin(theta)*(cos phi,
                    sin phi), so |s + lambda*g| <= index is a quadratic in
                    lambda with TWO roots and the order propagates between them.
                    In the incident medium, and in any medium with
                    index >= n_inc*sin(theta), the lower root is not positive
                    and the interval starts at 0; for phi = 0 and m = -1 its
                    upper end is the textbook pitch * (index + n_inc*sin(theta)).
                    In a medium with index < n_inc*sin(theta) both roots can be
                    positive: the order then propagates only between them, and
                    that interval can lie strictly inside a source band.

    The upper end is inf for an order that propagates at every wavelength: the
    zeroth order at a fixed angle, or under Bloch boundaries an order whose
    in-plane wavevector is exactly zero.
    """
    n_out = cfg.background_index if index is None else index
    gx, gy = m / cfg.pitch_x_m, p / cfg.pitch_y_m
    if cfg.fixed_angle:
        s = cfg.background_index * math.sin(math.radians(cfg.angle_theta_deg))
        phi = math.radians(cfg.angle_phi_deg)
        sx, sy = s * math.cos(phi), s * math.sin(phi)
        # |s + lambda*g|^2 <= n_out^2  <=>  a*lambda^2 + 2*b*lambda + c <= 0
        a = gx * gx + gy * gy
        c = sx * sx + sy * sy - n_out * n_out
        if a == 0.0:
            return (0.0, float("inf")) if c <= 0.0 else None
        b = sx * gx + sy * gy
        disc = b * b - a * c
        if disc < 0.0:
            return None
        reach = -b + math.sqrt(disc)
        if reach <= 0.0:
            return None
        # The roots multiply to c / a, so the lower one is c / reach; it is
        # positive only when c > 0. Written this way it does not cancel.
        low = c / reach if c > 0.0 else 0.0
        return (low / NM, reach / a / NM)
    qx, qy = in_plane_q(cfg, cfg.center_wavelength_m / NM, k_bandstructure)
    q = math.hypot(qx + gx, qy + gy)
    return (0.0, float("inf") if q == 0.0 else n_out / q / NM)


def order_cutoff_nm(cfg: Config, m: int, p: int, index: float | None = None,
                    k_bandstructure: tuple[float, float] | None = None) -> float:
    """Longest wavelength at which diffraction order (m, p) propagates in a
    medium of refractive index `index` (default: the background): the upper end
    of order_interval_nm().

    Above it the order is evanescent. Below it the order propagates at every
    shorter wavelength only when its interval starts at 0, which holds in the
    incident medium and in any medium with index >= n_inc*sin(theta); for a
    lower-index output medium at a fixed angle, read the interval itself.

    Returns 0.0 for an order that never propagates and inf for one that always
    does.
    """
    interval = order_interval_nm(cfg, m, p, index, k_bandstructure)
    return 0.0 if interval is None else interval[1]


def longest_order_cutoff_nm(cfg: Config, index: float | None = None,
                            k_bandstructure: tuple[float, float] | None = None) -> float:
    """Largest order_cutoff_nm() over every order (m, p) != (0, 0).

    No such order propagates above this wavelength. It does not say that one
    propagates at every wavelength below it: in an output medium with
    index < n_inc*sin(theta) at a fixed angle each order has a lower limit too.
    diffraction_report() answers that question for a band.

    The order index is not capped at a fixed number. Which order has the longest
    cutoff depends on the cell size in wavelengths:

      Bloch run     cutoff = index / |q_incident + g|, so the longest cutoff
                    belongs to the reciprocal-lattice vector g != 0 that lands
                    nearest to -q_incident. On a rectangular lattice that is the
                    per-axis rounding of -q * pitch, or one of its eight
                    neighbors when the rounding gives (0, 0). For a 12 um pitch
                    at 30 deg and 1.55 um that is order (-4, 0), not (-1, 0).
      fixed angle   |s + lambda*g| <= index with |s| = n_inc*sin(theta) bounds
                    every cutoff by (|s| + index) / |g|. Shells of orders are
                    scanned outward until that bound for everything beyond the
                    current shell falls below the best cutoff already found.
    """
    n_out = cfg.background_index if index is None else index
    if not cfg.fixed_angle:
        qx, qy = in_plane_q(cfg, cfg.center_wavelength_m / NM, k_bandstructure)
        m0 = round(-qx * cfg.pitch_x_m)
        p0 = round(-qy * cfg.pitch_y_m)
        return max(
            order_cutoff_nm(cfg, m, p, index, k_bandstructure)
            for m in (m0 - 1, m0, m0 + 1)
            for p in (p0 - 1, p0, p0 + 1)
            if (m, p) != (0, 0)
        )

    s = cfg.background_index * abs(math.sin(math.radians(cfg.angle_theta_deg)))
    longest_pitch_nm = max(cfg.pitch_x_nm, cfg.pitch_y_nm)
    best = 0.0
    shell = 0
    # An order outside the square |m|, |p| <= shell has |g| >= (shell + 1) / longest
    # pitch, so its cutoff is at most (s + n_out) * longest_pitch / (shell + 1).
    while shell < ORDER_SEARCH_SHELLS and (s + n_out) * longest_pitch_nm / (shell + 1) > best:
        shell += 1
        ring = [(m, p) for m in range(-shell, shell + 1) for p in (-shell, shell)]
        ring += [(m, p) for p in range(-shell + 1, shell) for m in (-shell, shell)]
        best = max(best, max(order_cutoff_nm(cfg, m, p, index, k_bandstructure) for m, p in ring))
    return best


def order_bounds(q: float, pitch_m: float, limit: float) -> range:
    """Order indices m on one lattice axis that can satisfy |q + m/pitch| <= limit.

    This is the propagation inequality projected on one axis: a necessary
    condition for |q_incident + g| <= index / lambda, so no propagating order
    lies outside it however large the cell is.
    """
    slack = 1e-9
    low = math.ceil((-limit - q) * pitch_m - slack)
    high = math.floor((limit - q) * pitch_m + slack)
    return range(low, high + 1)


def propagating_orders(cfg: Config, wavelength_nm: float, index: float | None = None,
                       k_bandstructure: tuple[float, float] | None = None) -> list[tuple[int, int]]:
    """Orders (m, p) that carry power away at this wavelength in a medium of
    index `index`. A power monitor's T sums all of them; only (0, 0) is specular.

    Every order is listed: the search range on each axis comes from the
    propagation inequality (order_bounds), not from a fixed maximum order.
    """
    n_out = cfg.background_index if index is None else index
    qx, qy = in_plane_q(cfg, wavelength_nm, k_bandstructure)
    limit = n_out / (wavelength_nm * NM)
    return [
        (m, p)
        for m in order_bounds(qx, cfg.pitch_x_m, limit)
        for p in order_bounds(qy, cfg.pitch_y_m, limit)
        if math.hypot(qx + m / cfg.pitch_x_m, qy + p / cfg.pitch_y_m) <= limit * (1.0 + 1e-12)
    ]


def orders_in_band(cfg: Config, index: float | None = None,
                   k_bandstructure: tuple[float, float] | None = None
                   ) -> dict[tuple[int, int], tuple[float, float]]:
    """Orders other than (0, 0) that propagate SOMEWHERE in the source band, in a
    medium of index `index`, each with the part of the band it covers:
    {(m, p): (from_nm, to_nm)}.

    Each order's propagation interval (order_interval_nm) is intersected with
    the band, so an order that propagates only in the middle of the band is
    found although it is absent at both band ends. The candidates are every
    order inside the per-axis bounds (order_bounds) taken at the two band ends:
    those bounds vary linearly with 1 / lambda, so their hull over the two ends
    contains every order that can propagate at any wavelength in between.
    """
    n_out = cfg.background_index if index is None else index
    short_nm = min(cfg.wavelength_start_nm, cfg.wavelength_stop_nm)
    long_nm = max(cfg.wavelength_start_nm, cfg.wavelength_stop_nm)
    bounds = []
    for wavelength_nm in (short_nm, long_nm):
        qx, qy = in_plane_q(cfg, wavelength_nm, k_bandstructure)
        limit = n_out / (wavelength_nm * NM)
        bounds.append((order_bounds(qx, cfg.pitch_x_m, limit),
                       order_bounds(qy, cfg.pitch_y_m, limit)))
    m_candidates = range(min(b[0].start for b in bounds), max(b[0].stop for b in bounds))
    p_candidates = range(min(b[1].start for b in bounds), max(b[1].stop for b in bounds))
    found = {}
    for m in m_candidates:
        for p in p_candidates:
            if (m, p) == (0, 0):
                continue
            interval = order_interval_nm(cfg, m, p, index, k_bandstructure)
            if interval is None:
                continue
            low, high = max(interval[0], short_nm), min(interval[1], long_nm)
            if low <= high * (1.0 + 1e-12):
                found[(m, p)] = (min(low, high), high)
    return found


def diffraction_report(cfg: Config, index: float | None = None,
                       k_bandstructure: tuple[float, float] | None = None) -> dict:
    """Where in the source band orders other than (0, 0) propagate, in a medium
    of refractive index `index` (default: the background).

    `status` is
      "specular"    no such order propagates at any wavelength of the band
      "whole band"  at every wavelength of the band at least one does
      "inside"      they propagate over part of the band only

    The verdict comes from the propagation interval of every candidate order
    intersected with the band (orders_in_band), not from the two band ends. The
    ends are not enough: at a fixed angle, in an output medium with
    index < n_inc*sin(theta), an order can propagate only between two
    wavelengths that both lie inside the band.

    Keys: `orders_in_band` (every such order), `order_ranges_nm` (the part of
    the band each one covers), `diffracting_nm` (those parts merged into
    disjoint ranges), `orders_at_short` / `orders_at_long` (the orders at the
    two band ends), and `cutoff_nm`, the longest wavelength at which any order
    other than (0, 0) propagates in that medium, inside the band or not. An
    order listed at a band end is always in `orders_in_band`, so the verdict
    cannot disagree with the lists.
    """
    short_nm = min(cfg.wavelength_start_nm, cfg.wavelength_stop_nm)
    long_nm = max(cfg.wavelength_start_nm, cfg.wavelength_stop_nm)
    at_short = [o for o in propagating_orders(cfg, short_nm, index, k_bandstructure) if o != (0, 0)]
    at_long = [o for o in propagating_orders(cfg, long_nm, index, k_bandstructure) if o != (0, 0)]
    ranges = orders_in_band(cfg, index, k_bandstructure)
    for wavelength_nm, listed in ((short_nm, at_short), (long_nm, at_long)):
        for order in listed:
            low, high = ranges.get(order, (wavelength_nm, wavelength_nm))
            ranges[order] = (min(low, wavelength_nm), max(high, wavelength_nm))
    covered: list[tuple[float, float]] = []
    for low, high in sorted(ranges.values()):
        if covered and low <= covered[-1][1] * (1.0 + 1e-12):
            covered[-1] = (covered[-1][0], max(covered[-1][1], high))
        else:
            covered.append((low, high))
    if not ranges:
        status = "specular"
    elif (len(covered) == 1 and covered[0][0] <= short_nm * (1.0 + 1e-12)
          and covered[0][1] >= long_nm * (1.0 - 1e-12)):
        status = "whole band"
    else:
        status = "inside"
    return {
        "status": status,
        "cutoff_nm": longest_order_cutoff_nm(cfg, index, k_bandstructure),
        "short_nm": short_nm,
        "long_nm": long_nm,
        "orders_at_short": at_short,
        "orders_at_long": at_long,
        "orders_in_band": sorted(ranges),
        "order_ranges_nm": {order: ranges[order] for order in sorted(ranges)},
        "diffracting_nm": covered,
    }


def format_orders(orders: list[tuple[int, int]]) -> str:
    """The first ORDERS_PRINTED orders, nearest the specular one first, and a count."""
    if not orders:
        return "none"
    nearest = sorted(orders, key=lambda o: (o[0] * o[0] + o[1] * o[1], o))
    shown = ", ".join(str(o) for o in nearest[:ORDERS_PRINTED])
    extra = len(orders) - ORDERS_PRINTED
    return shown + (f", ... {extra} more ({len(orders)} in total)" if extra > 0 else "")


def format_order_ranges(ranges: dict[tuple[int, int], tuple[float, float]]) -> str:
    """Like format_orders(), with the part of the band each order covers."""
    if not ranges:
        return "none"
    nearest = sorted(ranges, key=lambda o: (o[0] * o[0] + o[1] * o[1], o))
    shown = ", ".join(f"{o} over {ranges[o][0]:.0f}-{ranges[o][1]:.0f} nm"
                      for o in nearest[:ORDERS_PRINTED])
    extra = len(ranges) - ORDERS_PRINTED
    return shown + (f", ... {extra} more ({len(ranges)} in total)" if extra > 0 else "")


def diffraction_lines(report: dict) -> list[str]:
    """The lines main() prints for one diffraction_report()."""
    band = f"{report['short_nm']:g}-{report['long_nm']:g} nm"
    if report["status"] == "specular":
        # The cutoff is quoted for what it is: an upper limit. It need not lie
        # below the band, so the verdict is not derived from it.
        limit = (f"the longest wavelength at which another order propagates is "
                 f"{report['cutoff_nm']:.0f} nm" if report["cutoff_nm"] > 0.0
                 else "no other order propagates at any wavelength")
        return [f"diffraction     no order other than (0, 0) propagates anywhere in the {band} "
                f"band, so R and T are specular there ({limit})"]
    if report["status"] == "whole band":
        where = f"across the WHOLE {band} band"
    else:
        parts = ", ".join(f"{low:.0f}-{high:.0f} nm" for low, high in report["diffracting_nm"])
        where = f"INSIDE the {band} band, over {parts}"
    lines = [f"diffraction     orders other than (0, 0) propagate {where}; R and T are sums "
             "over orders there, not specular"]
    for wavelength_nm, listed in ((report["short_nm"], report["orders_at_short"]),
                                  (report["long_nm"], report["orders_at_long"])):
        lines.append(f"                at {wavelength_nm:g} nm: (m, p) = {format_orders(listed)}")
    at_an_end = set(report["orders_at_short"]) | set(report["orders_at_long"])
    interior = {order: span for order, span in report["order_ranges_nm"].items()
                if order not in at_an_end}
    if interior:
        lines.append("                at neither end, only in between: (m, p) = "
                     + format_order_ranges(interior))
    return lines


def warn_about_angle(cfg: Config, k_bandstructure: tuple[float, float] | None) -> None:
    """Print the Bloch / BFAST warning. There is nothing to say at normal incidence."""
    if not cfg.needs_bloch:
        return

    if cfg.use_bfast:
        print(
            f"\nBFAST is ON: the incidence angle is held at {cfg.angle_theta_deg:g} deg across\n"
            f"the whole {cfg.wavelength_start_nm:g}-{cfg.wavelength_stop_nm:g} nm band in one run.\n"
            "  What it costs, and what it forbids:\n"
            f"   - 'bfast dt multiplier' ({cfg.bfast_dt_multiplier:g}, default 0.5) scales the\n"
            "     time step down, so the run takes at least 1/multiplier times as long as the\n"
            "     same cell without BFAST. Lower it further if the run diverges.\n"
            "   - every source in the file must share the injection axis and angle; BFAST and\n"
            "     non-BFAST sources cannot be mixed in one project.\n"
            "   - unverified here - confirm with a short run before committing to it - BFAST\n"
            "     is reported not to work with the GPU solver."
        )
        return

    lam_c_nm = cfg.center_wavelength_m / NM
    lo = bloch_angle_at(cfg, cfg.wavelength_start_nm, k_bandstructure)
    hi = bloch_angle_at(cfg, cfg.wavelength_stop_nm, k_bandstructure)
    print(
        "\nWARNING: Bloch boundaries + a broadband source = a frequency-dependent angle.\n"
        "  Bloch fixes the in-plane wavevector for the whole run. The solver computes it\n"
        f"  once, at the source center frequency (lambda_c = {lam_c_nm:.1f} nm), so the\n"
        "  physical incidence angle sweeps across the band:\n"
        f"    {cfg.wavelength_start_nm:8.1f} nm  ->  {lo:6.2f} deg\n"
        f"    {lam_c_nm:8.1f} nm  ->  {cfg.angle_theta_deg:6.2f} deg   (nominal; exact only here)\n"
        f"    {cfg.wavelength_stop_nm:8.1f} nm  ->  {hi:6.2f} deg\n"
        "  The R(lambda) and T(lambda) from this run are therefore NOT a fixed-angle\n"
        "  spectrum, and nothing in the application will say so. Two ways out:\n"
        "   (a) one run per wavelength point, each with a narrow band centered on that\n"
        "       point, keeping only the center-frequency value from each; or\n"
        "   (b) --bfast, which holds the angle fixed over the whole band in a single run."
    )


# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------

def build(fdtd, cfg: Config) -> tuple[float, float] | None:
    """Build the unit cell. Returns the solver's (kx, ky) in bandstructure units, or None."""
    cfg.validate()
    fdtd.switchtolayout()
    fdtd.deleteall()

    in_plane_bc = "Bloch" if cfg.needs_bloch else "Periodic"

    # ---- global spectrum -------------------------------------------------
    # Set before the source and the monitors exist, so both inherit it and
    # "override global source settings" / "override global monitor settings" can
    # stay 0 below. A fresh plane source has "override global source settings"
    # = 1 (verified default), so a source added without clearing it keeps its own
    # factory band and silently ignores setglobalsource.
    fdtd.setglobalsource("set wavelength", 1)
    fdtd.setglobalsource("wavelength start", cfg.wavelength_start_nm * NM)
    fdtd.setglobalsource("wavelength stop", cfg.wavelength_stop_nm * NM)
    fdtd.setglobalmonitor("use source limits", 1)
    fdtd.setglobalmonitor("use wavelength spacing", 1)
    fdtd.setglobalmonitor("frequency points", cfg.frequency_points)

    # ---- solver region ---------------------------------------------------
    # THE IN-PLANE SPANS ARE THE PITCH, EXACTLY. Do not pad a periodic cell.
    # A Periodic or Bloch boundary wraps the field at the solver wall, so the
    # span IS the lattice constant the simulation sees. Pad it by one mesh cell
    # and you have simulated a different lattice: the diffraction-order cutoffs
    # move, the fill factor drops, resonances shift, and every number the run
    # produces is self-consistent and wrong. Nothing warns you, because a padded
    # cell is a perfectly valid simulation of a structure you did not want.
    # Padding is correct only on an axis terminated by PML - here, z, where the
    # extra space is what keeps evanescent field off the absorber.
    #
    # "index" is the background refractive index and is active only while
    # "background material" is "<Object defined dielectric>", so it follows that
    # property in iteration order. It reads back as a string ('1'), which is why
    # nothing here compares it as a number.
    #
    # "same settings on all boundaries" defaults to 1, so setting "x min bc"
    # also sets "x max bc" (verified). Both are written anyway: the pair is what
    # a reader checks, and the shortcut stops being true the moment somebody
    # turns that property off to add a symmetry plane.
    fdtd.addfdtd(properties=OrderedDict([
        ("dimension", "3D"),
        ("x", 0.0),
        ("x span", cfg.pitch_x_m),
        ("y", 0.0),
        ("y span", cfg.pitch_y_m),
        ("z min", cfg.z_min_nm * NM),
        ("z max", cfg.z_max_nm * NM),
        ("background material", "<Object defined dielectric>"),
        ("index", cfg.background_index),
        ("mesh accuracy", cfg.mesh_accuracy),
        ("simulation time", cfg.simulation_time_fs * FS),
        ("use early shutoff", 1),
        ("auto shutoff min", cfg.auto_shutoff_min),
        ("pml profile", cfg.pml_profile),
        # Boundary strings the application accepts, exactly (verified by setting
        # each one and reading it back): "PML", "Metal", "Periodic",
        # "Symmetric", "Anti-Symmetric", "Bloch", "PMC". Input is
        # case-insensitive; the read-back is always capitalized as above.
        ("x min bc", in_plane_bc),
        ("x max bc", in_plane_bc),
        ("y min bc", in_plane_bc),
        ("y max bc", in_plane_bc),
        ("z min bc", "PML"),
        ("z max bc", "PML"),
    ]))

    # ---- structure -------------------------------------------------------
    # One pillar per cell, centered. "material" precedes "index" because "index"
    # holds the object-defined-dielectric value; both can go in one OrderedDict
    # because add* applies the mapping in iteration order.
    fdtd.addrect(properties=OrderedDict([
        ("name", "pillar"),
        ("x", 0.0),
        ("x span", cfg.pillar_x_nm * NM),
        ("y", 0.0),
        ("y span", cfg.pillar_y_nm * NM),
        ("z min", 0.0),
        ("z max", cfg.pillar_height_nm * NM),
        ("material", cfg.pillar_material),
    ]))
    if cfg.pillar_material == "<Object defined dielectric>":
        fdtd.setnamed("pillar", "index", cfg.pillar_index)

    # ---- source ----------------------------------------------------------
    # "injection axis" comes FIRST: it decides which spans are active. With
    # "z-axis" the source is a z-normal sheet and its "z span" is inactive.
    # Verified enum values: injection axis "x-axis"/"y-axis"/"z-axis";
    # direction "Forward"/"Backward"; plane wave type "Bloch/periodic"
    # (default), "BFAST", "Diffracting".
    #
    # The sheet spans the whole cell. Under periodic boundaries a source
    # narrower than the cell injects a truncated, non-periodic field, and R + T
    # then misses power for a reason that has nothing to do with the structure.
    plane_wave_type = "BFAST" if cfg.use_bfast else "Bloch/periodic"
    fdtd.addplane(properties=OrderedDict([
        ("name", "source"),
        ("injection axis", "z-axis"),
        ("direction", "Forward"),
        ("plane wave type", plane_wave_type),
        ("x", 0.0),
        ("x span", cfg.pitch_x_m),
        ("y", 0.0),
        ("y span", cfg.pitch_y_m),
        ("z", cfg.source_z_nm * NM),
        ("angle theta", cfg.angle_theta_deg),
        ("angle phi", cfg.angle_phi_deg),
        ("polarization angle", cfg.polarization_angle_deg),
        ("override global source settings", 0),
    ]))
    # The source property that names the whole Bloch problem is
    # "angle to wavevector conversion". It reads back "center frequency", and
    # that is its ONLY accepted value on 2026 R1 - every other string tried
    # raises "the value supplied is not acceptable for the property". There is no
    # per-frequency conversion to switch to, which is why BFAST exists.

    if cfg.use_bfast:
        # Selecting "BFAST" on the SOURCE flips the solver's "use bfast fdtd" to
        # 1 by itself (verified: it reads 1 immediately afterwards). Do not then
        # set it directly - it is inactive, and
        #     setnamed("FDTD", "use bfast fdtd", 1)
        # raises LumApiError: in setnamed, the requested property
        # 'use bfast fdtd' is inactive.
        # Only these two knobs are yours. Installed defaults: bfast alpha 1.0,
        # bfast dt multiplier 0.5.
        fdtd.setnamed("FDTD", "bfast alpha", cfg.bfast_alpha)
        fdtd.setnamed("FDTD", "bfast dt multiplier", cfg.bfast_dt_multiplier)
        # The application accepts BFAST alongside "Periodic" in-plane boundaries
        # without complaining at set time (verified), so choosing Bloch here is
        # deliberate - no check in the application will catch that mistake.

    # ---- monitors --------------------------------------------------------
    # "monitor type" comes first: "2D Z-normal" makes "z span" inactive. Verified
    # values: "Point", "Linear X", "Linear Y", "Linear Z", "2D X-normal",
    # "2D Y-normal", "2D Z-normal", "3D".
    #
    # THE REFLECTION MONITOR GOES BEHIND THE SOURCE PLANE - further -z than the
    # source, not between the source and the structure. A plane-wave source in
    # FDTD is a field-equivalent current sheet: it radiates both ways and then
    # cancels its own backward-going field, so everything on the far side of the
    # sheet from the propagation direction is purely what the structure sent
    # back. Put the monitor between the source and the structure instead and it
    # records incident + reflected superposed; its normalized transmission then
    # comes out near 1 - R and the R you report is wrong by exactly the incident
    # power. There is no error message for this - the number just looks odd.
    #
    # Both monitors span the whole unit cell, for the same reason as the source:
    # a monitor narrower than the cell integrates part of the Poynting flux, and
    # R + T lands below 1 for a purely geometric reason.
    for name, z_nm in (("R_monitor", cfg.r_monitor_z_nm), ("T_monitor", cfg.t_monitor_z_nm)):
        fdtd.addpower(properties=OrderedDict([
            ("name", name),
            ("monitor type", "2D Z-normal"),
            ("x", 0.0),
            ("x span", cfg.pitch_x_m),
            ("y", 0.0),
            ("y span", cfg.pitch_y_m),
            ("z", z_nm * NM),
            ("override global monitor settings", 0),
        ]))

    # An in-plane index slice through the middle of the pillar. On a unit cell
    # this is the one picture worth having: it shows the meshed footprint against
    # the cell edges, so a pillar that wraps the boundary, or a fill factor the
    # mesh rounded off, is visible before the run rather than after.
    fdtd.addindex(properties=OrderedDict([
        ("name", "index_xy"),
        ("monitor type", "2D Z-normal"),
        ("x", 0.0),
        ("x span", cfg.pitch_x_m),
        ("y", 0.0),
        ("y span", cfg.pitch_y_m),
        ("z", 0.5 * cfg.pillar_height_nm * NM),
    ]))

    # Read back the wavevector the solver actually derived rather than trusting
    # the formula. "set based on source angle" defaults to 1, and that is what
    # makes kx/ky follow the source; turn it off only to sweep k by hand for a
    # band structure. "bloch units" defaults to "bandstructure"; the other
    # accepted value is "SI", which reports k in rad/m.
    # BOTH components are needed: the polar angle comes from the magnitude of
    # the in-plane wavevector, and at any azimuth other than 0 part of it is ky.
    if not cfg.needs_bloch:
        return None
    return (float(fdtd.getnamed("FDTD", "kx")), float(fdtd.getnamed("FDTD", "ky")))


# --------------------------------------------------------------------------
# Run and report
# --------------------------------------------------------------------------

def run_and_report(fdtd, cfg: Config, project: Path) -> dict:
    fdtd.run()
    fdtd.save(str(project))

    # A power monitor's "T" result is the power through it normalized to the
    # source power, signed by the monitor normal (+z for a Z-normal monitor). The
    # reflected wave crosses R_monitor travelling -z, so its T is negative and
    # R = -T. transmission("R_monitor") returns the same numbers.
    t_result = require_result(fdtd, "T_monitor", "T")
    r_result = require_result(fdtd, "R_monitor", "T")
    lam_nm = np.asarray(t_result["lambda"]).ravel() / NM
    trans = np.asarray(t_result["T"]).ravel()
    refl = -np.asarray(r_result["T"]).ravel()
    total = refl + trans

    print()
    print(f"{'lambda (nm)':>12} {'R':>10} {'T':>10} {'R+T':>10}")
    for lam, r_v, t_v, s_v in zip(lam_nm, refl, trans, total):
        print(f"{lam:12.1f} {r_v:10.5f} {t_v:10.5f} {s_v:10.5f}")

    worst = float(np.max(np.abs(total - 1.0)))
    worst_nm = float(lam_nm[int(np.argmax(np.abs(total - 1.0)))])
    lossless = cfg.pillar_material == "<Object defined dielectric>"

    print()
    print(f"max |R + T - 1| = {worst:.3e} at {worst_nm:.1f} nm "
          f"(tolerance {cfg.energy_tolerance:.3e})")

    if worst <= cfg.energy_tolerance:
        print("energy conserved within tolerance")
    elif not lossless:
        print(
            f"R + T is off by {worst:.3e}, but {cfg.pillar_material!r} is a database\n"
            "material and part of that is real absorption. Before calling the remainder\n"
            "A = 1 - R - T, re-run once with pillar_material = '<Object defined\n"
            "dielectric>' and confirm the lossless case closes to within tolerance."
        )
    else:
        print(
            "ENERGY NOT CONSERVED, and this structure is lossless - so this is a setup\n"
            "problem, not physics. In rough order of how often each one is the cause:\n"
            "  * R+T drifts smoothly with wavelength, or is worst at the band edges: the\n"
            "    fields had not decayed when the run ended, so every DFT integrated a\n"
            f"    truncated signal. Check whether it stopped at 'simulation time'\n"
            f"    ({cfg.simulation_time_fs:g} fs) or at 'auto shutoff min' ({cfg.auto_shutoff_min:g});\n"
            "    raise the one that ended it and confirm R and T stop moving.\n"
            "  * R+T < 1 and worst at the short-wavelength end: a diffraction order has\n"
            "    turned on and is running near grazing into PML built for normal incidence.\n"
            f"    Orders other than (0, 0) propagate below {cfg.first_order_cutoff_nm():.0f} nm here. Set\n"
            "    'pml profile' to 3 (steep angle, 12 layers) or raise 'pml layers'.\n"
            "  * R+T < 1 by a roughly constant amount: a monitor is narrower than the cell,\n"
            f"    or too close to the PML. Both monitors must use x span = {cfg.pitch_x_nm:g} nm and\n"
            f"    y span = {cfg.pitch_y_nm:g} nm, and every plane must stay at least\n"
            f"    {cfg.pml_clearance_factor * cfg.lambda_max_m / NM:.0f} nm from z min and z max.\n"
            "  * R+T > 1: a resonance is still ringing at shutoff, or the source plane\n"
            "    overlaps the structure. The source sheet must sit in uniform background.\n"
            "  * R implausibly small and T near 1: the reflection monitor ended up in FRONT\n"
            "    of the source instead of behind it."
        )

    return {
        "lambda_nm": lam_nm,
        "R": refl,
        "T": trans,
        "R_plus_T": total,
        "max_abs_energy_error": worst,
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Periodic unit cell under plane-wave illumination: R, T and R+T."
    )
    parser.add_argument("--out", default="periodic_grating.fsp", help="output .fsp path")
    parser.add_argument("--pitch", type=float, default=None,
                        help="square lattice pitch in nm; sets both x and y")
    parser.add_argument("--angle", type=float, default=0.0,
                        help="incidence angle theta in degrees. Nonzero switches the in-plane "
                             "boundaries from Periodic to Bloch and prints the "
                             "frequency-dependent-angle warning")
    parser.add_argument("--phi", type=float, default=0.0,
                        help="azimuthal angle phi in degrees (0 puts the in-plane k on x)")
    parser.add_argument("--bfast", action="store_true",
                        help="use a BFAST plane wave so the angle stays fixed across the band")
    parser.add_argument("--mesh-accuracy", type=int, default=3, choices=range(1, 9),
                        metavar="1-8", help="1-8, default 3 (installed default is 2)")
    parser.add_argument("--frequency-points", type=int, default=31)
    parser.add_argument("--simulation-time-fs", type=float, default=2000.0)
    parser.add_argument("--run", action="store_true",
                        help="solve in this session and print R, T and R+T")
    parser.add_argument("--show", action="store_true",
                        help="open the application window instead of running hidden")
    parser.add_argument("--lumapi", default=None, help="explicit path to lumapi.py")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    overrides = dict(
        angle_theta_deg=args.angle,
        angle_phi_deg=args.phi,
        use_bfast=args.bfast,
        mesh_accuracy=args.mesh_accuracy,
        frequency_points=args.frequency_points,
        simulation_time_fs=args.simulation_time_fs,
    )
    if args.pitch is not None:
        overrides["pitch_x_nm"] = args.pitch
        overrides["pitch_y_nm"] = args.pitch
    cfg = Config(**overrides)
    cfg.validate()

    project = Path(args.out).resolve()
    project.parent.mkdir(parents=True, exist_ok=True)

    print(f"cell            {cfg.pitch_x_nm:g} x {cfg.pitch_y_nm:g} nm, "
          f"z {cfg.z_min_nm:g} to {cfg.z_max_nm:g} nm")
    print(f"band            {cfg.wavelength_start_nm:g}-{cfg.wavelength_stop_nm:g} nm, "
          f"{cfg.frequency_points} points, center frequency at "
          f"{cfg.center_wavelength_m / NM:.1f} nm")
    print(f"mesh accuracy   {cfg.mesh_accuracy} "
          f"({MESH_CELLS_PER_WAVELENGTH[cfg.mesh_accuracy]} cells per wavelength)")
    print(f"boundaries      x/y {'Bloch' if cfg.needs_bloch else 'Periodic'}, "
          f"z PML (profile {cfg.pml_profile})")
    # In the incident medium, from the formula k; the solver's read-back k is
    # compared with it after the build.
    # With a substrate or superstrate of another index, ask again for that
    # medium: diffraction_report(cfg, index=n_substrate).
    for line in diffraction_lines(diffraction_report(cfg)):
        print(line)
    if cfg.use_bfast and not cfg.angled:
        print("note            --bfast at theta = 0 only costs time; Periodic is exact there")

    lumapi = load_lumapi(args.lumapi)
    with lumapi.FDTD(hide=not args.show) as fdtd:
        print(f"FDTD            {fdtd.version()}")
        k_bloch = build(fdtd, cfg)
        if k_bloch is not None:
            print(f"solver kx, ky   {k_bloch[0]:.6f}, {k_bloch[1]:.6f} "
                  "(bandstructure units, = k_i * pitch_i / 2pi)")
            expected = cfg.bloch_k_bandstructure()
            if max(abs(a - b) for a, b in zip(k_bloch, expected)) > 1e-6 and not cfg.use_bfast:
                print(f"note            formula expects {expected[0]:.6f}, {expected[1]:.6f}; the "
                      "angles below use the solver's values")
        warn_about_angle(cfg, k_bloch)

        fdtd.save(str(project))
        print(f"\nsaved {project}")

        if args.run:
            run_and_report(fdtd, cfg, project)
        else:
            log = project.with_name(project.stem + "_p0.log")
            print("not solved. Add --run, or solve headless with the engine binary:")
            print(f'  fdtd-engine.exe -t 1 "{project}"')
            print(f'  then check "{log.name}" for the literal string')
            print('  "Simulation completed successfully", and for')
            print('  "Completed N iterations, or <X>s of Simulation Time" - if <X> equals')
            print(f'  {cfg.simulation_time_fs:g} fs the run ended at the time limit, not by auto')
            print("  shutoff. The engine finished, but that alone does not show the fields")
            print("  decayed: confirm R and T stop changing with a longer simulation time.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
