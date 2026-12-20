"""Dipole emitter over a nanoantenna: symmetry reduction, closed near-field box, far-field directivity.

Builds a 3D FDTD project with an electric dipole above a free-standing TiO2 disk
on an SiO2 pedestal, a six-face DFT monitor box around the emitter, and a
near-to-far projection that returns directivity D(theta, phi), the radiated and
injected power, and the emission enhancement (Purcell factor).

Each reported quantity is named for what it is. They are easy to mislabel, and a
mislabeled one still looks like a sensible number:

    directivity            D = 4 pi U(theta, phi) / P_rad    dimensionless; its peak is the gain
                                                             of a lossless antenna
    collection fraction    P_cone / P_rad  or  P_cone / P_upper   share of the pattern in a cone
    extraction efficiency  P_cone / P_injected               collection including absorption loss
    radiative efficiency   P_rad / P_injected                1 for a lossless structure
    emission enhancement   P_injected / P_homogeneous        Purcell factor of the emitter

    U              radiant intensity from the far-field projection (W/sr)
    P_rad          net power leaving the closed monitor box
    P_injected     dipolepower(f): power the dipole delivers into this structure
    P_homogeneous  sourcepower(f): power the same dipole radiates in the bare background

A cone-to-hemisphere power ratio is a collection fraction, not a directivity.
The collection cone is about +z inside the upper hemisphere, so
--cone-half-angle-deg must be in (0, 90]; anything else is a usage error.

The point of this example is the *symmetry validation loop*. A wrong parity
produces clean, plausible, completely wrong numbers with no warning, so build the
same project twice and compare:

    python dipole_farfield.py --orientation x --all --out runs/x_sym
    python dipole_farfield.py --orientation x --all --out runs/x_full --no-symmetry
    python dipole_farfield.py --compare runs/x_sym/summary.json runs/x_full/summary.json

Only the lateral boundary conditions differ between those two builds. Span,
mesh, geometry, source and all six monitors are identical, so any difference in
the pattern, P_rad or the emission enhancement is the symmetry reduction being
wrong. --compare enforces exactly that: it refuses to validate unless one run is
symmetric and the other full-domain, each summary's boundary read-back is exactly
what this script builds for that dipole and symmetry state, the emitter read-back
matches the orientation, the two models are otherwise identical (a fingerprint of
values read back from each project), the frequency grids match, both runs
completed, and every compared metric and directivity cut is present and finite.
Recorded metadata is checked, not trusted: the fingerprint is recomputed from the
model state, configuration and orientation the summary records and must equal the
stored one; the termination status must be 1 (full simulation time) or 2 (auto
shutoff) and agree with the `completed` flag; and each cut must be recorded at
the azimuth its name states.
Exit codes: 0 validated, 1 metrics disagree, 2 the two summaries are not a valid
symmetric/full-domain pair or lack the evidence to say.

The stored cuts are D(theta) at phi = 0 and phi = 90 deg. The phi grid always
contains those azimuths: --phi-step-deg is an upper limit, reduced to the next
step that divides 90 deg (40 becomes 30), and the summary records the step used
(phi_step_used_deg) and the azimuth of each cut (directivity_cut_azimuth_deg).

The summary also records farfield_over_box_power: the far-field radiant intensity
integrated over the sphere, divided by the net flux through the monitor box. A
directivity always integrates to 4 pi because it is normalized by its own
integral, so that closure cannot show a projection is complete; this ratio can.

A database material the installation lacks stops the build. Substituting a
constant index is a different model, so it happens only with
--allow-material-fallback, and the material each object ends up with is read
back and recorded.

Written and checked against Lumerical 2026 R1. On another release, re-check:
  - Every property and material string here passes
    `python scripts/lint_lumerical.py examples/dipole_farfield.py`.
  - The face summation, mirror parity vectors and Prad formula below were read out
    of the analysis script inside the shipped object-library file
    <install>/Resources/fdtd-library/directivity.fsp
    (`python scripts/lum_example.py inspect directivity`), which is what the
    "directivity" analysis group actually runs. It uses `farfieldexact` on six
    monitors named x1/x2/y1/y2/z1/z2, exactly as here.
  - `dipolepower` docs: "the power that was injected into the simulation region";
    `sourcepower` docs: "the power the dipole source would radiate in a
    homogeneous medium". dipolepower is not reliable for a dipole inside an
    absorbing medium; the monitor box is the measurement to trust there.
  - `farfieldexact` docs: "The projections from multiple monitors can be added to
    create a total far field projection."
  - The shipped far-field analysis group is the higher-level alternative to
    calling farfieldexact yourself; see references/results.md.

Hard requirement on the monitor box: every face must sit in ONE homogeneous medium
that extends to infinity beyond it. That is why the substrate here is a finite
pedestal fully inside the box rather than a semi-infinite slab. A slab crossing the
box wall silently invalidates the projection - project the top face alone in that
case, or use a substrate-aware method.
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

UM = 1e-6
NM = 1e-9
FS = 1e-15
C0 = 299_792_458.0
ETA0 = 376.730_313_412  # sqrt(mu0/eps0); the shipped directivity group uses sqrt(mu0/eps0)

# numpy 2 renamed trapz to trapezoid; accept either.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


@dataclass(frozen=True)
class Config:
    """Everything the build depends on. Change values here, not in the builders."""

    # Source spectrum.
    wavelength_start_nm: float = 600.0
    wavelength_stop_nm: float = 700.0
    wavelength_project_nm: float = 650.0  # the single wavelength the far field is projected at
    frequency_points: int = 5

    # Geometry (all inside the near-field box, all surrounded by air).
    pedestal_radius_nm: float = 250.0
    pedestal_height_nm: float = 300.0
    pedestal_material: str = "SiO2 (Glass) - Palik"
    pedestal_fallback_index: float = 1.45
    disk_radius_nm: float = 180.0
    disk_height_nm: float = 140.0
    disk_material: str = "TiO2 (Titanium Dioxide) - Devore"
    disk_fallback_index: float = 2.4
    dipole_gap_nm: float = 50.0  # dipole height above the top face of the disk

    # Near-field box. Half-spans measured from the origin (disk base plane, z = 0).
    box_xy_half_nm: float = 1000.0
    box_z_min_nm: float = -900.0
    box_z_max_nm: float = 1100.0
    box_down_sample: int = 1

    # Distance from each box face out to the PML. Keep >= lambda/2 in the background.
    pml_margin_nm: float = 400.0

    # Solver.
    mesh_accuracy: int = 3  # integer 1-8; 3 -> 14 cells per wavelength
    simulation_time_fs: float = 1000.0
    auto_shutoff_min: float = 1e-5  # the 2026 R1 default; tighten further for resonators
    pml_layers: int = 12

    # Far-field angular grid, degrees. The phi step is an upper limit: the grid
    # always holds phi = 0, 90, 180 and 270 deg (see phi_intervals), so a step
    # that does not divide 90 is reduced to the next one that does.
    theta_step_deg: float = 2.0
    phi_step_deg: float = 5.0
    projection_radius_m: float = 100.0  # the shipped directivity group uses R = 100 m
    # Half angle of the collection cone about +z used for the collection
    # fractions. 30 deg is NA = 0.5 in air.
    collection_half_angle_deg: float = 30.0

    @property
    def wavelength_center_nm(self) -> float:
        return 0.5 * (self.wavelength_start_nm + self.wavelength_stop_nm)

    @property
    def frequency_project_hz(self) -> float:
        return C0 / (self.wavelength_project_nm * NM)

    @property
    def dipole_z_nm(self) -> float:
        return self.disk_height_nm + self.dipole_gap_nm


# ---------------------------------------------------------------------------
# Symmetry decision. This is the part that is easy to get wrong and silent when
# it is wrong.
#
# Parity rule, from the Ansys article "Symmetric and anti-symmetric BCs in FDTD
# and MODE" (optics.ansys.com article 360034382694). This convention is NOT
# stated anywhere in the local install - not in docs.json, not in lumapi.py - so
# it cannot be verified offline. Treat the assignments below as a starting point
# and confirm them once with --no-symmetry, which is why that flag exists.
#     Symmetric BC      -> NORMAL electric field is zero      (tangential H zero)
#     Anti-Symmetric BC -> TANGENTIAL electric field is zero  (normal H zero)
#
# Apply it to a point dipole sitting on both planes. For an x-oriented dipole the
# x = 0 plane sees only Ex, which is normal to that plane, so the tangential E
# (Ey, Ez) vanishes there -> Anti-Symmetric at x min. The y = 0 plane sees Ex as a
# tangential field and Ey (the normal component) vanishes -> Symmetric at y min.
# A z dipole has no in-plane E component on either plane -> Symmetric on both.
#
# Verify, do not trust: run once with --no-symmetry and compare. A wrong parity
# produces a clean, plausible, wrong answer with no warning.
# ---------------------------------------------------------------------------
SYMMETRY_BC = {
    "x": {"x min bc": "Anti-Symmetric", "y min bc": "Symmetric"},
    "y": {"x min bc": "Symmetric", "y min bc": "Anti-Symmetric"},
    "z": {"x min bc": "Symmetric", "y min bc": "Symmetric"},
}

FULL_DOMAIN_BC = {"x min bc": "PML", "y min bc": "PML"}

# theta/phi of the dipole moment. theta is from +z, phi from +x in the xy plane.
DIPOLE_ORIENTATION = {
    "x": {"theta": 90.0, "phi": 0.0},
    "y": {"theta": 90.0, "phi": 90.0},
    "z": {"theta": 0.0, "phi": 0.0},
}

# Sign of the mirrored far field when a min face was never simulated, read from the
# analysis script of the shipped directivity.fsp. `symm` is +1 for a Symmetric BC on
# that plane and -1 for Anti-Symmetric; the vector multiplies (Ex, Ey, Ez).
#   x1 from x2:  evaluate at (-x,  y,  z), components * symm_x * [ 1, -1, -1]
#   y1 from y2:  evaluate at ( x, -y,  z), components * symm_y * [-1,  1, -1]
#   z1 from z2:  evaluate at ( x,  y, -z), components * symm_z * [-1, -1,  1]
MIRROR_PARITY = {
    "x": np.array([1.0, -1.0, -1.0]),
    "y": np.array([-1.0, 1.0, -1.0]),
    "z": np.array([-1.0, -1.0, 1.0]),
}

# Six box faces: monitor name, "2D <axis>-normal" plane, and the sign with which the
# face enters the surface integral. The min faces have an outward normal along the
# negative axis, so the shipped group subtracts them.
FACES = (
    ("ff_x1", "x", -1.0),
    ("ff_x2", "x", +1.0),
    ("ff_y1", "y", -1.0),
    ("ff_y2", "y", +1.0),
    ("ff_z1", "z", -1.0),
    ("ff_z2", "z", +1.0),
)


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
    path = find_lumapi(explicit)
    spec = importlib.util.spec_from_file_location("lumapi", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load lumapi from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["lumapi"] = module
    spec.loader.exec_module(module)
    return module


def set_material(fdtd, material: str, fallback_index: float, allow_fallback: bool = False) -> str:
    """Assign a database material to the selected object.

    A material the installed database lacks is an ERROR by default: a constant
    index in place of a dispersive material is a different model, and a typo in
    the name looks exactly like a missing database entry. With
    allow_fallback=True (--allow-material-fallback) the object is given
    `<Object defined dielectric>` at `fallback_index` instead - the literal
    string the application expects; `index` is only active once it is set.
    Either way read_model_state() records what the object ended up with.
    """
    try:
        fdtd.set("material", material)
        return material
    except Exception as exc:  # LumApiError when the database name is not installed
        if not allow_fallback:
            raise RuntimeError(
                f"material {material!r} was rejected ({exc}). Check the exact name with "
                "'python scripts/lum_docs.py materials --grep <name>', or pass "
                f"--allow-material-fallback to substitute a constant index n = {fallback_index}."
            ) from exc
        print(f"WARNING: material {material!r} unavailable ({exc}); "
              f"substituting a constant index n = {fallback_index}")
        fdtd.set("material", "<Object defined dielectric>")
        fdtd.set("index", fallback_index)
        return "<Object defined dielectric>"


# ---------------------------------------------------------------------------
# Read-back. The record of a run describes the model that exists in the project,
# not the one the command line asked for.
# ---------------------------------------------------------------------------
BOUNDARY_KEYS = ("x min bc", "x max bc", "y min bc", "y max bc", "z min bc", "z max bc")
SYMMETRY_TYPES = ("Symmetric", "Anti-Symmetric")

# object name -> properties read back into the model state.
STATE_PROPERTIES = {
    "FDTD": ("x min", "x max", "y min", "y max", "z min", "z max", "mesh accuracy",
             "simulation time", "auto shutoff min", "pml layers", "background material", "index"),
    "pedestal_sio2": ("x", "y", "radius", "z min", "z max", "material", "index"),
    "disk_tio2": ("x", "y", "radius", "z min", "z max", "material", "index"),
    "emitter": ("x", "y", "z", "theta", "phi", "dipole type"),
}

# getresult("FDTD", "status") after a run. These are the two values the installed
# lumopt (optimization.py, check_simulation_was_successful) accepts as a
# completed run; any other value is not one. Neither says the fields decayed
# enough for a given measurement - that is a separate question.
STATUS_MEANING = {1: "reached the simulation time limit", 2: "auto shutoff"}


def _plain(value):
    """A JSON-stable scalar: numbers to 9 significant digits, text stripped.
    Some numeric properties read back as text ('1'), so text is parsed first."""
    if isinstance(value, str):
        text = value.strip()
        try:
            value = float(text)
        except ValueError:
            return text
    try:
        return float(f"{float(np.asarray(value).reshape(-1)[0]):.9g}")
    except (TypeError, ValueError, IndexError):
        return str(value)


def read_boundary_conditions(fdtd) -> dict[str, str]:
    """The six boundary conditions the PROJECT has, read back from the solver."""
    return {key: str(fdtd.getnamed("FDTD", key)).strip() for key in BOUNDARY_KEYS}


def has_symmetry(bcs: dict[str, str]) -> bool:
    return any(bcs[key] in SYMMETRY_TYPES for key in ("x min bc", "y min bc"))


def read_model_state(fdtd) -> dict:
    """Solver, geometry, material and source settings as the application reports them.

    A property that is inactive in the object's current state - "index" on an
    object with a database material - cannot be read and is recorded as None.
    """
    state = {}
    for name, props in STATE_PROPERTIES.items():
        entry = {}
        for prop in props:
            try:
                entry[prop] = _plain(fdtd.getnamed(name, prop))
            except Exception:
                entry[prop] = None
        state[name] = entry
    return state


def _fingerprint(state, config, orientation) -> str:
    payload = {"state": state, "orientation": orientation, "config": config}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def fingerprint(state: dict, cfg: Config, orientation: str) -> str:
    """Hash of everything two runs must share to be comparable.

    Boundary conditions are deliberately left out: they are the one intended
    difference between a symmetric and a full-domain run.
    """
    return _fingerprint(state, asdict(cfg), orientation)


def summary_fingerprint(summary: dict) -> str | None:
    """The same hash, recomputed from what a stored summary itself records.

    The model state, the configuration and the orientation survive the JSON
    round trip unchanged, so for a summary that --analyze wrote this equals its
    `model_fingerprint`. If it does not, a recorded value was changed after the
    fingerprint was taken, and the fingerprint no longer describes the summary.
    Returns None when the summary does not hold what the hash is taken over.
    """
    try:
        return _fingerprint(summary["model_state"], summary["config"], summary["orientation"])
    except (KeyError, TypeError, ValueError):
        return None


def termination_status(fdtd) -> dict:
    """How the run ended, from the solver's own status result."""
    try:
        raw = np.asarray(fdtd.getresult("FDTD", "status")).reshape(-1)[0]
        status = int(round(float(raw)))
    except Exception as exc:
        return {"status": None, "meaning": f"unreadable ({exc})", "completed": False}
    return {
        "status": status,
        "meaning": STATUS_MEANING.get(status, "not a completed run"),
        "completed": status in STATUS_MEANING,
    }


def termination_defect(label: str, termination) -> str | None:
    """Why a stored termination record is not that of a completed run, or None.

    The status decides: only 1 (full simulation time) and 2 (auto shutoff) are
    completed runs. The `completed` flag is not taken on trust - a record whose
    flag disagrees with its own status contradicts itself and is rejected too.
    """
    if not isinstance(termination, dict):
        return f"{label} has no termination record"
    status, completed = termination.get("status"), termination.get("completed")
    is_completed_status = (isinstance(status, (int, float)) and not isinstance(status, bool)
                           and status in STATUS_MEANING)
    if not isinstance(completed, bool) or completed != is_completed_status:
        return (f"{label} records termination status {status!r} together with completed = "
                f"{completed!r}; a completed run has status "
                f"{' or '.join(str(code) for code in sorted(STATUS_MEANING))} and completed = "
                "true, so this record contradicts itself")
    if not is_completed_status:
        return f"{label} is not a completed run (termination status {status!r})"
    return None


def domain_bounds_nm(cfg: Config) -> dict[str, float]:
    """Full physical span. Do NOT halve it when using symmetry - the BC omits the
    shaded region for you, and a hand-halved span changes the physics."""
    margin = cfg.pml_margin_nm
    return {
        "x min": -(cfg.box_xy_half_nm + margin),
        "x max": +(cfg.box_xy_half_nm + margin),
        "y min": -(cfg.box_xy_half_nm + margin),
        "y max": +(cfg.box_xy_half_nm + margin),
        "z min": cfg.box_z_min_nm - margin,
        "z max": cfg.box_z_max_nm + margin,
    }


def boundary_conditions(orientation: str, use_symmetry: bool) -> dict[str, str]:
    lateral = SYMMETRY_BC[orientation] if use_symmetry else FULL_DOMAIN_BC
    return {
        "x min bc": lateral["x min bc"],
        "x max bc": "PML",
        "y min bc": lateral["y min bc"],
        "y max bc": "PML",
        "z min bc": "PML",
        "z max bc": "PML",
    }


def add_solver(fdtd, cfg: Config, orientation: str, use_symmetry: bool) -> dict[str, str]:
    bounds = domain_bounds_nm(cfg)
    bcs = boundary_conditions(orientation, use_symmetry)
    fdtd.addfdtd(
        properties=OrderedDict(
            [
                ("dimension", "3D"),
                ("x min", bounds["x min"] * NM),
                ("x max", bounds["x max"] * NM),
                ("y min", bounds["y min"] * NM),
                ("y max", bounds["y max"] * NM),
                ("z min", bounds["z min"] * NM),
                ("z max", bounds["z max"] * NM),
                ("background material", "<Object defined dielectric>"),
                ("index", 1.0),  # inactive until "background material" is set above
                ("mesh type", "auto non-uniform"),
                ("mesh accuracy", cfg.mesh_accuracy),
                ("simulation time", cfg.simulation_time_fs * FS),
                ("use early shutoff", 1),
                ("auto shutoff min", cfg.auto_shutoff_min),
                ("pml layers", cfg.pml_layers),
                ("x min bc", bcs["x min bc"]),
                ("x max bc", bcs["x max bc"]),
                ("y min bc", bcs["y min bc"]),
                ("y max bc", bcs["y max bc"]),
                ("z min bc", bcs["z min bc"]),
                ("z max bc", bcs["z max bc"]),
            ]
        )
    )
    # The solver object cannot be renamed - its "name" property is inactive. It is
    # always addressed as "FDTD".
    if use_symmetry:
        # Commonly set alongside symmetry boundaries. Its exact effect is not
        # documented in the local install, so it is not relied on here: build()
        # reads the six boundary conditions back and records what was applied.
        fdtd.setnamed("FDTD", "allow symmetry on all boundaries", 1)
    return bcs


def add_geometry(fdtd, cfg: Config, allow_material_fallback: bool = False) -> None:
    """SiO2 pedestal + TiO2 disk, both entirely inside the near-field box.

    Both objects are bodies of revolution about z, so they are invariant under the
    x = 0 and y = 0 mirrors - a prerequisite for any symmetry BC on those planes.
    """
    fdtd.addcircle()
    fdtd.set("name", "pedestal_sio2")
    fdtd.set("x", 0.0)
    fdtd.set("y", 0.0)
    fdtd.set("radius", cfg.pedestal_radius_nm * NM)
    fdtd.set("z min", -cfg.pedestal_height_nm * NM)
    fdtd.set("z max", 0.0)
    set_material(fdtd, cfg.pedestal_material, cfg.pedestal_fallback_index, allow_material_fallback)

    fdtd.addcircle()
    fdtd.set("name", "disk_tio2")
    fdtd.set("x", 0.0)
    fdtd.set("y", 0.0)
    fdtd.set("radius", cfg.disk_radius_nm * NM)
    fdtd.set("z min", 0.0)
    fdtd.set("z max", cfg.disk_height_nm * NM)
    set_material(fdtd, cfg.disk_material, cfg.disk_fallback_index, allow_material_fallback)


def add_source(fdtd, cfg: Config, orientation: str) -> None:
    angles = DIPOLE_ORIENTATION[orientation]
    # adddipole is NOT in lumapi's addScriptCommands allowlist, so unlike
    # addrect/addfdtd/addpower it is bound to plain appCall and takes positional
    # arguments only. adddipole(properties=...) raises
    #   TypeError: ...<lambda>() got an unexpected keyword argument 'properties'
    # Set the properties in order with set() instead; the ordering requirement is
    # identical, it is only the calling convention that differs.
    fdtd.adddipole()
    for prop, value in [
        ("name", "emitter"),
        ("dipole type", "Electric dipole"),
        ("x", 0.0),
        ("y", 0.0),
        ("z", cfg.dipole_z_nm * NM),
        ("theta", angles["theta"]),
        ("phi", angles["phi"]),
        ("override global source settings", 0),
        # dipolepower() needs the dipole's own local field recorded. It costs one
        # point monitor's worth of memory.
        ("record local field", 1),
    ]:
        fdtd.set(prop, value)
    fdtd.setglobalsource("set wavelength", 1)
    fdtd.setglobalsource("wavelength start", cfg.wavelength_start_nm * NM)
    fdtd.setglobalsource("wavelength stop", cfg.wavelength_stop_nm * NM)


def add_farfield_box(fdtd, cfg: Config) -> None:
    """Six DFT monitors forming a closed box around the emitter.

    All six are created in both the symmetric and full-domain builds so the object
    sets are identical. Under symmetry the ff_x1 / ff_y1 faces lie entirely in the
    omitted region and record nothing; the analysis detects that with havedata()
    and reconstructs them by mirroring their partner, which is exactly what the
    shipped directivity analysis group does.
    """
    half = cfg.box_xy_half_nm * NM
    z_min = cfg.box_z_min_nm * NM
    z_max = cfg.box_z_max_nm * NM
    down = cfg.box_down_sample

    plane_geometry = {
        "ff_x1": [("monitor type", "2D X-normal"), ("x", -half), ("y", 0.0), ("y span", 2 * half),
                  ("z min", z_min), ("z max", z_max),
                  ("down sample Y", down), ("down sample Z", down)],
        "ff_x2": [("monitor type", "2D X-normal"), ("x", +half), ("y", 0.0), ("y span", 2 * half),
                  ("z min", z_min), ("z max", z_max),
                  ("down sample Y", down), ("down sample Z", down)],
        "ff_y1": [("monitor type", "2D Y-normal"), ("y", -half), ("x", 0.0), ("x span", 2 * half),
                  ("z min", z_min), ("z max", z_max),
                  ("down sample X", down), ("down sample Z", down)],
        "ff_y2": [("monitor type", "2D Y-normal"), ("y", +half), ("x", 0.0), ("x span", 2 * half),
                  ("z min", z_min), ("z max", z_max),
                  ("down sample X", down), ("down sample Z", down)],
        "ff_z1": [("monitor type", "2D Z-normal"), ("z", z_min), ("x", 0.0), ("x span", 2 * half),
                  ("y", 0.0), ("y span", 2 * half),
                  ("down sample X", down), ("down sample Y", down)],
        "ff_z2": [("monitor type", "2D Z-normal"), ("z", z_max), ("x", 0.0), ("x span", 2 * half),
                  ("y", 0.0), ("y span", 2 * half),
                  ("down sample X", down), ("down sample Y", down)],
    }

    for name, _axis, _sign in FACES:
        # "monitor type" gates which spans are active, so it goes first - which is
        # why this is an OrderedDict and not a plain dict.
        props = [("name", name)] + plane_geometry[name] + [
            ("override global monitor settings", 0),
            ("output power", 1),
        ]
        fdtd.addpower(properties=OrderedDict(props))

    fdtd.setglobalmonitor("use source limits", 1)
    fdtd.setglobalmonitor("use wavelength spacing", 1)
    fdtd.setglobalmonitor("frequency points", cfg.frequency_points)


def add_index_monitor(fdtd, cfg: Config) -> None:
    """Cheap geometry check. Look at this before spending a solve, not after."""
    bounds = domain_bounds_nm(cfg)
    fdtd.addindex(
        properties=OrderedDict(
            [
                ("name", "index_xz"),
                ("monitor type", "2D Y-normal"),
                ("y", 0.0),
                ("x", 0.0),
                ("x span", (bounds["x max"] - bounds["x min"]) * NM),
                ("z min", bounds["z min"] * NM),
                ("z max", bounds["z max"] * NM),
            ]
        )
    )


def build(cfg: Config, orientation: str, use_symmetry: bool, project: Path, lumapi_path=None,
          allow_material_fallback: bool = False) -> dict:
    project.parent.mkdir(parents=True, exist_ok=True)
    lumapi = load_lumapi(lumapi_path)
    fdtd = lumapi.FDTD(hide=True)
    try:
        fdtd.newproject()
        fdtd.deleteall()
        requested = add_solver(fdtd, cfg, orientation, use_symmetry)
        add_geometry(fdtd, cfg, allow_material_fallback)
        add_source(fdtd, cfg, orientation)
        add_farfield_box(fdtd, cfg)
        add_index_monitor(fdtd, cfg)
        # Record what the application now holds, not what was asked for.
        actual = read_boundary_conditions(fdtd)
        state = read_model_state(fdtd)
        fdtd.save(str(project))
    finally:
        fdtd.close()  # a leaked session holds a license seat

    if actual != requested:
        print("WARNING: the project's boundary conditions differ from the request:")
        for key in BOUNDARY_KEYS:
            if actual[key] != requested[key]:
                print(f"  {key}: requested {requested[key]!r}, project has {actual[key]!r}")

    info = {
        "stage": "build",
        "project": str(project).replace("\\", "/"),
        "orientation": orientation,
        "use_symmetry": has_symmetry(actual),
        "boundary_conditions": actual,
        "boundary_conditions_requested": requested,
        "model_state": state,
        "model_fingerprint": fingerprint(state, cfg, orientation),
        "domain_nm": domain_bounds_nm(cfg),
        "config": asdict(cfg),
    }
    build_json = project.with_name(project.stem + "_build.json")
    build_json.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def run(project: Path, lumapi_path=None) -> dict:
    """In-session solve. For GPU or batched headless runs drive fdtd-engine.exe as a
    subprocess instead and parse '<stem>_p0.log' - see references/running.md."""
    lumapi = load_lumapi(lumapi_path)
    fdtd = lumapi.FDTD(filename=str(project), hide=True)
    try:
        fdtd.run()
        fdtd.save(str(project))
    finally:
        fdtd.close()
    return {"stage": "run", "project": str(project).replace("\\", "/")}


# The directivity cuts stored in the summary, and the azimuth each one is taken
# at, in degrees. A cut is only ever stored under a name whose azimuth is a
# sample of the phi grid (cut_samples), never under the nearest sample's.
CUT_AZIMUTH_DEG = {"phi_0_deg": 0.0, "phi_90_deg": 90.0}
ANGLE_TOLERANCE_DEG = 1e-6


def phi_intervals(phi_step_deg: float) -> int:
    """Number of equal azimuth intervals over the full turn; always a multiple of 4.

    phi = 0, 90, 180 and 270 deg have to be samples of the grid, because the
    stored cuts are read there. The requested step is therefore an upper limit:
    the grid takes the fewest intervals, in multiples of 4, whose step does not
    exceed it. 5 deg gives 72 intervals of 5 deg. 40 deg gives 12 intervals of
    30 deg - not 9 of 40 deg, on which the sample nearest 90 deg is 80 deg.
    """
    if not math.isfinite(phi_step_deg) or phi_step_deg <= 0.0:
        raise ValueError(f"the phi step must be a positive number of degrees, not {phi_step_deg!r}")
    return 4 * max(1, math.ceil(90.0 / phi_step_deg - 1e-9))


def cut_samples(phi: np.ndarray) -> dict[str, int]:
    """Index of the phi sample each stored cut (CUT_AZIMUTH_DEG) is read from.

    Raises when the grid has no sample within ANGLE_TOLERANCE_DEG of a cut's
    azimuth, instead of handing back the nearest one under the wrong name.
    """
    phi_deg = np.rad2deg(np.asarray(phi, dtype=float))
    samples = {}
    for key, azimuth in CUT_AZIMUTH_DEG.items():
        index = int(np.argmin(np.abs(phi_deg - azimuth)))
        if abs(phi_deg[index] - azimuth) > ANGLE_TOLERANCE_DEG:
            raise ValueError(
                f"the phi grid has no sample at {azimuth:g} deg (the nearest is "
                f"{phi_deg[index]:g} deg), so the {key} cut cannot be taken from it; build "
                "the grid with sphere_grid(), which always includes that azimuth")
        samples[key] = index
    return samples


def sphere_grid(cfg: Config):
    """theta in [0, pi], phi in [0, 2pi], flattened onto a radius-R sphere.

    The phi step is at most cfg.phi_step_deg and may be smaller: see
    phi_intervals().
    """
    n_theta = int(round(180.0 / cfg.theta_step_deg)) + 1
    n_phi = phi_intervals(cfg.phi_step_deg) + 1
    theta = np.linspace(0.0, math.pi, n_theta)
    phi = np.linspace(0.0, 2.0 * math.pi, n_phi)
    phi_g, theta_g = np.meshgrid(phi, theta, indexing="ij")  # shape (n_phi, n_theta)
    radius = cfg.projection_radius_m
    x = (radius * np.sin(theta_g) * np.cos(phi_g)).ravel()
    y = (radius * np.sin(theta_g) * np.sin(phi_g)).ravel()
    z = (radius * np.cos(theta_g)).ravel()
    return theta, phi, x, y, z


def as_l3(values, npoints: int) -> np.ndarray:
    """farfieldexact returns L x 3 complex (Ex, Ey, Ez). Reshape defensively rather
    than np.squeeze, which would destroy a real singleton axis."""
    arr = np.asarray(values)
    if arr.ndim == 3 and arr.shape[0] == npoints and arr.shape[2] == 3:
        arr = arr[:, 0, :]
    return arr.reshape(npoints, 3)


def parity_sign(bc: str) -> float:
    """+1 for a Symmetric plane, -1 for Anti-Symmetric. The shipped directivity group
    infers this by probing whether a tangential E component is non-zero on the plane;
    here the boundary condition is known, so read it directly."""
    if bc == "Symmetric":
        return 1.0
    if bc == "Anti-Symmetric":
        return -1.0
    raise ValueError(f"{bc!r} is not a symmetry boundary condition")


def face_farfield(fdtd, name: str, axis: str, x, y, z, findex: int, bcs: dict[str, str]) -> np.ndarray:
    """Projection of one box face, mirrored from its partner if it was not simulated."""
    npoints = x.size
    if int(fdtd.havedata(name)) == 1:
        return as_l3(fdtd.farfieldexact(name, x, y, z, findex), npoints)

    partner = name[:-1] + "2"
    if name.endswith("2"):
        raise RuntimeError(
            f"{name} recorded no data. A max face is never in the omitted region, so "
            "the run did not complete or the monitor is disabled."
        )
    symm = parity_sign(bcs[f"{axis} min bc"])
    if axis == "x":
        mirrored = fdtd.farfieldexact(partner, -x, y, z, findex)
    elif axis == "y":
        mirrored = fdtd.farfieldexact(partner, x, -y, z, findex)
    else:
        mirrored = fdtd.farfieldexact(partner, x, y, -z, findex)
    return as_l3(mirrored, npoints) * (symm * MIRROR_PARITY[axis])


def face_power(fdtd, name: str, sign: float) -> np.ndarray:
    """Outward power through one face, normalized to source power.

    transmission() defaults to option 2, which unfolds monitor data across a
    symmetry plane the monitor intersects at x min / y min / z min. A min face that
    was never simulated has no data at all, so it is replaced by its mirror partner.
    """
    if int(fdtd.havedata(name)) == 1:
        return sign * np.asarray(fdtd.transmission(name)).reshape(-1)
    partner = name[:-1] + "2"
    return np.asarray(fdtd.transmission(partner)).reshape(-1)


def pattern_metrics(radiance: np.ndarray, theta: np.ndarray, phi: np.ndarray,
                    half_angle_deg: float) -> dict:
    """Directivity and collection fractions from radiant intensity U(phi, theta).

    `radiance` has shape (n_phi, n_theta) on the full sphere, theta from +z. Only
    ratios of U are used, so its absolute scale cancels.

        directivity        D = 4 pi U / P_rad,  P_rad = integral of U over the sphere
        upper_fraction     P_upper / P_rad      theta <= 90 deg
        cone_of_radiated   P_cone / P_rad       theta <= half_angle_deg about +z
        cone_of_upper      P_cone / P_upper

    The last three are collection fractions; none of them is a directivity. A
    perfectly isotropic emitter has D = 1 everywhere and upper_fraction = 0.5,
    and a cone of half angle a holds (1 - cos a) / 2 of its power.

    `p_rad` is returned in the units of `radiance` times steradian: watts when
    `radiance` is in W/sr. The cone is about +z and lies inside the upper
    hemisphere, so `half_angle_deg` must be in (0, 90]. Anything that would make
    a ratio meaningless raises instead of returning a number: a grid that does
    not cover the sphere, a non-finite or negative pattern, a non-positive
    radiated or upper-hemisphere power.
    """
    radiance = np.asarray(radiance, dtype=float)
    theta = np.asarray(theta, dtype=float)
    phi = np.asarray(phi, dtype=float)
    if not 0.0 < half_angle_deg <= 90.0:
        raise ValueError(
            f"collection half angle {half_angle_deg:g} deg is outside (0, 90]: the cone is "
            "about +z inside the upper hemisphere, so P_cone / P_upper cannot exceed 1")
    if radiance.shape != (phi.size, theta.size):
        raise ValueError(f"radiance has shape {radiance.shape}, expected (n_phi, n_theta) = "
                         f"({phi.size}, {theta.size})")
    if theta.size < 3 or phi.size < 3 or np.any(np.diff(theta) <= 0.0) or np.any(np.diff(phi) <= 0.0):
        raise ValueError("theta and phi must each be increasing with at least three samples")
    tolerance = 1e-9
    if (abs(theta[0]) > tolerance or abs(theta[-1] - math.pi) > tolerance
            or abs((phi[-1] - phi[0]) - 2.0 * math.pi) > tolerance):
        raise ValueError(
            "the angular grid must cover the whole sphere (theta 0..pi, phi over one full "
            "turn with both ends included); P_rad over a partial sphere is not the radiated power")
    if not np.all(np.isfinite(radiance)) or np.any(radiance < 0.0):
        raise ValueError("the radiant intensity has non-finite or negative samples; "
                         "the projection failed or the run diverged")

    # Integrate over phi first. `ring` is then the integrand in theta alone.
    ring = _trapezoid(radiance * np.sin(theta)[None, :], phi, axis=0)
    cumulative = np.concatenate([[0.0], np.cumsum(0.5 * (ring[1:] + ring[:-1]) * np.diff(theta))])

    def power_within(polar_limit: float) -> float:
        """Integral of `ring` from theta = 0 to polar_limit (radians).

        A limit between two samples takes the full intervals below it and a
        partial trapezoid on the last one, with the INTEGRAND interpolated to
        the limit. Interpolating the cumulative integral instead is wrong near
        the pole, where ring ~ sin(theta) starts from zero: half a 2 degree
        step would get half the first interval's power, twice the true share.
        """
        if polar_limit >= theta[-1]:
            return float(cumulative[-1])
        i = int(np.searchsorted(theta, polar_limit, side="right")) - 1
        partial = polar_limit - theta[i]
        ring_at_limit = ring[i] + (ring[i + 1] - ring[i]) * partial / (theta[i + 1] - theta[i])
        return float(cumulative[i] + 0.5 * (ring[i] + ring_at_limit) * partial)

    p_rad = float(cumulative[-1])
    p_upper = power_within(0.5 * math.pi)
    p_cone = power_within(math.radians(half_angle_deg))
    for label, value in (("P_rad (whole sphere)", p_rad), ("P_upper (theta <= 90 deg)", p_upper)):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{label} = {value!r} is not a positive finite power, so the "
                             "ratios normalized by it are undefined")
    return {
        "directivity": 4.0 * math.pi * radiance / p_rad,
        "p_rad": p_rad,
        "upper_fraction": p_upper / p_rad,
        "cone_of_radiated": p_cone / p_rad,
        "cone_of_upper": p_cone / p_upper,
    }


def analyze(cfg: Config, project: Path, orientation: str, use_symmetry: bool,
            out_dir: Path, lumapi_path=None) -> dict:
    theta, phi, x, y, z = sphere_grid(cfg)
    n_theta, n_phi, npoints = theta.size, phi.size, x.size
    cut_index = cut_samples(phi)
    phi_step_used_deg = float(np.rad2deg(phi[1] - phi[0]))
    if abs(phi_step_used_deg - cfg.phi_step_deg) > ANGLE_TOLERANCE_DEG:
        print(f"NOTE: the phi grid uses {phi_step_used_deg:g} deg steps, not the requested "
              f"{cfg.phi_step_deg:g}. It always holds phi = 0, 90, 180 and 270 deg, where the "
              "stored cuts are read, so the step is the next one at or below the request that "
              "divides 90 deg.")

    lumapi = load_lumapi(lumapi_path)
    fdtd = lumapi.FDTD(filename=str(project), hide=True)
    try:
        # Boundary conditions and model come from the PROJECT. The mirror parity
        # below has to match what was simulated, not what this command line says.
        bcs = read_boundary_conditions(fdtd)
        state = read_model_state(fdtd)
        termination = termination_status(fdtd)
        if has_symmetry(bcs) != use_symmetry:
            raise ValueError(
                f"{project} has lateral boundaries x min = {bcs['x min bc']!r}, "
                f"y min = {bcs['y min bc']!r}, which is not a "
                f"{'symmetric' if use_symmetry else 'full-domain'} build; "
                f"{'drop' if not use_symmetry else 'add'} --no-symmetry to match the project")
        project_mesh = state["FDTD"].get("mesh accuracy")
        if project_mesh is not None and project_mesh != cfg.mesh_accuracy:
            print(f"NOTE: the project was built at mesh accuracy {project_mesh:g}, this command "
                  f"line says {cfg.mesh_accuracy}. The summary records the project's value "
                  "under model_state.")

        freq = np.asarray(fdtd.getdata("ff_z2", "f")).reshape(-1)
        # farfieldexact takes the 1-based INDEX of the frequency point, not Hz.
        findex = int(np.argmin(np.abs(freq - cfg.frequency_project_hz))) + 1
        f_proj = float(freq[findex - 1])

        # Total far field = sum of the max faces minus the min faces. The sign comes
        # from the outward normal; the shipped directivity group subtracts x1/y1/z1.
        total = np.zeros((npoints, 3), dtype=complex)
        recorded = {}
        for name, axis, sign in FACES:
            recorded[name] = bool(int(fdtd.havedata(name)))
            total += sign * face_farfield(fdtd, name, axis, x, y, z, findex, bcs)

        transmitted = np.zeros_like(freq)
        for name, _axis, sign in FACES:
            transmitted = transmitted + face_power(fdtd, name, sign)

        # sourcepower(f): what this dipole would radiate in the bare background.
        # dipolepower(f): what it actually delivers into this structure.
        source_power = np.asarray(fdtd.sourcepower(freq)).reshape(-1)
        dipole_power = np.asarray(fdtd.dipolepower(freq)).reshape(-1)
    finally:
        fdtd.close()

    p_homogeneous = float(source_power[findex - 1])
    p_injected = float(dipole_power[findex - 1])
    # Both are denominators below. A zero, negative or non-finite value would
    # turn every efficiency into a meaningless number that still prints.
    for label, value in (("sourcepower (P_homogeneous)", p_homogeneous),
                         ("dipolepower (P_injected)", p_injected)):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{label} at the projection frequency is {value!r}; it must be a "
                             "positive finite power. Check that the frequency is inside the "
                             "source band and that the run did not diverge.")
    # transmission() is normalized to sourcepower, so the summed box flux times
    # sourcepower is the net power leaving the closed box - the radiated power.
    # This is the product directivity.fsp forms.
    p_rad_box = float(transmitted[findex - 1] * p_homogeneous)
    # P_rad and P_injected agree only when nothing inside the box absorbs.
    # Their ratio is the radiative efficiency; do not use one in place of the other.
    radiative_efficiency = p_rad_box / p_injected
    # Emission enhancement (Purcell factor) = P_injected / P_homogeneous.
    emission_enhancement = dipole_power / source_power

    ex, ey, ez = total[:, 0], total[:, 1], total[:, 2]
    th = np.repeat(theta[None, :], n_phi, axis=0).ravel()
    ph = np.repeat(phi[:, None], n_theta, axis=1).ravel()
    e_theta = ex * np.cos(th) * np.cos(ph) + ey * np.cos(th) * np.sin(ph) - ez * np.sin(th)
    e_phi = -ex * np.sin(ph) + ey * np.cos(ph)

    radiance = (cfg.projection_radius_m ** 2) * (np.abs(e_theta) ** 2 + np.abs(e_phi) ** 2) / (2.0 * ETA0)
    radiance = radiance.reshape(n_phi, n_theta)
    # D = 4 pi U / integral(U sin(theta) dtheta dphi). R and eta0 cancel, so this is
    # independent of the projection radius - a useful self-check.
    metrics = pattern_metrics(radiance, theta, phi, cfg.collection_half_angle_deg)
    directivity = metrics["directivity"]
    # D is normalized by its own integral, so it integrates to 4 pi whatever was
    # projected - that closure says nothing about whether the projection is
    # complete. The independent check is in absolute units: U here is in W/sr
    # (background index 1), so its integral over the sphere is the far-field
    # power in watts and must equal the net flux through the box when the
    # exterior is one homogeneous lossless medium. Absorption INSIDE the box
    # does not break that equality; it lowers both below P_injected. A ratio far
    # from 1 means a missing or mis-signed face, a wrong mirror parity, a box
    # face cutting an index step, or fields that had not decayed.
    # The absolute scale of farfieldexact has not been compared against the box
    # flux in a live session here; treat the first value you see as a
    # calibration and investigate if it is not close to 1.
    p_rad_farfield = float(metrics["p_rad"])
    farfield_over_box = p_rad_farfield / p_rad_box if p_rad_box > 0.0 else float("nan")

    peak_flat = int(np.argmax(directivity))
    peak_phi_index, peak_theta_index = np.unravel_index(peak_flat, directivity.shape)

    out_dir.mkdir(parents=True, exist_ok=True)
    pattern_csv = out_dir / "directivity.csv"
    with pattern_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["phi_deg", "theta_deg", "directivity"])
        for i, phi_value in enumerate(np.rad2deg(phi)):
            for j, theta_value in enumerate(np.rad2deg(theta)):
                writer.writerow([phi_value, theta_value, directivity[i, j]])

    summary = {
        "stage": "analyze",
        "project": str(project).replace("\\", "/"),
        "orientation": orientation,
        # Read back from the project, not taken from the command line.
        "use_symmetry": has_symmetry(bcs),
        "boundary_conditions": bcs,
        "model_state": state,
        "model_fingerprint": fingerprint(state, cfg, orientation),
        "config": asdict(cfg),
        "termination": termination,
        "faces_recorded": recorded,
        "frequency_hz": f_proj,
        "frequencies_hz": freq.tolist(),
        "wavelength_nm": C0 / f_proj / NM,
        # Pattern: directivity D = 4 pi U / P_rad.
        "peak_directivity": float(directivity[peak_phi_index, peak_theta_index]),
        "peak_theta_deg": float(np.rad2deg(theta[peak_theta_index])),
        "peak_phi_deg": float(np.rad2deg(phi[peak_phi_index])),
        "directivity_at_theta0": float(directivity[0, 0]),
        "directivity_cuts": {
            "theta_deg": np.rad2deg(theta).tolist(),
            **{key: directivity[index, :].tolist() for key, index in cut_index.items()},
        },
        # The azimuth each cut was really read at, from the grid itself, and the
        # phi step the grid really has (config.phi_step_deg is the request).
        "directivity_cut_azimuth_deg": {
            key: round(float(np.rad2deg(phi[index])), 9) for key, index in cut_index.items()},
        "phi_step_used_deg": round(phi_step_used_deg, 9),
        # Collection fractions of the far-field pattern. Not directivities.
        "collection_half_angle_deg": cfg.collection_half_angle_deg,
        "upper_hemisphere_fraction": metrics["upper_fraction"],
        "cone_fraction_of_radiated": metrics["cone_of_radiated"],
        "cone_fraction_of_upper": metrics["cone_of_upper"],
        # Powers at the projection frequency.
        "p_rad_box_w": p_rad_box,
        # Integral of the absolute far-field radiant intensity over the sphere,
        # and its ratio to the box flux: the completeness check of the projection.
        "p_rad_farfield_w": p_rad_farfield,
        "farfield_over_box_power": farfield_over_box,
        "p_injected_w": p_injected,
        "p_homogeneous_w": p_homogeneous,
        "radiative_efficiency": radiative_efficiency,
        "extraction_efficiency_cone": metrics["cone_of_radiated"] * radiative_efficiency,
        "emission_enhancement_at_projection": float(emission_enhancement[findex - 1]),
        "emission_enhancement_spectrum": {
            "wavelength_nm": (C0 / freq / NM).tolist(),
            "p_injected_over_p_homogeneous": emission_enhancement.tolist(),
        },
        "pattern_csv": str(pattern_csv).replace("\\", "/"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# Scalars compared between the symmetric and the full-domain run, with the
# relative tolerance each must meet.
COMPARE_METRICS = (
    ("peak_directivity", 0.02),
    ("directivity_at_theta0", 0.02),
    ("upper_hemisphere_fraction", 0.02),
    ("p_rad_box_w", 0.02),
    ("p_injected_w", 0.02),
    ("emission_enhancement_at_projection", 0.02),
)
# A metric that can be a pattern null is compared against a companion scale as
# well as itself: a z dipole has D(theta = 0) = 0, where the two runs differ
# only by numerical noise and a difference relative to that noise means nothing.
COMPARE_SCALE = {"directivity_at_theta0": "peak_directivity"}
# Largest allowed difference between the two directivity cuts, as a fraction of
# the peak directivity.
PATTERN_TOLERANCE = 0.03
# How far the integrated far-field power may sit from the box flux before
# --analyze prints a note. A reporting threshold, not a pass/fail gate.
FARFIELD_BOX_TOLERANCE = 0.05


# Read-backs a summary must carry for a comparison to mean anything. A property
# missing from this list may legitimately read back as None ("index" is inactive
# on an object that uses a database material).
ESSENTIAL_STATE = {
    "FDTD": ("x min", "x max", "y min", "y max", "z min", "z max", "mesh accuracy",
             "simulation time"),
    "pedestal_sio2": ("radius", "z min", "z max", "material"),
    "disk_tio2": ("radius", "z min", "z max", "material"),
    "emitter": ("x", "y", "z", "theta", "phi"),
}
# Scalars that are powers, a power share or a peak directivity: zero or negative
# is not a result.
POSITIVE_METRICS = ("peak_directivity", "upper_hemisphere_fraction", "p_rad_box_w",
                    "p_injected_w", "emission_enhancement_at_projection")
CUT_KEYS = tuple(CUT_AZIMUTH_DEG)


def _finite_vector(values) -> np.ndarray | None:
    """`values` as a 1-D float array, or None if it is not a list of finite numbers."""
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return None
    if array.ndim != 1 or array.size == 0 or not np.all(np.isfinite(array)):
        return None
    return array


def summary_defects(label: str, summary: dict) -> list[str]:
    """What is missing or inconsistent inside ONE summary. Empty when it is usable.

    The summary must show, from values read back out of the project, that the
    run is what it claims to be: the six boundary conditions are exactly the
    ones this script builds for that dipole orientation and symmetry state, the
    emitter points the way the orientation says, the model read-backs are
    present, and the pattern cuts and scalar metrics are complete and finite.

    Recorded metadata is checked against what it summarizes rather than taken
    on trust: the model fingerprint is recomputed from the recorded model
    state, configuration and orientation; the termination status must be one
    of a completed run and agree with the `completed` flag; and each cut must
    be recorded at the azimuth its name states.
    """
    defects = []
    required = ("use_symmetry", "boundary_conditions", "model_fingerprint", "model_state",
                "config", "termination", "frequencies_hz", "frequency_hz", "orientation",
                "directivity_cuts", "directivity_cut_azimuth_deg",
                *(key for key, _ in COMPARE_METRICS))
    absent = [key for key in required if summary.get(key) is None]
    if absent:
        return [f"{label} lacks {', '.join(absent)}; re-run --analyze with this script"]

    orientation = summary["orientation"]
    if orientation not in SYMMETRY_BC:
        return [f"{label} has orientation {orientation!r}; expected one of {sorted(SYMMETRY_BC)}"]

    # The fingerprint is what comparison_blockers() compares between the two
    # runs, so it has to be the fingerprint of THIS summary's recorded model.
    recomputed = summary_fingerprint(summary)
    if recomputed != summary["model_fingerprint"]:
        defects.append(
            f"{label} carries model fingerprint {summary['model_fingerprint']!r}, but its "
            f"recorded model_state, config and orientation give {recomputed!r}; a recorded "
            "value was changed after --analyze wrote the summary, so re-run --analyze")

    termination = termination_defect(label, summary["termination"])
    if termination:
        defects.append(termination)

    # Boundaries: the read-back must equal what boundary_conditions() builds for
    # this orientation and this symmetry state, on all six faces. This catches a
    # "symmetric" summary whose project is really full-domain, and a symmetric
    # run built with the wrong parity for its dipole.
    use_symmetry = bool(summary["use_symmetry"])
    expected = boundary_conditions(orientation, use_symmetry)
    recorded = summary["boundary_conditions"]
    wrong = {key: recorded.get(key) for key in BOUNDARY_KEYS if recorded.get(key) != expected[key]}
    if wrong:
        kind = "symmetric" if use_symmetry else "full-domain"
        defects.append(
            f"{label} is recorded as a {kind} {orientation}-dipole run, but its boundary "
            f"read-back has {wrong} where that build has "
            f"{ {key: expected[key] for key in wrong} }")

    state = summary["model_state"]
    unread = [f"{name}.{prop}" for name, props in ESSENTIAL_STATE.items() for prop in props
              if not isinstance(state.get(name), dict) or state[name].get(prop) is None]
    if unread:
        defects.append(f"{label} has no read-back for {', '.join(unread)}")
    else:
        want = DIPOLE_ORIENTATION[orientation]
        theta_read, phi_read = state["emitter"]["theta"], state["emitter"]["phi"]
        try:
            theta_ok = abs(float(theta_read) - want["theta"]) <= ANGLE_TOLERANCE_DEG
            # phi is undefined for a dipole along z (theta = 0).
            phi_ok = want["theta"] == 0.0 or abs(float(phi_read) - want["phi"]) <= ANGLE_TOLERANCE_DEG
        except (TypeError, ValueError):
            theta_ok = phi_ok = False
        if not (theta_ok and phi_ok):
            defects.append(
                f"{label} is recorded as a {orientation} dipole, but the emitter reads back "
                f"theta = {theta_read!r}, phi = {phi_read!r} (expected theta = {want['theta']:g}, "
                f"phi = {want['phi']:g}); the symmetry parity was chosen for a different dipole")

    frequencies = _finite_vector(summary["frequencies_hz"])
    if frequencies is None:
        defects.append(f"{label} has no usable frequency grid")
    try:
        if not math.isfinite(float(summary["frequency_hz"])):
            raise ValueError
    except (TypeError, ValueError):
        defects.append(f"{label} has no usable projection frequency")

    for key, _tolerance in COMPARE_METRICS:
        try:
            value = float(summary[key])
        except (TypeError, ValueError):
            value = float("nan")
        if not math.isfinite(value):
            defects.append(f"{label} metric {key} is {summary[key]!r}, not a finite number")
        elif key in POSITIVE_METRICS and value <= 0.0:
            defects.append(f"{label} metric {key} is {value:g}; it must be positive")

    cuts = summary["directivity_cuts"]
    theta_cut = _finite_vector(cuts.get("theta_deg")) if isinstance(cuts, dict) else None
    if theta_cut is None or theta_cut.size < 3 or np.any(np.diff(theta_cut) <= 0.0):
        defects.append(f"{label} has no usable theta grid for its directivity cuts")
    else:
        if abs(theta_cut[0]) > ANGLE_TOLERANCE_DEG or abs(theta_cut[-1] - 180.0) > ANGLE_TOLERANCE_DEG:
            defects.append(f"{label} directivity cuts span theta {theta_cut[0]:g}..{theta_cut[-1]:g} "
                           "deg, not the full 0..180")
        for key in CUT_KEYS:
            cut = _finite_vector(cuts.get(key))
            if cut is None:
                defects.append(f"{label} directivity cut {key} is missing or has non-finite samples")
            elif cut.shape != theta_cut.shape:
                defects.append(f"{label} directivity cut {key} has {cut.size} samples for "
                               f"{theta_cut.size} theta values")
            elif np.any(cut < 0.0) or not np.any(cut > 0.0):
                defects.append(f"{label} directivity cut {key} is not a non-negative pattern "
                               "with some power in it")
    # A cut is compared under its name, so the name has to be the azimuth the
    # samples were read at - not the nearest sample of a grid that lacks it.
    azimuths = summary["directivity_cut_azimuth_deg"]
    for key, azimuth in CUT_AZIMUTH_DEG.items():
        try:
            recorded = float(azimuths[key])
        except (KeyError, TypeError, ValueError):
            recorded = float("nan")
        if not abs(recorded - azimuth) <= ANGLE_TOLERANCE_DEG:
            defects.append(f"{label} directivity cut {key} is recorded at phi = {recorded:g} deg, "
                           f"not {azimuth:g} deg")
    return defects


def comparison_blockers(a: dict, b: dict) -> list[str]:
    """Why two summaries are NOT a valid symmetric / full-domain pair. Empty if they are.

    Agreement between two runs says something about the symmetry reduction only
    when one of them does not use it and nothing else differs. Two copies of the
    same symmetric run agree perfectly and validate nothing. Each summary must
    also prove what it is from its own read-backs (summary_defects) - that
    includes being a completed run whose fingerprint is that of the model it
    records; a summary that cannot is insufficient evidence, not a pass.
    """
    blockers = summary_defects("A", a) + summary_defects("B", b)
    if blockers:
        return blockers

    if bool(a["use_symmetry"]) == bool(b["use_symmetry"]):
        state = "symmetric" if a["use_symmetry"] else "full-domain"
        blockers.append(f"both runs are {state}; one must use symmetry and the other --no-symmetry")
    if a["orientation"] != b["orientation"]:
        blockers.append(f"dipole orientation differs ({a['orientation']} vs {b['orientation']})")
    theta_a = np.asarray(a["directivity_cuts"]["theta_deg"], dtype=float)
    theta_b = np.asarray(b["directivity_cuts"]["theta_deg"], dtype=float)
    if theta_a.shape != theta_b.shape or not np.allclose(theta_a, theta_b, rtol=0.0,
                                                        atol=ANGLE_TOLERANCE_DEG):
        blockers.append("the directivity cuts are on different theta grids")
    if a["model_fingerprint"] != b["model_fingerprint"]:
        differing = sorted(
            f"{name}.{prop}"
            for name in set(a.get("model_state", {})) | set(b.get("model_state", {}))
            for prop in set(a.get("model_state", {}).get(name, {})) | set(b.get("model_state", {}).get(name, {}))
            if a.get("model_state", {}).get(name, {}).get(prop) != b.get("model_state", {}).get(name, {}).get(prop)
        ) + sorted(
            f"config.{key}" for key in set(a.get("config", {})) | set(b.get("config", {}))
            if a.get("config", {}).get(key) != b.get("config", {}).get(key)
        )
        blockers.append("the two models differ beyond the lateral boundaries: "
                        + (", ".join(differing) or "fingerprints do not match"))
    fa, fb = np.asarray(a["frequencies_hz"], dtype=float), np.asarray(b["frequencies_hz"], dtype=float)
    if fa.shape != fb.shape or not np.allclose(fa, fb, rtol=1e-9, atol=0.0):
        blockers.append("the monitor frequency grids differ")
    elif not math.isclose(a["frequency_hz"], b["frequency_hz"], rel_tol=1e-9):
        blockers.append("the far field was projected at different frequencies")
    return blockers


def pattern_difference(a: dict, b: dict) -> float:
    """Largest difference between the stored directivity cuts, relative to the peak.

    Returns NaN whenever the cuts cannot be compared sample for sample - a cut
    absent, a non-finite sample, a different length or theta grid. NaN is never
    "within tolerance": compare() treats it as insufficient evidence.
    """
    cuts_a, cuts_b = a.get("directivity_cuts"), b.get("directivity_cuts")
    if not isinstance(cuts_a, dict) or not isinstance(cuts_b, dict):
        return float("nan")
    theta_a, theta_b = _finite_vector(cuts_a.get("theta_deg")), _finite_vector(cuts_b.get("theta_deg"))
    if (theta_a is None or theta_b is None or theta_a.shape != theta_b.shape
            or not np.allclose(theta_a, theta_b, rtol=0.0, atol=ANGLE_TOLERANCE_DEG)):
        return float("nan")
    worst = 0.0
    for key in CUT_KEYS:
        da, db = _finite_vector(cuts_a.get(key)), _finite_vector(cuts_b.get(key))
        if da is None or db is None or da.shape != theta_a.shape or db.shape != theta_a.shape:
            return float("nan")
        peak = max(float(np.max(np.abs(da))), float(np.max(np.abs(db))))
        if not peak > 0.0:
            return float("nan")
        worst = max(worst, float(np.max(np.abs(da - db))) / peak)
    return worst


def compare(path_a: Path, path_b: Path) -> int:
    """Symmetric vs full-domain. This is the check that makes the reduction trustworthy.

    Returns 0 validated, 1 the metrics disagree, 2 the two summaries are not a
    valid symmetric / full-domain pair or do not carry enough evidence to say
    (nothing was validated).
    """
    a = json.loads(path_a.read_text(encoding="utf-8"))
    b = json.loads(path_b.read_text(encoding="utf-8"))
    print(f"A {path_a}  symmetry={a.get('use_symmetry')}  bc={a.get('boundary_conditions')}")
    print(f"B {path_b}  symmetry={b.get('use_symmetry')}  bc={b.get('boundary_conditions')}")

    blockers = comparison_blockers(a, b)
    if blockers:
        print("\nNOT COMPARABLE - nothing was validated:")
        for reason in blockers:
            print(f"  - {reason}")
        return 2

    rows = []
    failures = 0
    for key, tolerance in COMPARE_METRICS:
        va, vb = float(a[key]), float(b[key])
        scale = max(abs(va), abs(vb))
        if key in COMPARE_SCALE:
            companion = COMPARE_SCALE[key]
            scale = max(scale, abs(float(a[companion])), abs(float(b[companion])))
        rel = abs(va - vb) / scale if scale > 0.0 else float("nan")
        if not math.isfinite(rel):
            print(f"\nNOT COMPARABLE - nothing was validated:\n  - metric {key} cannot be "
                  f"compared (A = {va!r}, B = {vb!r})")
            return 2
        ok = rel <= tolerance
        failures += 0 if ok else 1
        rows.append(f"{key:<38}{va:>16.6g}{vb:>16.6g}{rel:>12.3%}  {'ok' if ok else 'MISMATCH'}")
    pattern = pattern_difference(a, b)
    if not math.isfinite(pattern):
        print("\nNOT COMPARABLE - nothing was validated:\n  - the directivity cuts could not "
              "be compared sample for sample")
        return 2
    ok = pattern <= PATTERN_TOLERANCE
    failures += 0 if ok else 1
    rows.append(f"{'directivity cuts, max diff / peak':<38}{'':>16}{'':>16}{pattern:>12.3%}  "
                f"{'ok' if ok else 'MISMATCH'}")
    print(f"{'metric':<38}{'A':>16}{'B':>16}{'rel diff':>12}  verdict")
    for row in rows:
        print(row)

    if failures:
        print("\nThe symmetry reduction does not reproduce the full domain. Check, in order:")
        print("  1. parity - SYMMETRY_BC for this dipole orientation")
        print("  2. that the dipole sits exactly on both symmetry planes (x = y = 0)")
        print("  3. that the geometry is genuinely mirror symmetric about both planes")
        print("  4. that the fields had decayed in both runs (see the note below)")
    else:
        print("\nSymmetry reduction validated at this mesh. Reuse it for sweeps.")
    for label, summary in (("A", a), ("B", b)):
        if summary["termination"].get("status") == 1:
            print(f"note: {label} ended at the simulation time limit, not by auto shutoff. The "
                  "comparison still tests the symmetry, but check the field decay before "
                  "trusting absolute values.")
    return 1 if failures else 0


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--orientation", choices=("x", "y", "z"), default="z",
                        help="dipole moment direction; selects the symmetry parity")
    parser.add_argument("--no-symmetry", action="store_true",
                        help="build the full domain with PML on all four lateral boundaries; "
                             "the reference every symmetric run must reproduce")
    parser.add_argument("--out", default="dipole_farfield_run",
                        help="output directory for the .fsp, summary.json and directivity.csv")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--all", action="store_true", help="build, run and analyze")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--lumapi", help="explicit path to lumapi.py")
    parser.add_argument("--allow-material-fallback", action="store_true",
                        help="if a database material is not installed, substitute a constant "
                             "index instead of stopping; the substitution is recorded")
    parser.add_argument("--cone-half-angle-deg", type=float, default=Config.collection_half_angle_deg,
                        help="half angle about +z for the collection fractions, in (0, 90] "
                             "(30 = NA 0.5 in air)")
    parser.add_argument("--mesh-accuracy", type=int, default=Config.mesh_accuracy,
                        help="integer 1-8 -> {1:6, 2:10, 3:14, 4:18, 5:22, 6:26, 7:30, 8:34} "
                             "cells per wavelength")
    parser.add_argument("--theta-step-deg", type=float, default=Config.theta_step_deg)
    parser.add_argument("--phi-step-deg", type=float, default=Config.phi_step_deg,
                        help="largest azimuth step in degrees. The grid always includes phi = 0, "
                             "90, 180 and 270, where the stored cuts are read, so a step that "
                             "does not divide 90 is reduced to the next one that does "
                             "(40 becomes 30)")
    parser.add_argument("--compare", nargs=2, metavar=("A_JSON", "B_JSON"),
                        help="compare two summary.json files instead of building anything")
    args = parser.parse_args(argv)
    if not 0.0 < args.cone_half_angle_deg <= 90.0:
        # Checked here so a bad angle stops the command before a build or a solve.
        parser.error(f"--cone-half-angle-deg {args.cone_half_angle_deg:g} is outside (0, 90]: "
                     "the cone is about +z inside the upper hemisphere")
    if not (math.isfinite(args.phi_step_deg) and args.phi_step_deg > 0.0):
        parser.error(f"--phi-step-deg {args.phi_step_deg:g} must be a positive number of degrees")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.compare:
        return compare(Path(args.compare[0]), Path(args.compare[1]))

    cfg = Config(
        mesh_accuracy=args.mesh_accuracy,
        theta_step_deg=args.theta_step_deg,
        phi_step_deg=args.phi_step_deg,
        collection_half_angle_deg=args.cone_half_angle_deg,
    )
    use_symmetry = not args.no_symmetry
    out_dir = Path(args.out)
    suffix = "sym" if use_symmetry else "full"
    project = out_dir / f"dipole_{args.orientation}_{suffix}.fsp"

    do_build = args.build or args.all or not (args.run or args.analyze)
    do_run = args.run or args.all
    do_analyze = args.analyze or args.all

    if do_build:
        if project.exists() and not args.overwrite:
            raise FileExistsError(f"{project} exists; pass --overwrite")
        info = build(cfg, args.orientation, use_symmetry, project, args.lumapi,
                     args.allow_material_fallback)
        print(f"built {info['project']}")
        print(f"  boundaries (read back) {info['boundary_conditions']}")
        for name in ("pedestal_sio2", "disk_tio2"):
            print(f"  material {name}: {info['model_state'][name]['material']!r}")
    if do_run:
        run(project, args.lumapi)
        print(f"solved {project}")
    if do_analyze:
        summary = analyze(cfg, project, args.orientation, use_symmetry, out_dir, args.lumapi)
        half = summary["collection_half_angle_deg"]
        print(f"  run ended by            {summary['termination']['meaning']}")
        print(f"  faces recorded          {summary['faces_recorded']}")
        print(f"  peak directivity        {summary['peak_directivity']:.4g} "
              f"at theta {summary['peak_theta_deg']:.1f} deg, phi {summary['peak_phi_deg']:.1f} deg")
        print(f"  upper-hemisphere share  {summary['upper_hemisphere_fraction']:.4f} of P_rad")
        print(f"  {half:g} deg cone share      {summary['cone_fraction_of_radiated']:.4f} of P_rad, "
              f"{summary['cone_fraction_of_upper']:.4f} of P_upper")
        print(f"  P_rad (box)             {summary['p_rad_box_w']:.4g} W")
        ratio = summary["farfield_over_box_power"]
        print(f"  far field / box power   {ratio:.4f} "
              "(integrated far-field power over the box flux; near 1 for a complete projection)")
        if not math.isfinite(ratio) or abs(ratio - 1.0) > FARFIELD_BOX_TOLERANCE:
            print(f"  NOTE: that ratio is more than {FARFIELD_BOX_TOLERANCE:.0%} from 1. The "
                  "directivity is normalized by its own integral\n"
                  "        and still integrates to 4 pi, so it cannot show this. Check that all six "
                  "faces recorded or were\n"
                  "        mirrored with the right parity, that every face sits in the homogeneous "
                  "background, and that\n"
                  "        the fields had decayed, before trusting the pattern.")
        print(f"  P_injected              {summary['p_injected_w']:.4g} W "
              f"(radiative efficiency {summary['radiative_efficiency']:.4f})")
        print(f"  extraction into cone    {summary['extraction_efficiency_cone']:.4f} of P_injected")
        print(f"  emission enhancement    {summary['emission_enhancement_at_projection']:.4g} "
              "(P_injected / P_homogeneous, Purcell factor)")
        print(f"  wrote {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
