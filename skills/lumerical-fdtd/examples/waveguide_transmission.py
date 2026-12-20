#!/usr/bin/env python3
"""Straight SOI strip waveguide: inject the fundamental TE mode, measure transmission.

220 nm silicon core, 500 nm wide, buried in SiO2, 1500-1600 nm. Writes a .fsp
and, with --run, prints T through the guide and R back past the source, so a
broken setup shows up as T + R far from 1 instead of as a plausible number.

    python waveguide_transmission.py --out wg.fsp
    python waveguide_transmission.py --out wg.fsp --run
    python waveguide_transmission.py --out wg450.fsp --width-nm 450 --run
    python waveguide_transmission.py --out wg.fsp --visible        # keep the GUI open

A database material the installation lacks stops the build: a constant index in
its place is a different model. --allow-material-fallback substitutes one
deliberately. Either way the materials and boundary conditions the project
actually has are read back, printed, and written to <out stem>_build.json.

Every property name, enum string and result key below was read back from the
application (Lumerical 2026 R1) with session.getnamed / session.getresult.
Verify any edit, and any other release, the same way:

    python scripts/lum_docs.py props addmode --grep mode
    python scripts/lum_docs.py materials --grep Silicon
    python scripts/lint_lumerical.py examples/waveguide_transmission.py

Properties go in an OrderedDict because add*(properties=...) applies them in
iteration order and several are inactive until an earlier one is set. A plain
dict emits a lumWarning and gives you an arbitrary order.
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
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

BOUNDARY_KEYS = ("x min bc", "x max bc", "y min bc", "y max bc", "z min bc", "z max bc")


@dataclass(frozen=True)
class Config:
    """All lengths carry their unit in the field name; converted at the set() call."""

    # ---- geometry ----
    wg_width_nm: float = 500.0
    wg_thickness_nm: float = 220.0
    # The core runs past the solver walls by this much on each side so it is
    # continuous through the PML. A core that stops inside the solver leaves a
    # facet that reflects, and that reflection lands in the R monitor.
    core_overhang_um: float = 1.0

    # ---- materials ----
    # Exact database strings; check with: lum_docs.py materials --grep <name>.
    # If the installed database lacks one the build stops, unless
    # --allow-material-fallback is given; then the object gets
    # "<Object defined dielectric>" at the index below.
    core_material: str = "Si (Silicon) - Palik"
    core_index_fallback: float = 3.4777
    cladding_material: str = "SiO2 (Glass) - Palik"
    cladding_index_fallback: float = 1.444

    # ---- spectrum ----
    wavelength_start_nm: float = 1500.0
    wavelength_stop_nm: float = 1600.0
    # getglobalmonitor("frequency points") on a fresh project reports 5. Five
    # points across 100 nm is almost never what you want and nothing warns you.
    frequency_points: int = 101

    # ---- solver box ----
    span_x_um: float = 6.0
    span_y_um: float = 3.0
    span_z_um: float = 2.0

    # ---- placement along x, measured inward from the solver walls ----
    source_inset_um: float = 1.2
    through_inset_um: float = 1.2
    reflection_behind_source_um: float = 0.4

    # ---- mode source cross-section ----
    source_y_span_um: float = 2.0
    source_z_span_um: float = 1.4
    mode_selection: str = "fundamental TE mode"

    # ---- mesh override over the core ----
    mesh_dx_nm: float = 20.0
    mesh_dy_nm: float = 20.0
    mesh_dz_nm: float = 20.0
    mesh_pad_y_nm: float = 300.0
    mesh_pad_z_nm: float = 300.0

    # ---- solver ----
    # mesh accuracy is an integer 1-8 mapping to cells per wavelength
    # {1:6, 2:10, 3:14, 4:18, 5:22, 6:26, 7:30, 8:34}. Installed default is 2.
    mesh_accuracy: int = 3
    simulation_time_fs: float = 3000.0
    # The default on 2026 R1 is 1e-5. 1e-4 is too loose for anything
    # with a resonance; 1e-6 costs almost nothing on a straight guide.
    auto_shutoff_min: float = 1e-5
    # A y = 0 anti-symmetric wall halves the run. The TE0 field is Ey-dominant
    # and Ey is NORMAL to that plane; an Anti-Symmetric BC is the one that forces
    # TANGENTIAL E to zero, so it keeps Ey and suppresses the TM-like solutions.
    # Off by default - confirm against a full-domain run before trusting it.
    y_antisymmetric: bool = False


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
    spec.loader.exec_module(module)
    print(f"lumapi: {path}")
    return module


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def require_result(fdtd, obj: str, key: str):
    """getresult(obj, key), but say what the object actually has when key is wrong.

    getresult() with ONE argument returns a newline separated list of every
    result name on that object, so a missing key never has to be guessed at.
    """
    try:
        return fdtd.getresult(obj, key)
    except Exception as exc:
        try:
            listing = fdtd.getresult(obj)
        except Exception:
            listing = ""
        names = [n.strip() for n in str(listing).split("\n") if n.strip()]
        available = ", ".join(repr(n) for n in names) if names else "<none>"
        raise KeyError(
            f"{obj!r} has no result {key!r} ({exc}). Available now: {available}. "
            "An empty list means the object has not been solved yet - run the "
            "simulation, or call updatesourcemode() for a mode source."
        ) from exc


def set_material(fdtd, obj: str, prop: str, database_name: str, fallback_index: float,
                 allow_fallback: bool = False) -> None:
    """Assign a database material; a name the database lacks is an error by default.

    `prop` is "material" on a structure and "background material" on the solver.
    A dispersionless index in place of a database material changes the physics,
    and a typo in a material name looks exactly like a trimmed database from
    here, so the substitution happens only when allow_fallback is set
    (--allow-material-fallback). read_resolved() records what was applied.
    """
    try:
        fdtd.setnamed(obj, prop, database_name)
        return
    except Exception as exc:
        if not allow_fallback:
            raise RuntimeError(
                f"{obj!r} {prop!r} = {database_name!r} was rejected ({exc}). Check the exact "
                "name with 'python scripts/lum_docs.py materials --grep <name>', or pass "
                f"--allow-material-fallback to substitute a constant index n = {fallback_index}."
            ) from exc
        print(f"WARNING: {obj!r} {prop!r} = {database_name!r} rejected ({exc}); "
              f"substituting <Object defined dielectric> at n = {fallback_index}")
    fdtd.setnamed(obj, prop, "<Object defined dielectric>")
    fdtd.setnamed(obj, "index", fallback_index)


def read_resolved(fdtd) -> dict:
    """Materials and boundary conditions as the application reports them.

    This is the record of the model that was built. "index" is readable only on
    an object whose material is "<Object defined dielectric>".
    """
    def read(obj: str, prop: str):
        try:
            value = fdtd.getnamed(obj, prop)
        except Exception:
            return None  # inactive in this state
        return value.strip() if isinstance(value, str) else float(np.asarray(value).reshape(-1)[0])

    return {
        "background": {"material": read("FDTD", "background material"), "index": read("FDTD", "index")},
        "waveguide_core": {"material": read("waveguide_core", "material"),
                           "index": read("waveguide_core", "index")},
        "boundary_conditions": {key: read("FDTD", key) for key in BOUNDARY_KEYS},
    }


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------

def layout(fdtd, cfg: Config, allow_material_fallback: bool = False) -> None:
    fdtd.switchtolayout()
    fdtd.deleteall()

    span_x = cfg.span_x_um * UM
    span_y = cfg.span_y_um * UM
    span_z = cfg.span_z_um * UM
    x_min = -span_x / 2.0
    x_max = span_x / 2.0
    core_x_min = x_min - cfg.core_overhang_um * UM
    core_x_max = x_max + cfg.core_overhang_um * UM

    source_x = x_min + cfg.source_inset_um * UM
    through_x = x_max - cfg.through_inset_um * UM
    reflection_x = source_x - cfg.reflection_behind_source_um * UM

    # Set the global spectrum BEFORE the source exists. A mode source is created
    # with "override global source settings" = 1 and its own 400-700 nm band,
    # and calling setglobalsource afterwards does not touch it. Monitors are
    # different: they keep "override global monitor settings" = 0, and
    # setglobalmonitor reaches them whether they already exist or not.
    fdtd.setglobalsource("set wavelength", 1)
    fdtd.setglobalsource("wavelength start", cfg.wavelength_start_nm * NM)
    fdtd.setglobalsource("wavelength stop", cfg.wavelength_stop_nm * NM)
    fdtd.setglobalmonitor("use source limits", 1)
    fdtd.setglobalmonitor("use wavelength spacing", 1)
    fdtd.setglobalmonitor("frequency points", cfg.frequency_points)

    # ---- solver -----------------------------------------------------------
    # The solver object cannot be renamed - its "name" property is inactive.
    # Address it as "FDTD" everywhere.
    fdtd.addfdtd(properties=OrderedDict([
        ("dimension", "3D"),
        ("x", 0.0),
        ("x span", span_x),
        ("y", 0.0),
        ("y span", span_y),
        ("z", 0.0),
        ("z span", span_z),
        ("mesh accuracy", cfg.mesh_accuracy),
        ("simulation time", cfg.simulation_time_fs * FS),
        ("x min bc", "PML"),
        ("x max bc", "PML"),
        ("y min bc", "Anti-Symmetric" if cfg.y_antisymmetric else "PML"),
        ("y max bc", "PML"),
        ("z min bc", "PML"),
        ("z max bc", "PML"),
        ("use auto shutoff", 1),
        ("auto shutoff min", cfg.auto_shutoff_min),
    ]))
    set_material(fdtd, "FDTD", "background material",
                 cfg.cladding_material, cfg.cladding_index_fallback, allow_material_fallback)

    # ---- core -------------------------------------------------------------
    fdtd.addrect(properties=OrderedDict([
        ("name", "waveguide_core"),
        ("x min", core_x_min),
        ("x max", core_x_max),
        ("y", 0.0),
        ("y span", cfg.wg_width_nm * NM),
        ("z", 0.0),
        ("z span", cfg.wg_thickness_nm * NM),
        # "mesh order" is inactive until this flag is on, and the mapping is
        # applied in iteration order, so the flag has to come first or the build
        # dies with "In 'addrect', 'mesh order' property is inactive".
        ("override mesh order from material database", 1),
        ("mesh order", 2),
    ]))
    set_material(fdtd, "waveguide_core", "material",
                 cfg.core_material, cfg.core_index_fallback, allow_material_fallback)

    # ---- mesh override ----------------------------------------------------
    # x runs the full core INCLUDING the overhang into the PML. A mesh step that
    # changes partway along the guide is a scatterer, and its reflection is
    # indistinguishable from a real device reflection in the R monitor.
    # The y/z padding puts the fine mesh over the evanescent tail, not just the
    # core; meshing only the core leaves the tail on the graded background mesh
    # and biases neff. Widen mesh_pad_* until T stops moving.
    # Choose dz so that wg_thickness_nm / mesh_dz_nm is an integer (220/20 = 11),
    # otherwise the film's two interfaces sit inside Yee cells and the effective
    # thickness depends on where the mesh happens to land.
    fdtd.addmesh(properties=OrderedDict([
        ("name", "mesh_waveguide"),
        ("x min", core_x_min),
        ("x max", core_x_max),
        ("y", 0.0),
        ("y span", cfg.wg_width_nm * NM + 2.0 * cfg.mesh_pad_y_nm * NM),
        ("z", 0.0),
        ("z span", cfg.wg_thickness_nm * NM + 2.0 * cfg.mesh_pad_z_nm * NM),
        ("override x mesh", 1),
        ("dx", cfg.mesh_dx_nm * NM),
        ("override y mesh", 1),
        ("dy", cfg.mesh_dy_nm * NM),
        ("override z mesh", 1),
        ("dz", cfg.mesh_dz_nm * NM),
    ]))

    # ---- mode source ------------------------------------------------------
    # "injection axis" goes first: it decides which spans are transverse, and
    # "direction" reads Forward/Backward relative to it.
    # "override global source settings" = 0 hands the band back to the global
    # spectrum set above, so a sweep that edits Config cannot leave the source
    # on a stale band.
    fdtd.addmode(properties=OrderedDict([
        ("name", "source"),
        ("injection axis", "x-axis"),
        ("direction", "Forward"),
        ("x", source_x),
        ("y", 0.0),
        ("y span", cfg.source_y_span_um * UM),
        ("z", 0.0),
        ("z span", cfg.source_z_span_um * UM),
        ("override global source settings", 0),
        ("mode selection", cfg.mode_selection),
    ]))
    # Solve the mode now: neff becomes available before the FDTD run, so a wrong
    # cross-section fails here in seconds instead of after the solve.
    fdtd.updatesourcemode()

    # ---- through monitor --------------------------------------------------
    # Transverse spans equal the solver spans so the monitor catches every
    # guided and radiated watt in the cross-section. "record data in pml" is 0
    # by default, so the cells inside the PML are dropped automatically.
    # It sits through_inset_um in from x max: inside the PML taper the field is
    # already being absorbed, and a monitor placed there under-reads T.
    fdtd.addpower(properties=OrderedDict([
        ("name", "through"),
        ("monitor type", "2D X-normal"),
        ("x", through_x),
        ("y", 0.0),
        ("y span", span_y),
        ("z", 0.0),
        ("z span", span_z),
    ]))

    # ---- reflection monitor -----------------------------------------------
    # BEHIND the source, not in front of it. A mode source injects in one
    # direction only, so upstream of it there is nothing but the returning wave
    # and no incident field has to be subtracted. In front of the source it
    # would record incident + reflected and report a T-like number near 1.
    # Power crosses it in -x, so transmission() returns a NEGATIVE value and
    # R = -transmission("reflection").
    fdtd.addpower(properties=OrderedDict([
        ("name", "reflection"),
        ("monitor type", "2D X-normal"),
        ("x", reflection_x),
        ("y", 0.0),
        ("y span", span_y),
        ("z", 0.0),
        ("z span", span_z),
    ]))

    # ---- index monitor ----------------------------------------------------
    # Cross-section at the source plane with the source's own spans: this is
    # exactly what the mode solver sees. When neff or the mode profile looks
    # wrong, this says whether the core is the size you think it is and whether
    # the mesh override actually covers it.
    fdtd.addindex(properties=OrderedDict([
        ("name", "index_at_source"),
        ("monitor type", "2D X-normal"),
        ("x", source_x),
        ("y", 0.0),
        ("y span", cfg.source_y_span_um * UM),
        ("z", 0.0),
        ("z span", cfg.source_z_span_um * UM),
    ]))


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def report_source_mode(fdtd) -> None:
    neff = np.atleast_1d(np.squeeze(require_result(fdtd, "source", "neff")["neff"]))
    te = require_result(fdtd, "source", "TE polarization fraction")
    te = np.atleast_1d(np.squeeze(te["TE polarization fraction"]))
    print(f"source mode: neff = {neff[0].real:.4f}, "
          f"TE polarization fraction = {float(te[0]):.3f}")


def report_transmission(fdtd) -> None:
    through = require_result(fdtd, "through", "T")
    wavelength_nm = np.atleast_1d(np.squeeze(np.asarray(through["lambda"]))) / NM
    t = np.atleast_1d(np.squeeze(np.asarray(through["T"]))).real
    r = -np.atleast_1d(
        np.squeeze(np.asarray(require_result(fdtd, "reflection", "T")["T"]))).real

    print(f"{'lambda (nm)':>12} {'T':>9} {'R':>10} {'1-T-R':>10}")
    for i in (0, len(t) // 2, len(t) - 1):
        print(f"{wavelength_nm[i]:12.1f} {t[i]:9.5f} {r[i]:10.2e} "
              f"{1.0 - t[i] - r[i]:10.2e}")
    print(f"T over band: min {t.min():.5f}  max {t.max():.5f}")
    if t.max() > 1.02:
        print("T > 1: the source had not finished injecting when auto shutoff "
              "fired, or a monitor overlaps the source plane. Check the "
              "'Completed N iterations' line in the _p0.log.")


# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------

def build(cfg: Config, path: Path, *, visible: bool = False, run: bool = False,
          lumapi_path: str | None = None, allow_material_fallback: bool = False) -> None:
    lumapi = load_lumapi(lumapi_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with lumapi.FDTD(hide=not visible) as fdtd:
        print(f"FDTD {fdtd.version()}")
        layout(fdtd, cfg, allow_material_fallback)
        resolved = read_resolved(fdtd)
        print(f"background:     {resolved['background']}")
        print(f"waveguide_core: {resolved['waveguide_core']}")
        print(f"boundaries:     {resolved['boundary_conditions']}")
        report_source_mode(fdtd)
        fdtd.save(str(path))
        print(f"saved {path}")
        record = path.with_name(path.stem + "_build.json")
        record.write_text(json.dumps({"project": path.as_posix(), "resolved": resolved,
                                      "config": asdict(cfg)}, indent=2), encoding="utf-8")
        print(f"wrote {record.name} (materials and boundaries read back from the project)")
        if not run:
            print("not solved. Add --run, or solve headless with:")
            print(f'  fdtd-engine.exe -t 1 "{path}"')
            print('  then grep "Simulation completed successfully" in '
                  f'{path.with_name(path.stem + "_p0.log").name}')
            return
        fdtd.run()
        report_transmission(fdtd)
        fdtd.save(str(path))


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="waveguide_transmission.fsp",
                        help="output .fsp path")
    parser.add_argument("--visible", action="store_true",
                        help="show the Lumerical GUI instead of running hidden")
    parser.add_argument("--run", action="store_true",
                        help="solve in this session and print T and R")
    parser.add_argument("--width-nm", type=float, default=None,
                        help="override the core width")
    parser.add_argument("--mesh-accuracy", type=int, default=None, choices=range(1, 9),
                        help="1-8; 1:6 to 8:34 cells per wavelength")
    parser.add_argument("--lumapi", default=None, help="explicit path to lumapi.py")
    parser.add_argument("--allow-material-fallback", action="store_true",
                        help="if a database material is not installed, substitute a constant "
                             "index instead of stopping; the substitution is recorded")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    overrides = {}
    if args.width_nm is not None:
        overrides["wg_width_nm"] = args.width_nm
    if args.mesh_accuracy is not None:
        overrides["mesh_accuracy"] = args.mesh_accuracy
    build(Config(**overrides), Path(args.out).resolve(),
          visible=args.visible, run=args.run, lumapi_path=args.lumapi,
          allow_material_fallback=args.allow_material_fallback)
    return 0


if __name__ == "__main__":
    sys.exit(main())
