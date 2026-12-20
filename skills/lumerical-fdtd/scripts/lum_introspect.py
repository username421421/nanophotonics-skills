#!/usr/bin/env python3
"""Introspect the INSTALLED Lumerical to generate an exact property dictionary.

Ground truth beats documentation: `session.getnamed(name)` returns the newline
separated list of every property an object actually has in the installed
version, and `session.getmaterial()` returns every material name. This script
opens one hidden session, creates each object type once in a scratch project,
records what the application reports, and writes the result under
`references/generated/`. The files name the version, release and build they
were generated from; the linter and `lum_docs.py` compare that build with the
installation in use and say so when it differs, which is the cue to run this
script again.

Usage:
    python scripts/lum_introspect.py                 # write references/generated/
    python scripts/lum_introspect.py --product MODE
    python scripts/lum_introspect.py --out-dir /tmp/probe --no-markdown
    python scripts/lum_introspect.py --install "<install root>"

lumapi.py and the object library both come from ONE resolved installation:
--install or --lumapi if given, else LUMERICAL_HOME, else automatic discovery.
An invalid selection is an error, never a fallback.

Run time is dominated by session startup (~30-60 s). It performs no solve and
holds a GUI license only while it runs. Exit codes: 0 written, 2 could not run.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import importlib.util
import json
import sys
from pathlib import Path

# -I, -P and PYTHONSAFEPATH drop the script directory from sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lumerical_install import InstallError, release_label, resolve_install  # noqa: E402

# (command, category) - order matters: the solver comes first, because sources,
# monitors and ports need a solver region to exist before they can be added.
FDTD_OBJECTS: list[tuple[str, str]] = [
    ("addfdtd", "solver"),
    ("addmesh", "mesh"),
    # structures
    ("addrect", "structure"),
    ("addcircle", "structure"),
    ("addring", "structure"),
    ("addpoly", "structure"),
    ("addpyramid", "structure"),
    ("addsphere", "structure"),
    ("addwaveguide", "structure"),
    ("addcustom", "structure"),
    ("addsurface", "structure"),
    ("addplanarsolid", "structure"),
    ("addtriangle", "structure"),
    ("add2drect", "structure"),
    ("add2dpoly", "structure"),
    ("addimport", "structure"),
    ("addlayerbuilder", "structure"),
    # groups
    ("addgroup", "group"),
    ("addstructuregroup", "group"),
    ("addanalysisgroup", "group"),
    # sources
    ("addplane", "source"),
    ("addgaussian", "source"),
    ("adddipole", "source"),
    ("addtfsf", "source"),
    ("addmode", "source"),
    ("addimportedsource", "source"),
    ("addport", "source"),
    # monitors
    ("addpower", "monitor"),
    ("addprofile", "monitor"),
    ("adddftmonitor", "monitor"),
    ("addindex", "monitor"),
    ("addtime", "monitor"),
    ("addmovie", "monitor"),
    ("addmodeexpansion", "monitor"),
]

MODE_OBJECTS: list[tuple[str, str]] = [
    ("addvarfdtd", "solver"),
    ("addfde", "solver"),
    ("addeme", "solver"),
    ("addmesh", "mesh"),
    ("addrect", "structure"),
    ("addcircle", "structure"),
    ("addwaveguide", "structure"),
    ("addmode", "source"),
    ("adddipole", "source"),
    ("addpower", "monitor"),
    ("addprofile", "monitor"),
    ("addtime", "monitor"),
    ("addmodeexpansion", "monitor"),
    ("addemeport", "port"),
]

PRODUCT_OBJECTS = {"FDTD": FDTD_OBJECTS, "MODE": MODE_OBJECTS}

# Sweep and optimization items do not live in the object tree, so getnamed
# cannot see them. `addsweep(type)` creates one and `getsweep(name)` with a
# single argument lists its properties. The names below are the defaults the
# application assigns. type: 0 sweep, 1 optimization, 2 yield, 3 S-parameter
# matrix sweep (FDTD only).
SWEEP_ITEMS = [
    (0, "sweep", ["sweep"]),
    (1, "optimization", ["optimization"]),
    (2, "yield", ["yield", "Monte Carlo", "montecarlo"]),
    (3, "s-parameter sweep", ["s-parameter sweep", "S-parameter sweep", "sparam sweep"]),
]

# Objects that cannot simply be renamed and then looked up by that name.
#   fixed  - the object's `name` property is inactive, so address it as this.
#   prefix - the object is created inside a group, so `getnamed` needs the path.
SPECIAL_LOOKUP = {
    "addfdtd": {"fixed": "FDTD"},
    "addvarfdtd": {"fixed": "varFDTD"},
    "addfde": {"fixed": "FDE"},
    "addeme": {"fixed": "EME"},
    "addport": {"prefix": "FDTD::ports::"},
    "addemeport": {"prefix": "EME::Ports::"},
}


def die(msg: str):
    print("error: " + msg, file=sys.stderr)
    raise SystemExit(2)


def load_lumapi(path):
    spec = importlib.util.spec_from_file_location("lumapi", str(path))
    if spec is None or spec.loader is None:
        die("cannot load lumapi from " + str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules["lumapi"] = module
    spec.loader.exec_module(module)
    return module


def split_listing(value):
    """getnamed/getresult/getmaterial each return one newline separated string."""
    if not isinstance(value, str):
        return []
    return [line.strip() for line in value.split("\n") if line.strip()]


def try_call(fn, *args):
    try:
        return fn(*args)
    except Exception:
        return ""


# Defaults are worth recording only where published documentation is known to
# disagree with the application, or where the value gates behavior people get
# wrong. Reading every property on every object is ~1600 round trips and takes
# tens of minutes for almost no extra signal, so this list is deliberately short.
DEFAULT_PROPERTIES = (
    # solver: convergence and divergence controls
    "auto shutoff min", "auto shutoff max", "use auto shutoff", "use early shutoff",
    "use divergence checking", "simulation time", "dt stability factor",
    # solver: discretization
    "mesh accuracy", "mesh refinement", "min mesh step", "pml layers", "pml profile",
    "dimension", "background material", "index",
    # monitors: sampling and normalization
    "override global monitor settings", "use source limits", "frequency points",
    "apodization", "spatial interpolation", "output power", "record data in pml",
    "down sample X", "down sample time",
    # sources
    "override global source settings", "mode selection", "injection axis", "direction",
    "record local field", "multifrequency beam calculation", "frequency dependent profile",
    # mesh override gating
    "override x mesh", "dx", "set maximum mesh step", "based on a structure",
    # geometry
    "mesh order", "override mesh order from material database", "use relative coordinates",
)


def read_defaults(session, lookup, properties):
    """Record as-created values for the properties in DEFAULT_PROPERTIES.

    Only scalars and short strings are kept: a vertex list or a mesh vector is
    large, project-specific, and useless as a documented default. Reading a
    property can raise when it is inactive in the object's current state, which
    is itself information - those are simply omitted.
    """
    defaults = {}
    wanted = [p for p in properties if p in DEFAULT_PROPERTIES]
    for prop in wanted:
        try:
            value = session.getnamed(lookup, prop)
        except Exception:
            continue  # inactive in this state
        if isinstance(value, (int, float, bool)):
            defaults[prop] = value
        elif isinstance(value, str) and len(value) <= 80:
            defaults[prop] = value
        # anything else (matrices, cell arrays) is deliberately not recorded
    return defaults


def probe(session, objects):
    """Create each object type once and record what the application reports."""
    out = {}
    for index, (command, category) in enumerate(objects):
        probe_name = "probe_%03d" % index
        entry = {"command": command, "category": category}
        try:
            getattr(session, command)()
        except Exception as exc:  # command absent in this product or version
            entry["error"] = "%s: %s" % (type(exc).__name__, exc)
            out[command] = entry
            print("  skip %s: %s" % (command, exc), file=sys.stderr)
            continue
        special = SPECIAL_LOOKUP.get(command, {})
        try:
            if special.get("fixed"):
                lookup = special["fixed"]  # `name` is inactive on this object
            else:
                session.set("name", probe_name)
                lookup = special.get("prefix", "") + probe_name
            entry["lookup"] = lookup
            entry["type"] = str(try_call(session.get, "type") or "")
            entry["properties"] = split_listing(session.getnamed(lookup))
            entry["results"] = split_listing(try_call(session.getresult, lookup))
            entry["defaults"] = read_defaults(session, lookup, entry["properties"])
        except Exception as exc:
            entry["error"] = "%s: %s" % (type(exc).__name__, exc)
        out[command] = entry
        print("  %-22s %4d properties" % (command, len(entry.get("properties", []))), file=sys.stderr)
    return out


def probe_sweeps(session):
    """Sweep items answer to getsweep(name), not getnamed(name)."""
    out = {}
    for sweep_type, label, candidates in SWEEP_ITEMS:
        entry = {"command": "addsweep(%d)" % sweep_type, "category": "sweep"}
        try:
            session.addsweep(sweep_type)
        except Exception as exc:
            entry["error"] = "%s: %s" % (type(exc).__name__, exc)
            out[label] = entry
            print("  skip addsweep(%d): %s" % (sweep_type, exc), file=sys.stderr)
            continue
        for name in candidates:
            props = split_listing(try_call(session.getsweep, name))
            if props:
                entry["lookup"] = name
                entry["properties"] = props
                break
        if not entry.get("properties"):
            entry["error"] = "created, but none of %r resolved via getsweep" % (candidates,)
        out[label] = entry
        print("  %-22s %4d properties" % ("addsweep(%d)" % sweep_type,
                                          len(entry.get("properties", []))), file=sys.stderr)
    return out


def probe_library_analysis(session, library_dir):
    """Record the user-defined input properties of every shipped analysis group.

    These properties belong to the group's own setup/analysis script, so they
    appear on no built-in object type. Without them a linter cannot tell a real
    analysis-group input from a typo. `addobject` is the only way to see them.
    """
    catalog = library_dir / "catalog.xml" if library_dir else None
    if not catalog or not catalog.is_file():
        print("  (no object library found; skipping analysis groups)", file=sys.stderr)
        return {}
    import xml.etree.ElementTree as ET
    out = {}
    ids = [n.findtext("id", "") for n in ET.parse(catalog).getroot().findall("simObject")
           if n.findtext("type", "") == "Analysis"]
    for script_id in ids:
        entry = {"command": "addobject(%r)" % script_id, "category": "library analysis"}
        try:
            session.newproject()
            session.deleteall()
            session.addobject(script_id)
            # The created object is not always named after the script_ID:
            # addobject("pabs") creates "Pabs". Ask the tree.
            session.eval("groupscope('::model'); selectall(); lumi_nm = get('name', 1);")
            name = str(session.getv("lumi_nm"))
            entry["lookup"] = name
            entry["object_name"] = name
            entry["properties"] = split_listing(session.getnamed(name))
        except Exception as exc:
            entry["error"] = "%s: %s" % (type(exc).__name__, exc)
        out["library:" + script_id] = entry
        print("  %-26s %4d properties%s" % (script_id, len(entry.get("properties", [])),
              "" if "error" not in entry else "  " + entry["error"]), file=sys.stderr)
    return out


def find_library_dir(install):
    """<install>/Resources/fdtd-library of the resolved installation, or None."""
    candidate = install.optional("library")
    return candidate if candidate is not None and candidate.is_dir() else None


def origin_lines(meta):
    """Header lines saying which installation a generated file describes."""
    release = release_label(meta)
    return [
        "Generated on %s from `%s` version `%s`%s." % (
            meta["generated"], meta["product"], meta["version"],
            " (%s)" % release if release else ""),
        "These names belong to that installation. For any other release or build,",
        "regenerate with `python scripts/lum_introspect.py`.",
    ]


def write_markdown(data, path):
    meta = data["meta"]
    lines = [
        "# Generated property dictionary",
        "",
        *origin_lines(meta),
        "",
        "Property names are exactly as the application reported them, including",
        "spaces and capitalisation. A name containing a dot is a nested property:",
        "set it with the full dotted string.",
        "",
    ]
    by_category = {}
    for command, entry in data["objects"].items():
        by_category.setdefault(entry.get("category", "other"), []).append(command)

    for category in sorted(by_category):
        lines.append("## " + category.title())
        lines.append("")
        for command in by_category[category]:
            entry = data["objects"][command]
            props = entry.get("properties", [])
            if not props:
                lines.append("### `%s` - unavailable" % command)
                lines.append("")
                lines.append(entry.get("error", "no properties reported"))
                lines.append("")
                continue
            lines.append("### `%s` - type `%s` (%d properties)" % (command, entry.get("type") or "?", len(props)))
            lines.append("")
            defaults = entry.get("defaults") or {}
            lines.append("```text")
            for prop in props:
                if prop in defaults:
                    lines.append("%-46s = %r" % (prop, defaults[prop]))
                else:
                    lines.append(prop)
            lines.append("```")
            lines.append("")
            if defaults:
                lines.append("Values shown are as-created defaults. A property with no value "
                             "was inactive in the object's default state.")
                lines.append("")
            if entry.get("results"):
                lines.append("Results available before running:")
                lines.append("")
                lines.append("```text")
                lines.extend(entry["results"])
                lines.append("```")
                lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_materials(materials, path, meta):
    lines = [
        "# Material database names",
        "",
        *origin_lines(meta),
        "",
        "%d materials. Pass these strings verbatim to the `material` property." % len(materials),
        "",
        "```text",
    ]
    lines.extend(materials)
    lines.append("```")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--product", default="FDTD", choices=sorted(PRODUCT_OBJECTS))
    parser.add_argument("--install", metavar="ROOT",
                        help="Lumerical install root (the directory containing api/python)")
    parser.add_argument("--lumapi", help="explicit path to lumapi.py")
    parser.add_argument("--out-dir", help="output directory (default: references/generated)")
    parser.add_argument("--no-markdown", action="store_true", help="write JSON only")
    args = parser.parse_args()

    skill_root = Path(__file__).resolve().parents[1]
    out_dir = Path(args.out_dir) if args.out_dir else skill_root / "references" / "generated"
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        install = resolve_install(install=args.install, lumapi=args.lumapi)
        lumapi_path = install.lumapi
    except InstallError as error:
        die(str(error))
    print("install: " + install.describe(), file=sys.stderr)
    print("lumapi: " + str(lumapi_path), file=sys.stderr)
    lumapi = load_lumapi(lumapi_path)

    session_cls = getattr(lumapi, args.product)
    with session_cls(hide=True) as session:
        version = str(try_call(session.version) or "unknown").strip()
        print("version: " + version, file=sys.stderr)
        session.newproject()
        session.deleteall()
        objects = probe(session, PRODUCT_OBJECTS[args.product])
        sweeps = probe_sweeps(session)
        library = probe_library_analysis(session, find_library_dir(install))
        materials = split_listing(try_call(session.getmaterial))

    # No path goes into the files: they describe an application build, not a machine.
    meta = {
        "product": args.product,
        "version": version,
        **install.release,
        "generated": _dt.datetime.now().strftime("%Y-%m-%d"),
    }
    objects.update(sweeps)
    objects.update(library)
    data = {"meta": meta, "objects": objects, "materials": materials}

    json_path = out_dir / (args.product.lower() + "-objects.json")
    json_path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    print("wrote " + str(json_path), file=sys.stderr)

    if not args.no_markdown:
        md_path = out_dir / (args.product.lower() + "-properties.md")
        write_markdown(data, md_path)
        print("wrote " + str(md_path), file=sys.stderr)
        if materials:
            mat_path = out_dir / (args.product.lower() + "-materials.md")
            write_materials(materials, mat_path, meta)
            print("wrote " + str(mat_path), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
