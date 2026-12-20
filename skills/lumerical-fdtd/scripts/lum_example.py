#!/usr/bin/env python3
"""Find the shipped Lumerical example that matches the workload, and read its physics.

Lumerical ships a library of worked objects - analysis groups and parametric
structures - in `<install>/Resources/fdtd-library/`, indexed by `catalog.xml`
with a category, description and tags for each. This helper reads that
catalogue in place, so it always describes the installed release.

Three levels of detail:

    search   which examples relate to this workload          (catalog only, no session)
    show     what one example is, and where its .fsp lives   (catalog only, no session)
    inspect  its actual objects and the script that does     (opens a hidden session)
             the physics

Usage:
    python scripts/lum_example.py search "absorbed power"
    python scripts/lum_example.py search resonator --type Analysis
    python scripts/lum_example.py categories
    python scripts/lum_example.py show Qanalysis
    python scripts/lum_example.py inspect Qanalysis
    python scripts/lum_example.py inspect ring_resonator --script-only

`inspect` is the one that teaches physics: analysis groups expose a
`setup script` (what monitors it builds) and an `analysis script` (the maths it
runs); structure groups expose a `script` (the parametric geometry).

The catalogue and lumapi.py both come from ONE resolved installation: --install
(or --lumapi for inspect) if given, else LUMERICAL_HOME, else automatic
discovery. An invalid selection is an error, never a fallback.

Exit codes: 0 ok, 1 nothing matched, 2 could not run.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# -I, -P and PYTHONSAFEPATH drop the script directory from sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lumerical_install import InstallError, resolve_install  # noqa: E402


# Script properties that hold the physics, in the order worth reading.
SCRIPT_PROPERTIES = ("setup script", "analysis script", "script")


def out(text=""):
    sys.stdout.buffer.write((text + "\n").encode(sys.stdout.encoding or "utf-8", errors="replace"))


def die(msg):
    print("error: " + msg, file=sys.stderr)
    raise SystemExit(2)


def resolve(args):
    """The one installation this invocation uses, or exit on an invalid selection."""
    try:
        return resolve_install(install=args.install, lumapi=getattr(args, "lumapi", None))
    except InstallError as error:
        die(str(error))


def find_library(install):
    """The object library of the resolved installation."""
    try:
        candidate = install.library
    except InstallError as error:
        die(str(error))
    if not (candidate / "catalog.xml").is_file():
        die(f"object library at {candidate} has no catalog.xml")
    return candidate


def load_catalog(install):
    root_dir = find_library(install)
    entries = []
    for node in ET.parse(root_dir / "catalog.xml").getroot().findall("simObject"):
        long_desc = re.sub(r"<[^>]+>", " ", node.findtext("longDescription", "") or "")
        entries.append({
            "id": node.findtext("id", ""),
            "category": node.findtext("categoryName", ""),
            "type": node.findtext("type", ""),
            "short": node.findtext("shortDescription", ""),
            "long": re.sub(r"\s+", " ", long_desc).strip(),
            "tags": node.findtext("tags", "") or "",
            "fsp": str(root_dir / (node.findtext("projectFileUrl", "") or "")),
        })
    return entries, root_dir


def cmd_categories(args):
    entries, root_dir = load_catalog(resolve(args))
    out("object library: %s" % root_dir)
    out("%d objects: %d analysis groups, %d structures"
        % (len(entries),
           sum(1 for e in entries if e["type"] == "Analysis"),
           sum(1 for e in entries if e["type"] != "Analysis")))
    out("")
    groups = {}
    for e in entries:
        groups.setdefault(e["category"], []).append(e)
    for category in sorted(groups, key=lambda c: (-len(groups[c]), c)):
        items = sorted(groups[category], key=lambda e: e["id"])
        out("## %s  (%d)" % (category, len(items)))
        for e in items:
            out("   %-26s %-9s %s" % (e["id"], e["type"], e["short"]))
        out("")
    return 0


def cmd_search(args):
    entries, root_dir = load_catalog(resolve(args))
    needle = args.query.lower()
    words = [w for w in re.findall(r"[a-z0-9]+", needle) if len(w) > 2]

    scored = []
    for e in entries:
        if args.type and e["type"].lower() != args.type.lower():
            continue
        hay = " ".join((e["id"], e["category"], e["short"], e["tags"], e["long"])).lower()
        score = 0
        if needle in hay:
            score += 10
        score += sum(3 for w in words if w in e["id"].lower())
        score += sum(2 for w in words if w in (e["short"] + " " + e["tags"]).lower())
        score += sum(1 for w in words if w in hay)
        if score:
            scored.append((score, e))
    if not scored:
        out("nothing in the object library matches %r (library: %s)" % (args.query, root_dir))
        out("try: python scripts/lum_example.py categories")
        return 1
    scored.sort(key=lambda t: (-t[0], t[1]["id"]))
    out("%d shipped example(s) related to %r  (library: %s)" % (len(scored), args.query, root_dir))
    out("")
    for score, e in scored[: args.limit]:
        out("  %-26s %-9s %-30s %s" % (e["id"], e["type"], e["category"], e["short"]))
    if len(scored) > args.limit:
        out("  ... %d more (raise --limit)" % (len(scored) - args.limit))
    out("")
    out("read one with:  python scripts/lum_example.py inspect %s" % scored[0][1]["id"])
    return 0


def cmd_show(args):
    entries, _ = load_catalog(resolve(args))
    match = next((e for e in entries if e["id"].lower() == args.script_id.lower()), None)
    if match is None:
        close = [e["id"] for e in entries if args.script_id.lower() in e["id"].lower()]
        out("no library object %r. Close: %s" % (args.script_id, ", ".join(close[:10]) or "(none)"))
        return 1
    out("# %s" % match["id"])
    out("type:      %s" % match["type"])
    out("category:  %s" % match["category"])
    out("summary:   %s" % match["short"])
    if match["tags"]:
        out("tags:      %s" % match["tags"])
    out("project:   %s" % match["fsp"])
    if match["long"]:
        out("")
        out(match["long"][: args.max_chars])
        if len(match["long"]) > args.max_chars:
            out("... (%d more characters)" % (len(match["long"]) - args.max_chars))
    out("")
    out("add it to a project with:  fdtd.addobject(%r)" % match["id"])
    out("read its physics with:     python scripts/lum_example.py inspect %s" % match["id"])
    return 0


def load_lumapi(install):
    """lumapi.py of the SAME installation the catalogue was read from."""
    try:
        candidate = install.lumapi
    except InstallError as error:
        die(str(error))
    spec = importlib.util.spec_from_file_location("lumapi", str(candidate))
    if spec is None or spec.loader is None:
        die("cannot load lumapi from " + str(candidate))
    module = importlib.util.module_from_spec(spec)
    sys.modules["lumapi"] = module
    spec.loader.exec_module(module)
    return module, candidate


def cmd_inspect(args):
    install = resolve(args)
    entries, _ = load_catalog(install)
    match = next((e for e in entries if e["id"].lower() == args.script_id.lower()), None)
    if match is None:
        out("no library object %r; run 'search' or 'categories' first" % args.script_id)
        return 1

    lumapi, lumapi_path = load_lumapi(install)
    print("install: %s" % install.describe(), file=sys.stderr)
    print("lumapi: %s" % lumapi_path, file=sys.stderr)
    print("note: opening a hidden Lumerical FDTD session (takes a licence seat; no solve); "
          "'show' answers from the catalogue without one", file=sys.stderr)
    session = lumapi.FDTD(hide=True)
    try:
        out("# %s - %s" % (match["id"], match["short"]))
        out("type: %s   category: %s" % (match["type"], match["category"]))
        out("")
        session.newproject()
        session.deleteall()
        session.addobject(match["id"])

        # Script-workspace variable names cannot start with an underscore, hence the
        # lumex_ prefix rather than a dunder.
        # The created object's name is NOT always the script_ID: addobject("ring_resonator")
        # creates an object named "ring resonator". Ask the tree rather than assuming.
        session.eval("groupscope('::model'); selectall(); lumex_n = getnumber;")
        count = int(float(session.getv("lumex_n")))
        for index in range(1, count + 1):
            session.eval("selectall(); lumex_nm = get('name', %d);" % index)
            name = str(session.getv("lumex_nm"))
            try:
                properties = [p.strip() for p in session.getnamed(name).split("\n") if p.strip()]
            except Exception:
                properties = []
            type_name = ""
            try:
                type_name = str(session.getnamed(name, "type"))
            except Exception:
                pass
            out("## object %r   type %s   (%d properties)" % (name, type_name, len(properties)))
            editable = [p for p in properties if p not in SCRIPT_PROPERTIES]
            if editable and not args.script_only:
                out("")
                out("   properties: " + ", ".join(editable))
            for script_property in SCRIPT_PROPERTIES:
                if script_property not in properties:
                    continue
                try:
                    text = str(session.getnamed(name, script_property))
                except Exception as exc:
                    out("   %s: unreadable (%s)" % (script_property, exc))
                    continue
                lines = text.replace("\r\n", "\n").split("\n")
                out("")
                out("### %s  (%d lines)" % (script_property, len(lines)))
                out("```lsf")
                shown = lines if not args.max_lines else lines[: args.max_lines]
                out("\n".join(shown))
                if args.max_lines and len(lines) > args.max_lines:
                    out("... truncated at %d of %d lines; rerun with --max-lines 0"
                        % (args.max_lines, len(lines)))
                out("```")
            out("")
    finally:
        session.close()
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--install", metavar="ROOT",
                        help="Lumerical install root (the directory containing api/python)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("search", help="which shipped examples relate to this workload")
    p.add_argument("query")
    p.add_argument("--type", choices=["Analysis", "Structures"], help="restrict to one kind")
    p.add_argument("--limit", type=int, default=15)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("categories", help="the whole library, grouped by category")
    p.set_defaults(func=cmd_categories)

    p = sub.add_parser("show", help="what one example is, from the catalogue (no session)")
    p.add_argument("script_id")
    p.add_argument("--max-chars", type=int, default=1200)
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("inspect", help="open a session and print the example's objects and scripts")
    p.add_argument("script_id")
    p.add_argument("--script-only", action="store_true", help="omit the property list")
    p.add_argument("--max-lines", type=int, default=0, help="0 prints the whole script")
    p.add_argument("--lumapi", help="explicit path to lumapi.py")
    p.set_defaults(func=cmd_inspect)

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
