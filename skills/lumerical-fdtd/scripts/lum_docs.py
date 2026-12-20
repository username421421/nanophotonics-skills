#!/usr/bin/env python3
"""Look up Lumerical script commands and object properties from local truth.

Two local sources:

  docs.json   `<install>/api/python/docs.json`, the official reference text for
              every script command, shipped with Lumerical and read in place.
              find/show/search read it from ONE resolved installation: --install
              or --docs if given, else LUMERICAL_HOME, else automatic discovery.
              An invalid selection is an error, never a fallback.
  generated   `references/generated/fdtd-objects.json`, the exact property,
              result and material names one build reported, written by
              `scripts/lum_introspect.py`. props/whichobj/materials read it and
              need no installation. Each prints the version the lists came
              from, and a note on stderr when an installation is found and its
              build is a different one - regenerate the lists then.

Usage:
    python scripts/lum_docs.py find mode            # command names matching "mode"
    python scripts/lum_docs.py show addmodeexpansion
    python scripts/lum_docs.py search "mode expansion"   # full text search
    python scripts/lum_docs.py props addfdtd        # exact property names
    python scripts/lum_docs.py props addfdtd --grep shutoff
    python scripts/lum_docs.py whichobj "mode selection"  # which objects have it
    python scripts/lum_docs.py materials --grep Silicon
    python scripts/lum_docs.py --install "<install root>" show farfield3d

Exit codes: 0 ok, 1 nothing matched, 2 could not run (including an invalid
--install/--docs path or an invalid LUMERICAL_HOME).

Command text covers script commands only. Quantities computed by a shipped
analysis group (directivity, Purcell factor, mode volume, ...) are in the
example library: python scripts/lum_example.py search "<quantity>".
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# -I, -P and PYTHONSAFEPATH drop the script directory from sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lumerical_install import (  # noqa: E402
    InstallError, InstallNotFound, dictionary_match, dictionary_note, resolve_install)


SKILL_ROOT = Path(__file__).resolve().parents[1]
GENERATED_DIR = SKILL_ROOT / "references" / "generated"


def out(text=""):
    sys.stdout.buffer.write((text + "\n").encode(sys.stdout.encoding or "utf-8", errors="replace"))


def die(msg):
    print("error: " + msg, file=sys.stderr)
    raise SystemExit(2)


def resolve(args):
    """The one installation this invocation uses, or exit on an invalid selection."""
    try:
        return resolve_install(install=args.install, docs=args.docs)
    except InstallError as error:
        die(str(error))


def load_docs(args):
    install = resolve(args)
    try:
        path = install.docs_json
    except InstallError as error:
        die(str(error))
    print("install: %s" % install.describe(), file=sys.stderr)
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle), path
    except (OSError, ValueError) as error:
        die("cannot read docs.json at %s: %s" % (path, error))


def example_hint(pattern):
    """Command text has no entry for what a shipped analysis group computes."""
    out("hint: quantities computed by an analysis group (directivity, Purcell factor, "
        "mode volume, ...) are in the shipped example library, not in command text.")
    out("      try: python scripts/lum_example.py search \"%s\"" % pattern.replace('"', ""))


def load_generated(args):
    path = GENERATED_DIR / (args.product.lower() + "-objects.json")
    if not path.is_file():
        die(
            "no generated property dictionary at %s\n"
            "       run: python scripts/lum_introspect.py --product %s" % (path, args.product.upper())
        )
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    note_other_build(data["meta"], args)
    return data, path


def note_other_build(meta, args):
    """Say so on stderr when the name lists came from a different build than the
    installation these commands resolve. Nothing installed means nothing to say."""
    try:
        install = resolve_install(install=args.install, docs=args.docs)
    except InstallNotFound:
        return
    except InstallError as error:
        print("note: name lists not compared with an installation: %s" % error, file=sys.stderr)
        return
    if dictionary_match(meta, install) is False:
        print("note: name lists were " + dictionary_note(meta, install), file=sys.stderr)


def origin(data):
    """`generated from FDTD <version>`, for the header of a dictionary answer."""
    return "generated from %s %s" % (data["meta"]["product"], data["meta"]["version"])


def compile_pattern(text):
    """Compile a user-supplied pattern, falling back to a literal match.

    These are agent- and hand-typed patterns, so a bare "[" or "*" is a typo or a
    literal search, never a deliberate broken regex. Report it and search for the
    literal text rather than raising a traceback.
    """
    try:
        return re.compile(text, re.IGNORECASE)
    except re.error as exc:
        print("note: %r is not a valid regular expression (%s); "
              "searching for it literally" % (text, exc), file=sys.stderr)
        return re.compile(re.escape(text), re.IGNORECASE)


def first_sentence(text, limit=110):
    flat = " ".join(text.split())
    match = re.match(r"(.{0,%d}?[.])\s" % limit, flat)
    line = match.group(1) if match else flat[:limit]
    return line.strip()


def cmd_find(args):
    docs, path = load_docs(args)
    pattern = compile_pattern(args.pattern)
    names = [name for name in sorted(docs) if pattern.search(name)]
    if not names:
        out("no command name matches %r (source: %s)" % (args.pattern, path))
        example_hint(args.pattern)
        return 1
    out("%d command(s) matching %r" % (len(names), args.pattern))
    out("")
    for name in names[: args.limit]:
        out("  %-28s %s" % (name, first_sentence(docs[name].get("text", ""))))
    if len(names) > args.limit:
        out("  ... %d more (raise --limit)" % (len(names) - args.limit))
    return 0


def cmd_show(args):
    docs, path = load_docs(args)
    entry = docs.get(args.command)
    if entry is None:
        close = [name for name in sorted(docs) if args.command.lower() in name.lower()]
        out("no command named %r. Did you mean: %s" % (args.command, ", ".join(close[:12]) or "(nothing)"))
        return 1
    out("# %s" % args.command)
    out("source: %s" % path)
    if entry.get("link"):
        out("link:   %s" % entry["link"])
    out("")
    text = entry.get("text", "")
    lines = text.replace("\r\n", "\n").split("\n")
    if args.max_lines and len(lines) > args.max_lines:
        out("\n".join(lines[: args.max_lines]))
        out("")
        out("... truncated at %d of %d lines; rerun with --max-lines 0" % (args.max_lines, len(lines)))
    else:
        out("\n".join(lines))
    return 0


def cmd_search(args):
    docs, path = load_docs(args)
    pattern = compile_pattern(args.pattern)
    hits = []
    for name in sorted(docs):
        text = docs[name].get("text", "")
        matches = [line.strip() for line in text.replace("\r\n", "\n").split("\n") if pattern.search(line)]
        if matches:
            hits.append((name, matches))
    if not hits:
        out("no command text matches %r (source: %s)" % (args.pattern, path))
        example_hint(args.pattern)
        return 1
    out("%d command(s) whose documentation matches %r" % (len(hits), args.pattern))
    out("")
    for name, matches in hits[: args.limit]:
        out("## %s" % name)
        for line in matches[: args.context]:
            out("   %s" % line[:200])
        out("")
    if len(hits) > args.limit:
        out("... %d more command(s) (raise --limit)" % (len(hits) - args.limit))
    return 0


def cmd_props(args):
    data, path = load_generated(args)
    objects = data["objects"]
    key = args.command
    if key not in objects:
        close = [name for name in objects if key.lower().strip("_ ") in name.lower()]
        # also allow lookup by reported object type, e.g. "DFTMonitor"
        by_type = [name for name, entry in objects.items() if key.lower() == str(entry.get("type", "")).lower()]
        close = by_type or close
        if len(close) == 1:
            key = close[0]
        else:
            out("no entry for %r. Known: %s" % (args.command, ", ".join(sorted(close or objects)[:20])))
            return 1
    entry = objects[key]
    props = entry.get("properties", [])
    if args.grep:
        pattern = compile_pattern(args.grep)
        props = [p for p in props if pattern.search(p)]
    out("# %s  (type: %s, %s %s)" % (key, entry.get("type") or "?", len(props), "matching properties" if args.grep else "properties"))
    out("source: %s  [%s]" % (path, origin(data)))
    out("")
    for prop in props:
        out("  " + prop)
    if entry.get("results"):
        out("")
        out("results (before running): " + ", ".join(entry["results"]))
    if entry.get("error"):
        out("")
        out("note: " + entry["error"])
    return 0


def cmd_whichobj(args):
    data, path = load_generated(args)
    pattern = compile_pattern(args.pattern)
    out("objects with a property matching %r  [%s]" % (args.pattern, origin(data)))
    out("")
    found = False
    for name in sorted(data["objects"]):
        entry = data["objects"][name]
        matches = [p for p in entry.get("properties", []) if pattern.search(p)]
        if matches:
            found = True
            out("  %-22s %s" % (name, ", ".join(matches[:8])))
    if not found:
        out("  (none)")
        return 1
    return 0


def cmd_materials(args):
    data, path = load_generated(args)
    materials = data.get("materials", [])
    if args.grep:
        pattern = compile_pattern(args.grep)
        materials = [m for m in materials if pattern.search(m)]
    out("%d material(s)  [%s]" % (len(materials), origin(data)))
    out("")
    for material in materials[: args.limit]:
        out("  " + material)
    if len(materials) > args.limit:
        out("  ... %d more (raise --limit)" % (len(materials) - args.limit))
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--install", metavar="ROOT",
                        help="Lumerical install root (the directory containing api/python)")
    parser.add_argument("--docs", help="explicit path to docs.json")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("find", help="list script command names matching a pattern")
    p.add_argument("pattern")
    p.add_argument("--limit", type=int, default=40)
    p.set_defaults(func=cmd_find)

    p = sub.add_parser("show", help="print the official reference text for one command")
    p.add_argument("command")
    p.add_argument("--max-lines", type=int, default=120, help="0 for the whole entry")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("search", help="full text search across all command documentation")
    p.add_argument("pattern")
    p.add_argument("--limit", type=int, default=15)
    p.add_argument("--context", type=int, default=3, help="matching lines shown per command")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("props", help="exact property names of an object type")
    p.add_argument("command", help="the add* command, or the reported type name")
    p.add_argument("--grep", help="only properties matching this pattern")
    p.add_argument("--product", default="FDTD")
    p.set_defaults(func=cmd_props)

    p = sub.add_parser("whichobj", help="which object types have a property matching a pattern")
    p.add_argument("pattern")
    p.add_argument("--product", default="FDTD")
    p.set_defaults(func=cmd_whichobj)

    p = sub.add_parser("materials", help="material database names")
    p.add_argument("--grep")
    p.add_argument("--limit", type=int, default=60)
    p.add_argument("--product", default="FDTD")
    p.set_defaults(func=cmd_materials)

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.install or args.docs:
        resolve(args)  # an invalid selector fails even for a dictionary-only command
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
