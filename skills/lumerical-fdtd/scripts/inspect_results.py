#!/usr/bin/env python3
"""Print exactly what results a solved .fsp holds - names first, shapes on request.

Nobody should have to guess a result key. This opens the project in a hidden
session, enumerates the object tree, and for every object reports the result
names the application itself lists.

NAMES ONLY is the default: no dataset is transferred. A dataset is fetched -
to report its `Lumerical_dataset` metadata and the dtype/shape of every key -
only when you ask for it, because fetching a 3D field monitor or a sweep moves
the whole array into Python. Array contents are never printed.

Usage:
    python scripts/inspect_results.py project.fsp                      # names only
    python scripts/inspect_results.py project.fsp --monitor T_out      # names on one object
    python scripts/inspect_results.py project.fsp --monitor T_out --result T
    python scripts/inspect_results.py project.fsp --monitor T_out --fetch
    python scripts/inspect_results.py project.fsp --include-sweeps
    python scripts/inspect_results.py project.fsp --json

Selectors that fetch data:
    --result NAME      fetch this result only (repeatable). With --monitor every
                       named object must list it; without, it is fetched from
                       every object that lists it. Matched against the full
                       listing, so a name beyond the display cap is reachable.
    --fetch            fetch every displayed result of the objects in scope
    --include-sweeps   also fetch sweep/optimization result datasets (only the
                       ones named by --result when it is given). A sweep result
                       never stands in for a result asked of a --monitor: read
                       one with --result NAME --include-sweeps, without --monitor.

Exit codes: 0 results found, 1 no results (in the named objects, with
--monitor), 2 usage or environment error, 3 a requested --monitor or --result
does not exist (nothing is fetched), 4 a requested dataset is listed but could
not be transferred. Diagnostics go to stderr; the report goes to stdout.

Opening a session checks out a license for as long as the script runs. No
solve is performed and the project is never saved.
"""

from __future__ import annotations

import argparse
import difflib
import importlib.util
import json
import sys
from pathlib import Path

# -I, -P and PYTHONSAFEPATH drop the script directory from sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lumerical_install import InstallError, resolve_install  # noqa: E402

# Session class and project extension per product. lumapi.py defines a class of
# each name; both take (filename=..., hide=True).
PRODUCTS = {"FDTD": ".fsp", "MODE": ".lms"}

# Root of the object tree. `groupscope("::model")` is the documented way back to
# the top level, and getid() returns ids under this prefix. Stripping the prefix
# turns "::model::FDTD::ports::port 1" into "FDTD::ports::port 1", which is the
# "groupname::name" form getnamed() and getresult() accept.
ROOT_SCOPE = "::model"

# Recursion limit on group nesting during the tree walk. The deepest path the
# shipped object model produces is "FDTD::ports::<name>", 3 levels below the
# root, so 8 is far beyond any real project and exists only to bound a
# pathological or self-referential tree.
MAX_DEPTH = 8

# Hard cap on objects visited. A large photonic layout is a few hundred objects;
# this only stops a runaway walk from hanging the session.
MAX_OBJECTS = 2000

# Results described per object before truncation. The object with the most
# results in the generated dictionary is a port with 8 (neff, mode profiles,
# loss, TE polarization fraction, source neff, source mode, source loss,
# source TE polarization fraction), so 40 covers analysis groups too.
MAX_RESULTS = 40

# Keys described per dataset before truncation. A rectilinear dataset from a 3D
# DFT monitor carries about 20 keys (x, y, z, f, lambda, Ex..Hz, T, plus the
# metadata key), so 60 leaves room for analysis group results.
MAX_KEYS = 60

# Sweeps described before truncation. Projects rarely define more than a handful
# of sweep/optimization/S-parameter tasks.
MAX_SWEEPS = 20

# Characters of preview for a scalar or string value. Arrays are never
# previewed - only dtype and shape are printed.
REPR_CHARS = 80

# Exit codes, fixed by this script's contract.
EXIT_OK = 0
EXIT_NO_RESULTS = 1
EXIT_USAGE = 2
EXIT_NOT_FOUND = 3  # a requested --monitor or --result is absent
EXIT_FETCH_FAILED = 4  # a requested dataset exists by name but could not be transferred

# What the application documents for objects sharing a name: setnamed "acts on
# objects with a specific name" (all of them), getnamed returns the smallest of
# differing values, and the indexed forms getnamed(name, prop, i) /
# setnamed(name, prop, value, i) address one. Which one getresult reads is not
# documented, so the only safe state is a unique name.
DUPLICATE_NOTE = ("setnamed changes every match, getnamed returns the smallest of "
                  "differing values, and which one getresult reads is not documented; "
                  "give each object a unique name")


def warn(msg=""):
    print(msg, file=sys.stderr)


def die(msg):
    """Usage or environment failure."""
    print("error: " + msg, file=sys.stderr)
    raise SystemExit(EXIT_USAGE)


def configure_streams():
    """Object names may contain characters the Windows console cannot encode.

    Replace them instead of dying with UnicodeEncodeError partway through a
    report. reconfigure() exists on Python 3.7+; older streams are left alone.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def load_lumapi(path):
    spec = importlib.util.spec_from_file_location("lumapi", str(path))
    if spec is None or spec.loader is None:
        die("cannot load lumapi from " + str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules["lumapi"] = module
    spec.loader.exec_module(module)
    return module


def split_listing(value):
    """getresult/getdata/getnamed/getsweepresult each return ONE newline
    separated string when called with fewer arguments than a data fetch."""
    if not isinstance(value, str):
        return []
    return [line.strip() for line in value.split("\n") if line.strip()]


def try_call(fn, *args, **kwargs):
    """Call a Lumerical command, swallowing the error. Returns (value, error).

    lumapi raises lumapi.LumApiError from appCall, and AttributeError from
    appCallWithConstructor; catching Exception covers both without importing
    the module here.
    """
    default = kwargs.get("default", None)
    try:
        return fn(*args), None
    except Exception as exc:
        return default, "%s: %s" % (type(exc).__name__, exc)


def as_number(value, fallback=0.0):
    """Lumerical booleans come back as floats (haveresult -> 1.0 / 0.0)."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def relative_name(object_id):
    """Turn a full tree id into the name getnamed()/getresult() accept.

    getid() returns ids rooted at "::model" (lumapi.py's getObjectById prepends
    the group scope only when the id does not already start with "::").
    Stripping "::model::" gives "monitor" for a top level object and
    "FDTD::ports::port 1" for a port - the documented "groupname::name" form.

    A trailing "#N" is the duplicate-name specifier documented on
    getObjectById, not part of the object's name.
    """
    name = object_id
    prefix = ROOT_SCOPE + "::"
    if name.startswith(prefix):
        name = name[len(prefix):]
    elif name.startswith("::"):
        name = name[2:]
    duplicate_index = None
    if "#" in name:
        head, _, suffix = name.rpartition("#")
        if suffix.isdigit() and head:
            name, duplicate_index = head, int(suffix)
    return name, duplicate_index


def children_of(session, scope, errors):
    """Full ids of every object directly inside `scope`, or [] if it is a leaf.

    The recipe is the one lumapi.py's own SimObject.getChildren uses:
    groupscope(scope); selectall(); getid(). getid() returns a
    newline separated list of ids and raises "in getid, no items are currently
    selected" when the group is empty.

    getid is NOT in docs.json - it is one of the commands lumapi binds from the
    live `getcommands` listing, and lumapi.py calls it directly in three places.
    Everything else here is documented: groupscope, selectall, getnumber, get.
    """
    _, err = try_call(session.groupscope, scope)
    if err is not None:
        return []  # normal for a leaf: it is not a group and cannot be entered

    # groupscope() with no argument returns the current scope. Confirm the
    # change actually took: a silently-ignored groupscope would make selectall()
    # re-list the parent's children and the walk would spin.
    current, err = try_call(session.groupscope, default="")
    if err is None and isinstance(current, str) and current.strip() != scope:
        return []

    _, err = try_call(session.selectall)  # selects everything in the current scope
    if err is not None:
        return []

    ids, err = try_call(session.getid)
    if err is None and isinstance(ids, str):
        return [n if n.startswith("::") else scope + "::" + n
                for n in split_listing(ids)]
    if err is not None and "no items are currently selected" in err:
        return []  # documented empty-selection error: the group has no children

    # Fallback for a build where getid is unavailable. getnumber() returns how
    # many objects are selected and get("name", i) reads the i-th of them; both
    # are documented, and selectall() has already selected this scope's children.
    count, err = try_call(session.getnumber)
    if err is not None:
        errors.append("%s: cannot enumerate children (%s)" % (scope, err))
        return []
    out = []
    for index in range(1, int(as_number(count)) + 1):  # Lumerical indices are 1 based
        name, err = try_call(session.get, "name", float(index))
        if err is not None or not isinstance(name, str):
            errors.append("%s: get(\"name\", %d) failed (%s)" % (scope, index, err))
            continue
        out.append(scope + "::" + name.strip())
    return out


def walk_objects(session, errors):
    """Depth first walk of the whole object tree. Returns a list of full ids.

    This phase only calls groupscope/selectall/getid, which are all scope
    relative. It never calls getnamed or getresult, because the scope is left
    pointing inside a group while the walk is in progress; the caller restores
    ROOT_SCOPE before any name based lookup.
    """
    found = []
    stack = [(ROOT_SCOPE, 0)]
    seen = set()
    while stack:
        scope, depth = stack.pop()
        if depth >= MAX_DEPTH:
            errors.append("%s: stopped at nesting depth %d" % (scope, MAX_DEPTH))
            continue
        for object_id in children_of(session, scope, errors):
            if object_id in seen:
                continue
            if len(found) >= MAX_OBJECTS:
                errors.append("stopped after %d objects" % MAX_OBJECTS)
                stack = []
                break
            seen.add(object_id)
            found.append(object_id)
            stack.append((object_id, depth + 1))
    try_call(session.groupscope, ROOT_SCOPE)  # every later lookup runs from the root
    return found


def objects_with_data(session, errors):
    """Full ids of every object holding raw data, via `getdata()` with no args.

    Documented: "print getdata() - Returns names of all objects with data."
    This is a second, independent enumeration path. It costs one call and is
    the one that matters here, but it lists only objects with RAW data, so it
    is unioned with the tree walk rather than replacing it.
    """
    listing, err = try_call(session.getdata, default="")
    if err is not None:
        errors.append("getdata() listing failed (%s)" % err)
        return []
    return split_listing(listing)


def describe_metadata(meta):
    """Compact view of the Lumerical_dataset key.

    Key names are the ones lumapi.py's dataset translators write:
      geometry         absent for a matrix dataset, else "rectilinear" or
                       "unstructured" - those are the only three branches
      parameters       list of lists; element [0] of each is the axis name
      attributes       field names carrying the trailing component dimension
      cell_attributes  unstructured mesh cell data

    One parameter group holds several interdependent names sharing ONE axis - a
    frequency sweep arrives as ["lambda", "f"] and contributes a single
    dimension - so grouped names are joined with "/" and the list length equals
    the number of parameter axes in the shape.
    """
    if not isinstance(meta, dict):
        return {"raw": str(meta)[:REPR_CHARS]}
    parameters = []
    for param in meta.get("parameters", []) or []:
        if isinstance(param, (list, tuple)) and len(param):
            parameters.append("/".join(str(p) for p in param))
        else:
            parameters.append(str(param))
    return {
        "geometry": str(meta.get("geometry") or "matrix"),
        "parameters": parameters,
        "attributes": [str(a) for a in (meta.get("attributes", []) or [])],
        "cell_attributes": [str(a) for a in (meta.get("cell_attributes", []) or [])],
    }


def describe_value(value, numpy):
    """dtype and shape for an array, a bounded preview for anything else."""
    if isinstance(value, numpy.ndarray):
        return {"dtype": str(value.dtype), "shape": list(value.shape), "ndim": int(value.ndim)}
    if isinstance(value, bool):
        return {"dtype": "bool", "value": value}
    if isinstance(value, (int, float)):
        return {"dtype": type(value).__name__, "value": value}
    if isinstance(value, complex):
        return {"dtype": "complex", "value": str(value)}
    if isinstance(value, str):
        return {"dtype": "str", "value": value[:REPR_CHARS]}
    if isinstance(value, dict):
        return {"dtype": "dict", "keys": sorted(str(k) for k in value)[:MAX_KEYS]}
    if isinstance(value, list):
        return {"dtype": "list", "length": len(value)}
    return {"dtype": type(value).__name__, "value": repr(value)[:REPR_CHARS]}


def describe_fetch(fetch, numpy):
    """Reduce one (value, error) fetch to metadata plus dtypes and shapes.

    Shared by getresult() and getsweepresult(), which return the same three
    shapes: a Lumerical dataset dict, a plain struct dict, or a bare array.
    """
    value, err = fetch
    if err is not None:
        return {"error": err}
    if not isinstance(value, dict):
        # A scalar matrix result: the array itself comes back, not a struct.
        return {"kind": "value", "value": describe_value(value, numpy)}
    out = {"kind": "dataset", "metadata": None, "keys": {}, "truncated": False}
    if "Lumerical_dataset" in value:
        out["metadata"] = describe_metadata(value["Lumerical_dataset"])
    else:
        out["kind"] = "struct"  # a plain struct, not a Lumerical dataset
    keys = [k for k in value if k != "Lumerical_dataset"]
    if len(keys) > MAX_KEYS:
        out["truncated"] = True
        out["total_keys"] = len(keys)
        keys = keys[:MAX_KEYS]
    for key in keys:
        out["keys"][str(key)] = describe_value(value[key], numpy)
    return out


def object_exists(session, name):
    """True when the project has an object called `name`.

    getnamednumber counts objects with that name; getnamed(name, "type") and the
    one-argument getresult(name) listing both fail for a name that does not
    resolve. Any one succeeding is enough, so a quirk in one command cannot turn
    a real object into a false "absent". None of the three transfers a dataset.
    """
    count, err = try_call(session.getnamednumber, name)
    if err is None and as_number(count) >= 1:
        return True
    _, err = try_call(session.getnamed, name, "type")
    if err is None:
        return True
    listing, err = try_call(session.getresult, name)
    return err is None and bool(split_listing(listing))


def collect(session, names, errors, wanted_results=()):
    """List each named object: type, name count, haveresult and result NAMES.

    Nothing here transfers a dataset - getresult(name) with one argument is a
    listing. `wanted_results` are matched against the full listing, before the
    display cap: the ones present are recorded as `selected_results` and stay in
    `results` even beyond MAX_RESULTS, the others as `missing_results`. The
    group scope must already be ROOT_SCOPE.
    """
    entries = []
    for name in names:
        entry = {"name": name}
        kind, err = try_call(session.getnamed, name, "type", default="")
        if err is not None:
            entry["type"] = ""
            errors.append("%s: getnamed(...,\"type\") failed (%s)" % (name, err))
        else:
            entry["type"] = str(kind or "").strip()

        # getnamednumber("name") counts objects carrying that name. More than one
        # makes every name-based read or write ambiguous - see DUPLICATE_NOTE.
        count, _ = try_call(session.getnamednumber, name, default=1.0)
        entry["name_count"] = int(as_number(count, 1.0))
        if entry["name_count"] > 1:
            errors.append("%s: %d objects share this name; %s"
                          % (name, entry["name_count"], DUPLICATE_NOTE))

        has, err = try_call(session.haveresult, name, default=0.0)
        entry["haveresult"] = None if err is not None else bool(as_number(has))

        listing, err = try_call(session.getresult, name, default="")
        results = [] if err is not None else split_listing(listing)
        # Selection is made against the FULL listing; the cap below only limits
        # what is displayed. A selected result is always kept, wherever it sits.
        selected = [r for r in wanted_results if r in results]
        shown = results[:MAX_RESULTS]
        shown += [r for r in selected if r not in shown]
        entry["total_results"] = len(results)
        entry["truncated_results"] = len(results) > len(shown)
        entry["results"] = shown
        entry["selected_results"] = selected
        entry["missing_results"] = [r for r in wanted_results if r not in results]
        entries.append(entry)
    return entries


def fetch_results(session, entries, numpy, only=()):
    """Transfer datasets to describe their shapes. This is the expensive step.

    With `only`, exactly the selected results of each entry are transferred,
    wherever they sit in the listing. Without it (--fetch), every displayed
    result is: at most MAX_RESULTS per object, and the report says when more
    exist. Returns (attempted, failed), each a list of (object, result).
    """
    attempted, failed = [], []
    for entry in entries:
        wanted = entry["selected_results"] if only else entry["results"]
        if not wanted:
            continue
        entry["data"] = {}
        for result_name in wanted:
            described = describe_fetch(
                try_call(session.getresult, entry["name"], result_name), numpy)
            entry["data"][result_name] = described
            attempted.append((entry["name"], result_name))
            if "error" in described:
                failed.append((entry["name"], result_name))
    return attempted, failed


def collect_sweeps(session, errors, wanted_results=()):
    """List sweeps and their result NAMES. Transfers no dataset.

    Sweeps are enumerable: `getsweepresult()` with no arguments is documented
    as "Returns names of all sweep, optimization, Monte Carlo, and S-parameter
    sweep objects with available results"; one argument lists that task's result
    names; two returns the dataset - that form is only in fetch_sweeps().

    `wanted_results` are matched against every sweep's full listing before the
    display caps (MAX_SWEEPS sweeps, MAX_RESULTS names each) are applied, so a
    selected result is never dropped by truncation."""
    listing, err = try_call(session.getsweepresult, default="")
    if err is not None:
        errors.append("getsweepresult() listing failed (%s)" % err)
        return []
    out = []
    all_sweeps = split_listing(listing)
    for position, sweep in enumerate(all_sweeps):
        entry = {"name": sweep, "results": [], "selected_results": [], "total_results": 0,
                 "truncated_results": False}
        names, err = try_call(session.getsweepresult, sweep, default="")
        if err is not None:
            errors.append("%s: getsweepresult(name) failed (%s)" % (sweep, err))
        else:
            results = split_listing(names)
            selected = [r for r in wanted_results if r in results]
            shown = results[:MAX_RESULTS]
            shown += [r for r in selected if r not in shown]
            entry.update(results=shown, selected_results=selected,
                         total_results=len(results), truncated_results=len(results) > len(shown))
        if position < MAX_SWEEPS or entry["selected_results"]:
            out.append(entry)
    if len(all_sweeps) > len(out):
        errors.append("%d of %d sweeps listed; select a result with --result to reach the rest"
                      % (len(out), len(all_sweeps)))
    return out


def fetch_sweeps(session, sweeps, numpy, only=()):
    """Transfer sweep datasets to describe their shapes (--include-sweeps).

    With `only`, exactly the selected results; otherwise every displayed one.
    Returns (attempted, failed), each a list of ("sweep <name>", result).
    """
    attempted, failed = [], []
    for entry in sweeps:
        wanted = entry["selected_results"] if only else entry["results"]
        if not wanted:
            continue
        entry["data"] = {}
        for result_name in wanted:
            described = describe_fetch(
                try_call(session.getsweepresult, entry["name"], result_name), numpy)
            entry["data"][result_name] = described
            attempted.append(("sweep " + entry["name"], result_name))
            if "error" in described:
                failed.append(("sweep " + entry["name"], result_name))
    return attempted, failed


def value_line(value):
    """One bounded line for a described value."""
    if "shape" in value:
        return "%-11s %s" % (value["dtype"], tuple(value["shape"]))
    if "keys" in value:
        return "dict        keys: %s" % ", ".join(value["keys"])
    if "length" in value:
        return "list        length %d" % value["length"]
    return "%-11s %s" % (value["dtype"], value.get("value"))


def render_dataset(described, write, indent):
    if "error" in described:
        write("%serror: %s" % (indent, described["error"]))
        return
    if described["kind"] == "value":
        write("%s%s" % (indent, value_line(described["value"])))
        return
    meta = described.get("metadata")
    if meta:
        write("%sLumerical_dataset: geometry=%s parameters=[%s] attributes=[%s]%s" % (
            indent,
            meta.get("geometry", "?"),
            ", ".join(meta.get("parameters", [])),
            ", ".join(meta.get("attributes", [])),
            (" cell_attributes=[%s]" % ", ".join(meta["cell_attributes"]))
            if meta.get("cell_attributes") else "",
        ))
    else:
        write("%s(struct - no Lumerical_dataset metadata)" % indent)
    for key, value in described["keys"].items():
        write("%s%-24s %s" % (indent, key, value_line(value)))
    if described.get("truncated"):
        write("%s... %d of %d keys shown" % (indent, MAX_KEYS, described["total_keys"]))


def render_text(report, stream):
    def write(line=""):
        stream.write(line + "\n")

    write("project:  %s" % report["project"])
    write("product:  %s   version: %s" % (report["product"], report["version"]))
    write("mode:     %s" % ("LAYOUT" if report["layout_mode"] else "ANALYSIS"))
    write("haveresult(): %d      havesweepresult(): %d"
          % (report["any_result"], report["any_sweep_result"]))
    with_results = [o for o in report["objects"] if o.get("results")]
    write("objects:  %d listed, %d list at least one result"
          % (len(report["objects"]), len(with_results)))
    write()

    if report["objects_only"]:
        write("%-1s %-42s %-22s %s" % ("", "NAME", "TYPE", "RESULT NAMES"))
        for entry in report["objects"]:
            flag = "*" if entry.get("haveresult") else " "
            write("%s %-42s %-22s %s%s%s" % (
                flag, entry["name"], entry["type"] or "?",
                ", ".join(entry["results"]) or "-",
                " ... %d of %d shown" % (len(entry["results"]), entry["total_results"])
                if entry.get("truncated_results") else "",
                "   [%d objects share this name]" % entry["name_count"]
                if entry.get("name_count", 1) > 1 else ""))
        write()
        write("* = haveresult(name) is 1. Names only - no dataset was transferred.")
        write("For dtypes and shapes add --monitor NAME --result RESULT (one dataset),")
        write("or --fetch (every listed result of the objects in scope).")
        write()
    else:
        for entry in with_results:
            write("## %s  [%s]" % (entry["name"], entry["type"] or "?"))
            if entry.get("name_count", 1) > 1:
                write("   WARNING %d objects share this name; %s"
                      % (entry["name_count"], DUPLICATE_NOTE))
            if entry.get("haveresult") is False:
                write("   NOTE haveresult(\"%s\") is 0 - the names below exist because "
                      "the object exists, not because it holds data" % entry["name"])
            write("   results: %s%s" % (
                ", ".join(entry["results"]),
                " ... %d of %d shown; name one with --result to reach the rest"
                % (len(entry["results"]), entry["total_results"])
                if entry.get("truncated_results") else ""))
            for result_name, described in (entry.get("data") or {}).items():
                write()
                write("   - %s" % result_name)
                render_dataset(described, write, "       ")
            write()

    if not report["sweeps_listed"]:
        write("sweeps:   not listed (--monitor given); add --include-sweeps to inspect them")
        write()
    for sweep in report["sweeps"]:
        write("## sweep %s" % sweep["name"])
        write("   results: %s%s" % (
            ", ".join(sweep["results"]) or "-",
            " ... %d of %d shown" % (len(sweep["results"]), sweep["total_results"])
            if sweep.get("truncated_results") else ""))
        write("   read with: getsweepresult(\"%s\", \"<result>\")" % sweep["name"])
        for result_name, described in (sweep.get("data") or {}).items():
            write()
            write("   - %s" % result_name)
            render_dataset(described, write, "       ")
        write()

    missing = report["missing"]
    if missing["monitors"] or missing["results"]:
        write("NOT FOUND - nothing was fetched:")
        for name in missing["monitors"]:
            close = missing["suggestions"].get(name) or []
            write("  no object named %r%s" % (
                name, ("; closest: " + ", ".join(repr(c) for c in close)) if close else ""))
        for name, result in missing["results"]:
            write("  %s has no result %r" % (
                repr(name) if name else "no object in the project", result))
        write()

    failed = report["failed"]
    if failed["transfers"]:
        write("FAILED TRANSFERS%s:" % (" - the request was not met" if failed["request_unmet"] else ""))
        for owner, result in failed["transfers"]:
            write("  %s: %r is listed but could not be transferred" % (owner, result))
        for result in failed["never_transferred"]:
            write("  %r was requested but no transfer of it was attempted" % result)
        write()
    elif failed["never_transferred"]:
        write("FAILED TRANSFERS - the request was not met:")
        for result in failed["never_transferred"]:
            write("  %r was requested but no transfer of it was attempted" % result)
        write()

    if report["errors"]:
        write("diagnostics:")
        for line in report["errors"][:MAX_OBJECTS]:
            write("  " + line)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="inspect_results.py",
        description="List every result NAME in a solved Lumerical project, and on "
                    "request the dtype and shape of selected datasets, so no result "
                    "key has to be guessed.",
        epilog=(
            "COST\n"
            "  The default lists names only and transfers no dataset. --result,\n"
            "  --fetch and --include-sweeps each transfer whole arrays into Python\n"
            "  to measure them; on a project with 3D field monitors or large sweeps\n"
            "  that is slow and memory heavy, so name the monitor and the result.\n"
            "  A --monitor or --result that does not exist exits 3 and fetches\n"
            "  nothing. With --monitor, every --result must be a result of every\n"
            "  named object: sweep results do not count toward that, even with\n"
            "  --include-sweeps. To read a sweep result, name it without --monitor:\n"
            "  --result NAME --include-sweeps.\n"
            "  Selection uses the full name listing, so a result is reachable\n"
            "  even when it is beyond the number of names displayed.\n"
            "\n"
            "ENUMERATION\n"
            "  Two independent paths, both used and then merged:\n"
            "    1. the object tree, walked with groupscope/selectall/getid - the\n"
            "       same three commands lumapi.py's own SimObject.getChildren uses;\n"
            "    2. getdata() with no arguments, documented as \"Returns names of\n"
            "       all objects with data\".\n"
            "  If both fail on your project, name the objects yourself with\n"
            "  --monitor; results are then read from those names directly and no\n"
            "  tree walk happens at all. Use the name getresult wants, e.g.\n"
            "  \"T_out\", \"FDTD\", \"FDTD::ports::port 1\".\n"
            "\n"
            "READING THE OUTPUT\n"
            "  getresult(name) lists result names as soon as the object EXISTS: a\n"
            "  freshly added port already lists neff, mode profiles, loss and\n"
            "  TE polarization fraction, and a freshly added FDTD region lists\n"
            "  x, y, z, status. haveresult(name) is what tells you data is\n"
            "  actually there; it is printed for every object.\n"
            "\n"
            "  Sweeps are listed separately - they come from getsweepresult(),\n"
            "  not getresult(). With --monitor they are skipped unless\n"
            "  --include-sweeps is given.\n"
            "\n"
            "  Array contents are never printed, only dtype and shape.\n"
            "\n"
            "EXIT CODES\n"
            "  0 results found   1 no results (in the named objects, with --monitor)\n"
            "  2 usage or environment error\n"
            "  3 a requested --monitor or --result does not exist\n"
            "  4 a requested dataset is listed but could not be transferred\n"
            "\n"
            "The project is opened read only in a hidden session (hide=True also\n"
            "suppresses every GUI pop-up). No solve, no save - but it does hold a\n"
            "license for as long as the script runs."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("project", help="path to a saved .fsp (or .lms with --product MODE)")
    parser.add_argument(
        "--monitor", action="append", metavar="NAME", default=[],
        help="restrict to this object name; repeatable. Skips tree enumeration. "
             "A name that does not exist is an error (exit 3).")
    parser.add_argument(
        "--result", action="append", metavar="NAME", default=[],
        help="fetch this result to report its dtype and shape; repeatable. With "
             "--monitor every named object must list it; without, it is fetched from "
             "every object that lists it (and, with --include-sweeps, every sweep). A "
             "result that does not exist is an error (exit 3).")
    parser.add_argument("--fetch", action="store_true",
                        help="fetch EVERY displayed result of the objects in scope (at most "
                             "%d names per object) to report dtypes and shapes; expensive "
                             "without --monitor" % MAX_RESULTS)
    parser.add_argument("--include-sweeps", action="store_true",
                        help="also fetch sweep/optimization result datasets "
                             "(only those named by --result when it is given)")
    parser.add_argument("--json", action="store_true", dest="as_json",
                        help="machine readable report on stdout")
    parser.add_argument("--product", default="FDTD", choices=sorted(PRODUCTS),
                        help="session class to open with (default: FDTD)")
    parser.add_argument("--install", metavar="ROOT",
                        help="Lumerical install root (the directory containing api/python)")
    parser.add_argument("--lumapi", help="explicit path to lumapi.py")
    return parser


def open_session(lumapi, product, project):
    """lumapi.FDTD(filename=..., hide=True). Caller owns the close()."""
    session_cls = getattr(lumapi, product, None)
    if session_cls is None:
        die("lumapi has no %s session class" % product)
    try:
        # Forward slashes: Lumerical's load() accepts them on Windows.
        return session_cls(filename=project.as_posix(), hide=True)
    except Exception as exc:
        die("cannot open %s: %s: %s\n"
            "       a license or a running-instance conflict looks exactly like "
            "this; check that no other headless session is open."
            % (project.as_posix(), type(exc).__name__, exc))


def gather(session, args, numpy, errors):
    """Everything that needs the live session. Returns the report dict."""
    version, _ = try_call(session.version, default="unknown")
    layout, _ = try_call(session.layoutmode, default=0.0)
    any_result, _ = try_call(session.haveresult, default=0.0)
    any_sweep, _ = try_call(session.havesweepresult, default=0.0)
    warn("version: %s" % str(version).strip())

    missing = {"monitors": [], "results": [], "suggestions": {}}
    wanted_results = list(dict.fromkeys(args.result))
    if args.monitor:
        requested = list(dict.fromkeys(args.monitor))  # de-duplicate, keep order
        names = [name for name in requested if object_exists(session, name)]
        missing["monitors"] = [name for name in requested if name not in names]
        duplicates = []
        if missing["monitors"]:
            # Names only, and only on the failure path: enough to suggest a fix.
            known = [relative_name(object_id)[0] for object_id in walk_objects(session, errors)]
            for name in missing["monitors"]:
                missing["suggestions"][name] = difflib.get_close_matches(name, known, n=5, cutoff=0.5)
    else:
        ids = walk_objects(session, errors)
        # groupscope is back at ROOT_SCOPE here, so name based lookups resolve
        # from the root - select/selectall and friends are scope relative.
        names, duplicates = [], []
        for object_id in ids:
            name, duplicate_index = relative_name(object_id)
            if duplicate_index is not None:
                duplicates.append(name)
            if name not in names:
                names.append(name)
        for name in objects_with_data(session, errors):
            plain, _ = relative_name(name)
            if plain not in names:
                names.append(plain)  # getdata() saw it but the walk did not

    # ---- listing: names only, no dataset leaves the application ------------
    entries = collect(session, names, errors, wanted_results)
    # Sweep names are a cheap listing; with --monitor they are unrelated to the
    # question unless asked for.
    sweeps_listed = bool(args.include_sweeps or not args.monitor)
    sweeps = collect_sweeps(session, errors, wanted_results) if sweeps_listed else []

    if args.monitor:
        # Every named object must list every requested result. A sweep result of
        # the same name does not satisfy a request made of a monitor.
        missing["results"] = [(entry["name"], result)
                              for entry in entries for result in entry["missing_results"]]
    else:
        # Without --monitor a result must exist on at least one object (or, with
        # --include-sweeps, in at least one sweep).
        in_a_sweep = {result for sweep in sweeps for result in sweep["selected_results"]} \
            if args.include_sweeps else set()
        missing["results"] = [(None, result) for result in wanted_results
                              if result not in in_a_sweep
                              and all(result in entry["missing_results"] for entry in entries)]
    for entry in entries:
        del entry["missing_results"]

    # ---- fetching: only what was asked for, and only if all of it exists ----
    not_found = bool(missing["monitors"] or missing["results"])
    fetch_objects = (args.fetch or bool(wanted_results)) and not not_found
    fetch_sweep_data = args.include_sweeps and not not_found
    attempted, failed_transfers = [], []
    if fetch_objects:
        tried, bad = fetch_results(session, entries, numpy, only=wanted_results)
        attempted += tried
        failed_transfers += bad
    if fetch_sweep_data:
        tried, bad = fetch_sweeps(session, sweeps, numpy, only=wanted_results)
        attempted += tried
        failed_transfers += bad
        if wanted_results and not tried:
            errors.append("--include-sweeps: no sweep lists %s; nothing was fetched from sweeps"
                          % ", ".join(repr(r) for r in wanted_results))
    for entry in entries + sweeps:
        entry.pop("selected_results", None)

    # A request is unmet when a result named with --result failed to transfer or
    # was never attempted, or when a --fetch / --include-sweeps run transferred
    # nothing at all. Under --fetch some listed names are dataset members rather
    # than fetchable results, so individual failures there are reported but do
    # not fail the run while anything else came across.
    never_transferred = []
    if not not_found and wanted_results:
        tried_names = {result for _owner, result in attempted}
        never_transferred = [r for r in wanted_results if r not in tried_names]
    failed_requested = [pair for pair in failed_transfers if pair[1] in wanted_results]
    request_unmet = bool(failed_requested or never_transferred
                         or (attempted and len(failed_transfers) == len(attempted)))
    for name in sorted(set(duplicates)):
        errors.append("%s: the tree reported a #N duplicate specifier for this "
                      "name; %s" % (name, DUPLICATE_NOTE))
    return {
        "project": "",  # filled in by the caller
        "product": args.product,
        "version": str(version).strip(),
        "layout_mode": bool(as_number(layout)),
        "any_result": int(as_number(any_result)),
        "any_sweep_result": int(as_number(any_sweep)),
        "objects_only": not fetch_objects,
        "fetched": {"objects": fetch_objects, "results": wanted_results,
                    "sweeps": fetch_sweep_data},
        "requested_monitors": list(args.monitor),
        "missing": missing,
        "failed": {"transfers": failed_transfers, "never_transferred": never_transferred,
                   "attempted": len(attempted), "request_unmet": request_unmet},
        "objects": entries,
        "sweeps_listed": sweeps_listed,
        "sweeps": sweeps,
        "errors": errors,
    }


def exit_code(report):
    """0 results found, 1 none, 3 a requested monitor or result is absent,
    4 a requested dataset could not be transferred."""
    if report["missing"]["monitors"] or report["missing"]["results"]:
        return EXIT_NOT_FOUND
    if report["failed"]["request_unmet"]:
        return EXIT_FETCH_FAILED
    found = any(entry.get("haveresult") for entry in report["objects"])
    if not report["requested_monitors"]:
        # Whole-project question: sweeps and the global flag count too. With
        # --monitor only the named objects answer it - a sweep that happens to
        # hold results does not make an empty monitor a success.
        found = (found or bool(report["any_result"])
                 or any(sweep.get("results") for sweep in report["sweeps"]))
    return EXIT_OK if found else EXIT_NO_RESULTS


def report_emptiness(report, monitors):
    """Explain a result-free project on stderr, then return the exit code."""
    warn()
    if monitors:
        warn("the named object(s) hold no results - the project has not been run, was "
             "saved from layout mode after a run, or these objects recorded nothing.")
    else:
        warn("project has no results - it has not been run, or was saved from "
             "layout mode after a run.")
    if report["layout_mode"]:
        warn("layoutmode() returned 1: this project is in LAYOUT mode. "
             "switchtolayout() discards results, and saving after that stores a "
             "project holding none.")
    if not report["any_result"]:
        warn("haveresult() with no arguments also returned 0, so no object in "
             "the project holds any result at all.")
    if monitors:
        warn("only these names were queried: %s. Drop --monitor to enumerate the "
             "whole tree." % ", ".join(monitors))
    return EXIT_NO_RESULTS


def main(argv=None):
    configure_streams()
    args = build_parser().parse_args(argv)

    project = Path(args.project).expanduser()
    if not project.is_file():
        die("no such project file: %s" % project.as_posix())
    expected = PRODUCTS[args.product]
    if project.suffix.lower() != expected:
        # lumapi's constructor feval()s a .lsf/.lsfx filename instead of loading
        # it, so a script argument would be EXECUTED.
        die("--product %s expects a %s project, got %s (a .lsf argument would be "
            "EXECUTED, not inspected)" % (args.product, expected, project.suffix))
    project = project.resolve()

    try:
        import numpy
    except ImportError:
        die("numpy is required (lumapi imports it too); pip install numpy")

    try:
        install = resolve_install(install=args.install, lumapi=args.lumapi)
        lumapi_path = install.lumapi
    except InstallError as error:
        die(str(error))
    warn("install: " + install.describe())
    warn("lumapi:  " + lumapi_path.as_posix())
    lumapi = load_lumapi(lumapi_path)

    errors = []
    session = open_session(lumapi, args.product, project)
    try:
        report = gather(session, args, numpy, errors)
    finally:
        # Always release the license, including on KeyboardInterrupt.
        try_call(session.close)
    report["project"] = project.as_posix()

    if args.as_json:
        json.dump(report, sys.stdout, indent=1, default=str)
        sys.stdout.write("\n")
    else:
        render_text(report, sys.stdout)

    code = exit_code(report)
    if code == EXIT_NOT_FOUND:
        for name in report["missing"]["monitors"]:
            warn("error: no object named %r in %s" % (name, project.as_posix()))
        for name, result in report["missing"]["results"]:
            warn("error: %s has no result %r" % (
                repr(name) if name else "no object in the project", result))
        warn("nothing was fetched. List what exists with: "
             "python scripts/inspect_results.py \"%s\"" % project.as_posix())
    elif code == EXIT_FETCH_FAILED:
        for owner, result in report["failed"]["transfers"]:
            warn("error: %s: %r is listed but could not be transferred" % (owner, result))
        for result in report["failed"]["never_transferred"]:
            warn("error: %r was requested but no transfer of it was attempted" % result)
        warn("the request was not met. A name that getresult(name) lists can be a member "
             "of another dataset rather than a result; list the owner's results and index "
             "the dataset that carries it.")
    elif code == EXIT_NO_RESULTS:
        return report_emptiness(report, args.monitor)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
