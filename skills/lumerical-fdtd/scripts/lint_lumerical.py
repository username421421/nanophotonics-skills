#!/usr/bin/env python3
"""Lint Lumerical automation Python against the installed application's vocabulary.

Catches the failure mode that costs the most time: a property name, material
name or script command that looks right, is accepted by the linter in your head,
and then raises `LumApiError` or - worse - is silently ignored halfway through a
two hour solve.

Checks performed:
  property  every literal name passed to set/setnamed/getnamed, every
            `properties=OrderedDict([...])` key and every constructor keyword
            exists; where the object type can be inferred - an add* constructor,
            a set() straight after one, or setnamed() on a name this file
            created (or "FDTD") - the name must be a property of THAT type
  material  every literal `material` value is in the installed material database
            (`<Object defined dielectric>` and similar angle-bracket forms pass)
  command   every `session.<name>(...)` call is a real script command

What it cannot check: names built at run time, objects loaded from an existing
project, whether a property is active in the object's current state, values,
ordering, or physics. When the object type cannot be inferred a property is
only checked against the union of all object types, and anything uncertain is
reported as a warning rather than an error.

Vocabulary comes from `references/generated/fdtd-objects.json` (produced by
`scripts/lum_introspect.py`, FDTD only) and from ONE resolved installation: its
`docs.json` supplies the command list and its `lumapi.py` the constructor
allowlist. Select it with --install (or --docs), else LUMERICAL_HOME, else
automatic discovery; an invalid selection is an error, never a fallback.

The property and material lists are those of the build named in the JSON file.
Every run compares that build with the resolved installation and reports the
outcome ("name lists:" in the text output, `vocabulary.matches_install` in
--json). When they differ, a name that exists only in the newer build is
reported as unknown and one that was removed passes: regenerate the lists with
`scripts/lum_introspect.py` before trusting either answer.

Usage:
    python scripts/lint_lumerical.py build_device.py
    python scripts/lint_lumerical.py src/*.py --json
    python scripts/lint_lumerical.py build_device.py --session-var fdtd
    python scripts/lint_lumerical.py build_device.py --install "<install root>"

Exit codes: 0 clean, 1 errors found, 2 could not run (including an invalid
--install/--docs path or an invalid LUMERICAL_HOME).
"""

from __future__ import annotations

import argparse
import ast
import difflib
import glob as _glob
import json
import re
import sys
from pathlib import Path

# -I, -P and PYTHONSAFEPATH drop the script directory from sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lumerical_install import (  # noqa: E402
    InstallError, InstallNotFound, dictionary_build, dictionary_match, dictionary_note,
    resolve_install)

SKILL_ROOT = Path(__file__).resolve().parents[1]
GENERATED = SKILL_ROOT / "references" / "generated" / "fdtd-objects.json"

# Methods whose first string argument is an object name and second is a property.
NAME_FIRST = {"setnamed", "getnamed", "addnamed"}
# Methods whose first string argument is a property of the SELECTED object.
SELECTED_FIRST = {"set", "get"}
# Methods whose first string argument is a property name with no object context.
# setglobalsource/setglobalmonitor take (property, value) - no object name.
PROP_FIRST = {"addproperty", "setglobalsource", "setglobalmonitor",
              "getglobalsource", "getglobalmonitor"}
# lumapi methods that are not Lumerical script commands.
LUMAPI_ONLY = {
    "eval", "getv", "putv", "close", "getObjectById", "getObjectBySelection",
    "getAllSelectedObjects", "results", "version",
}
# Values that are legal for `material` but are not database entries.
MATERIAL_LITERAL_RE = re.compile(r"^\s*<.*>\s*$")

# Only commands in lumapi's own `addScriptCommands` allowlist are bound through
# appCallWithConstructor, which is what accepts `properties=` and keyword
# arguments. Everything else is bound to plain appCall and takes positional
# arguments only, so `adddipole(properties=...)` raises TypeError at runtime.
# Parsed from the resolved installation's lumapi.py; this hardcoded set of the
# known exceptions is used only when that file is not available.
KNOWN_NON_CONSTRUCTORS = {
    "adddipole", "addsweep", "addsweepparameter", "addsweepresult", "addtogroup",
    "addmaterial", "addmaterialproperties", "addjob", "addattribute", "addtolibrary",
    "add2visualizer", "adddope", "adddiffusion",
}

# Session calls after which the object selected by the last add* is still the
# selected object. Any other call - select, groupscope, delete, eval, a helper
# that receives the session - may change the selection, so the tracked type is
# dropped rather than guessed.
KEEPS_SELECTION = {
    "set", "get", "setnamed", "getnamed", "getnamednumber", "getnumber", "haveproperty",
    "setglobalsource", "setglobalmonitor", "getglobalsource", "getglobalmonitor",
    "setmaterial", "getmaterial", "putv", "getv", "save", "version",
    "adduserprop", "addanalysisprop", "addanalysisresult", "updatesourcemode",
}
# The solver region cannot be renamed, so this name always means this type.
FIXED_NAMES = {"FDTD": "addfdtd"}

_KEEP = "keep"
_UNKNOWN = "unknown"


def die(msg):
    print("error: " + msg, file=sys.stderr)
    raise SystemExit(2)


def parse_constructor_allowlist(lumapi_path):
    """The add* commands that accept properties=/kwargs, or None if unreadable."""
    try:
        src = Path(lumapi_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    match = re.search(r"addScriptCommands\s*=\s*\[(.*?)\]", src, re.S)
    if match:
        return set(re.findall(r"'([a-z0-9]+)'", match.group(1)))
    return None


class Vocabulary:
    """Everything the checks compare against, from one dictionary and one install."""

    def __init__(self, data, commands=(), constructor_allowlist=None, meta=None):
        self.properties = set()      # every property of any built-in object type
        self.prop_owner = {}         # property -> add* commands whose object has it
        self.object_props = {}       # add* command -> its object's properties
        self.object_type = {}        # add* command -> type name the application reports
        self.object_category = {}    # add* command -> solver/structure/source/monitor/group
        for command, entry in data["objects"].items():
            props = entry.get("properties", [])
            if props and command.startswith("add"):
                self.object_props[command] = set(props)
                self.object_type[command] = entry.get("type") or command
                self.object_category[command] = entry.get("category") or ""
            for prop in props:
                self.properties.add(prop)
                self.prop_owner.setdefault(prop, []).append(command)
        # Global source and global monitor properties live on the solver object with a
        # `global source ` / `global monitor ` prefix; setglobalsource takes them bare.
        self.global_props = {"source": set(), "monitor": set()}
        for prop in list(self.properties):
            for which in ("source", "monitor"):
                prefix = "global %s " % which
                if prop.startswith(prefix):
                    self.global_props[which].add(prop[len(prefix):])
        self.materials = set(data.get("materials", []))
        self.commands = set(commands)
        self.constructor_allowlist = constructor_allowlist
        self.meta = dict(meta or data.get("meta", {}))

    @property
    def non_constructors(self):
        """add* commands bound to plain appCall: positional arguments only."""
        if self.constructor_allowlist is None:
            return set(KNOWN_NON_CONSTRUCTORS)
        return {c for c in (self.commands | KNOWN_NON_CONSTRUCTORS)
                if c.startswith("add") and c not in self.constructor_allowlist}


def load_vocabulary(install=None, generated=GENERATED):
    """Build the vocabulary from the generated dictionary and ONE installation.

    `install` is a resolved `_lumerical_install.Install`, or None when nothing
    was selected and none was found; the command check is then skipped and the
    constructor allowlist falls back to the built-in list. Both conditions are
    recorded in `meta` and printed.
    """
    generated = Path(generated)
    if not generated.is_file():
        die(
            "no property dictionary at %s\n"
            "       run: python scripts/lum_introspect.py" % generated
        )
    with generated.open(encoding="utf-8") as handle:
        data = json.load(handle)

    commands, allowlist = set(), None
    docs_path = install.optional("docs") if install is not None else None
    lumapi_path = install.optional("lumapi") if install is not None else None
    if docs_path is not None:
        try:
            with Path(docs_path).open(encoding="utf-8") as handle:
                commands = set(json.load(handle))
        except (OSError, ValueError) as exc:
            die("cannot read docs.json at %s: %s" % (docs_path, exc))
    if lumapi_path is not None:
        allowlist = parse_constructor_allowlist(lumapi_path)

    meta = dict(data["meta"])
    meta["install"] = str(install.root) if install is not None and install.root else None
    meta["install_line"] = install.describe() if install is not None else None
    meta["selected_by"] = install.selected_by if install is not None else None
    meta["docs"] = str(docs_path) if docs_path else None
    meta["lumapi"] = str(lumapi_path) if lumapi_path else None
    meta["constructor_allowlist"] = "lumapi.py" if allowlist is not None else "built-in fallback"
    # The name lists describe one build; say whether it is the resolved one.
    release = install.release if install is not None else {}
    meta["dictionary_build"] = dictionary_build(data["meta"])
    meta["install_release"] = release.get("release")
    meta["install_build"] = release.get("build")
    meta["matches_install"] = dictionary_match(data["meta"], install)
    meta["dictionary_note"] = dictionary_note(data["meta"], install)
    return Vocabulary(data, commands, allowlist, meta)


def suggest(name, universe, cutoff=0.72):
    matches = difflib.get_close_matches(name, sorted(universe), n=3, cutoff=cutoff)
    return matches


def literal(node):
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def literal_pairs(value):
    """(key node, value node) pairs of `properties={...}` or OrderedDict([(k, v), ...])."""
    if isinstance(value, ast.Dict):
        return [(k, v) for k, v in zip(value.keys, value.values) if k is not None]
    pairs = []
    if isinstance(value, ast.Call) and value.args and isinstance(value.args[0], (ast.List, ast.Tuple)):
        for element in value.args[0].elts:
            if isinstance(element, ast.Tuple) and len(element.elts) == 2:
                pairs.append((element.elts[0], element.elts[1]))
    return pairs


class Visitor(ast.NodeVisitor):
    """Walks one file in execution order, tracking which object is selected.

    `current` is the set of add* commands that could have created the selected
    object, or None when that is not known. It is set by an add* constructor
    and dropped by anything that might change the selection, by entering a
    function (the caller's selection is unknown) and by leaving a branch or
    loop that changed it.
    """

    def __init__(self, path, session_vars, vocab, custom_props=(), created_names=()):
        self.path = path
        self.session_vars = session_vars
        self.vocab = vocab
        self.properties = vocab.properties
        self.prop_owner = vocab.prop_owner
        self.materials = vocab.materials
        self.commands = vocab.commands
        # Properties the script itself creates on analysis/structure groups.
        self.custom_props = set(custom_props)
        self.non_constructors = vocab.non_constructors
        # Object names this file creates. "FDTD" is always the solver region.
        self.created_names = set(created_names) | set(FIXED_NAMES)
        # Literal object name -> add* commands that created an object of that name.
        self.names = {name: {command} for name, command in FIXED_NAMES.items()
                      if command in vocab.object_props}
        self.current = None
        self.reporting = True
        self.findings = []

    def run(self, tree):
        """Two passes: the first only learns which names this file creates, so a
        setnamed() in one function can be checked against an add* in another."""
        for reporting in (False, True):
            self.reporting = reporting
            self.current = None
            self.visit(tree)
        self.findings.sort(key=lambda finding: finding["line"])
        return self.findings

    def report(self, node, level, kind, message, fix=None):
        if not self.reporting:
            return
        self.findings.append(
            {
                "file": str(self.path),
                "line": getattr(node, "lineno", 0),
                "level": level,
                "kind": kind,
                "message": message,
                "fix": fix,
            }
        )

    # ---- selection tracking ------------------------------------------------

    def is_session_call(self, func):
        """`fdtd.addrect(...)` or `self.fdtd.addrect(...)` -> ('fdtd', 'addrect')."""
        if not isinstance(func, ast.Attribute):
            return None
        if isinstance(func.value, ast.Name):
            owner = func.value.id
        elif isinstance(func.value, ast.Attribute):
            owner = func.value.attr
        else:
            return None
        if self.session_vars and owner not in self.session_vars:
            return None
        return owner, func.attr

    def types_of(self, name):
        """add* commands that created the object called `name`, or None."""
        if name in self.names:
            return frozenset(self.names[name])
        tail = name.rsplit("::", 1)[-1]
        if "::" in name and tail in self.names:
            return frozenset(self.names[tail])
        return None

    def call_effect(self, node):
        """What one call does to the selection: _KEEP, _UNKNOWN or the new types."""
        target = self.is_session_call(node.func)
        if target is None:
            # A helper that receives the session may add or select anything.
            passed = list(node.args) + [keyword.value for keyword in node.keywords]
            if any(isinstance(arg, ast.Name) and arg.id in self.session_vars for arg in passed):
                return _UNKNOWN
            return _KEEP
        method = target[1]
        if method in KEEPS_SELECTION:
            return _KEEP
        if method in self.vocab.object_props:
            return frozenset({method})
        if method == "select" and node.args and literal(node.args[0]) is not None:
            return self.types_of(literal(node.args[0])) or _UNKNOWN
        return _UNKNOWN

    def changes_selection(self, statements):
        return any(isinstance(sub, ast.Call) and self.call_effect(sub) != _KEEP
                   for statement in statements for sub in ast.walk(statement))

    def visit_scope(self, node):
        saved, self.current = self.current, None
        self.generic_visit(node)
        self.current = saved

    visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = visit_ClassDef = visit_scope

    def visit_branches(self, node, headers, bodies, loop=False):
        for header in headers:
            if header is not None:
                self.visit(header)
        before = self.current
        changes = self.changes_selection([s for body in bodies for s in body])
        for body in bodies:
            # A loop body that changes the selection starts its second pass
            # with whatever the first pass left selected.
            self.current = None if (loop and changes) else before
            for statement in body:
                self.visit(statement)
        self.current = None if changes else before

    def visit_If(self, node):
        self.visit_branches(node, [node.test], [node.body, node.orelse])

    def visit_For(self, node):
        self.visit_branches(node, [node.iter], [node.body, node.orelse], loop=True)

    visit_AsyncFor = visit_For

    def visit_While(self, node):
        self.visit_branches(node, [node.test], [node.body, node.orelse], loop=True)

    def visit_Try(self, node):
        before = self.current
        for statement in node.body:
            self.visit(statement)
        changes = self.changes_selection(
            node.body + [s for handler in node.handlers for s in handler.body]
            + node.orelse + node.finalbody)
        for body in [handler.body for handler in node.handlers] + [node.orelse, node.finalbody]:
            # An exception can leave the body anywhere, so nothing carries over.
            self.current = None if changes else before
            for statement in body:
                self.visit(statement)
        self.current = None if changes else before

    visit_TryStar = visit_Try

    def visit_Match(self, node):
        self.visit_branches(node, [node.subject], [case.body for case in node.cases])

    def visit_Call(self, node):
        self.generic_visit(node)  # arguments are evaluated before the call acts
        target = self.is_session_call(node.func)
        if target is not None:
            owner, method = target
            self.check_call(node, owner, method)
        effect = self.call_effect(node)
        if effect == _UNKNOWN:
            self.current = None
        elif effect != _KEEP:
            self.current = effect

    # ---- checks ------------------------------------------------------------

    def describe_types(self, commands):
        return " or ".join("%s (%s)" % (self.vocab.object_type.get(c, c), c)
                           for c in sorted(commands))

    def check_property(self, node, name, context, target=None, commands=None):
        """`commands` is the inferred object type(s) of the target, when known."""
        if name in self.custom_props:
            return
        typed = sorted(c for c in (commands or ()) if c in self.vocab.object_props)
        if typed:
            own = set().union(*(self.vocab.object_props[c] for c in typed))
            if name in own:
                return
            if name in self.properties:
                # A real property, on the wrong kind of object.
                owners = sorted(c for c in set(self.prop_owner.get(name, []))
                                if c in self.vocab.object_props) or ["a library analysis group"]
                groups = all(self.vocab.object_category.get(c) == "group" for c in typed)
                self.report(
                    node, "warning" if groups else "error", "property",
                    "%r is not a property of %s in %s" % (name, self.describe_types(typed), context),
                    ("groups carry user-defined properties; confirm with session.getnamed('<object>')"
                     if groups else
                     "it belongs to: %s. List this type's properties with: "
                     "python scripts/lum_docs.py props %s" % (", ".join(owners[:8]), typed[0])))
                return
            universe = own
        else:
            if name in self.properties:
                return
            universe = self.properties
            # If the object was not created in this file it came from a loaded .fsp
            # template, so its type - and therefore its property set - is unknown here.
            if target is not None and target not in self.created_names:
                self.report(node, "warning", "property",
                            "cannot verify property %r on %r" % (name, target),
                            "%r is not created in this file, so its object type is unknown; "
                            "confirm with session.getnamed(%r)" % (target, target))
                return
        # Severity reflects confidence. A near-miss of a real name is almost always
        # a typo. A name with no neighbour is usually a custom analysis-group
        # property, or a property that only becomes active in a state this
        # dictionary was not generated in - report it, but do not fail the file.
        lowered = {p.lower(): p for p in universe}
        underscored = name.replace("_", " ")
        if "_" in name and underscored in universe:
            self.report(node, "error", "property",
                        "unknown property %r in %s" % (name, context),
                        "property names use spaces, not underscores: %r" % underscored)
            return
        if name.lower() in lowered:
            self.report(node, "error", "property",
                        "unknown property %r in %s" % (name, context),
                        "capitalisation differs; the application reports %r" % lowered[name.lower()])
            return
        hint = suggest(name, universe)
        if hint:
            self.report(node, "error", "property",
                        "unknown property %r in %s" % (name, context),
                        "closest known: " + ", ".join(repr(h) for h in hint))
            return
        self.report(node, "warning", "property",
                    "property %r in %s is not on any built-in object type" % (name, context),
                    "expected if this is a custom analysis-group property or is only active "
                    "in a state the dictionary was not generated in; verify with "
                    "session.getnamed('<object>')")

    def check_global_property(self, node, name, context, which):
        """setglobalsource/setglobalmonitor take the bare name of a solver-level
        `global source ...` / `global monitor ...` property."""
        known = self.vocab.global_props[which]
        if name in known or not known:
            return
        if name in self.properties:
            self.report(node, "error", "property",
                        "%r is not a global %s setting in %s" % (name, which, context),
                        "global %s settings: python scripts/lum_docs.py props addfdtd "
                        "--grep \"global %s\"" % (which, which))
            return
        hint = suggest(name, known)
        self.report(node, "error" if hint else "warning", "property",
                    "unknown global %s setting %r in %s" % (which, name, context),
                    ("closest known: " + ", ".join(repr(h) for h in hint)) if hint else None)

    def check_material(self, node, value):
        if MATERIAL_LITERAL_RE.match(value) or value in self.materials:
            return
        # Database names read "Si (Silicon) - Palik", so a bare "Silicon" or "Si"
        # is a substring hit long before it is a difflib hit.
        needle = value.strip().lower()
        hint = [m for m in sorted(self.materials) if needle and needle in m.lower()][:3]
        if not hint:
            hint = suggest(value, self.materials, cutoff=0.6)
        fix = ("closest installed material: " + ", ".join(repr(h) for h in hint)) if hint else (
            "run: python scripts/lum_docs.py materials --grep <name>"
        )
        self.report(node, "error", "material", "material %r is not in the installed database" % value, fix)

    def bind_name(self, name, commands):
        if name is not None and commands:
            self.names.setdefault(name, set()).update(commands)

    def check_call(self, node, owner, method):
        args = node.args
        strings = [literal(a) for a in args]
        context = "%s.%s()" % (owner, method)

        # Command existence. docs.json documents most commands but not all - a
        # real command such as `adddftmonitor` can be missing from it - so this
        # can only ever be a warning.
        if self.commands and method not in self.commands and method not in LUMAPI_ONLY:
            hint = suggest(method, self.commands)
            fix = ("closest documented command: " + ", ".join(repr(h) for h in hint)) if hint else None
            self.report(node, "warning", "command",
                        "%r is not in the installed docs.json command list" % method,
                        fix or "docs.json omits some real commands; confirm with hasattr(session, name)")

        # property position
        if method in SELECTED_FIRST and strings and strings[0] is not None:
            self.check_property(node, strings[0], context, commands=self.current)
            if strings[0] == "material" and len(strings) > 1 and strings[1] is not None:
                self.check_material(node, strings[1])
            if method == "set" and strings[0] == "name" and len(strings) > 1:
                self.bind_name(strings[1], self.current)
        elif method in ("setglobalsource", "setglobalmonitor",
                        "getglobalsource", "getglobalmonitor") and strings and strings[0] is not None:
            self.check_global_property(node, strings[0], context, method[len("setglobal"):])
        elif method in PROP_FIRST and strings and strings[0] is not None:
            self.check_property(node, strings[0], context)
        elif method in NAME_FIRST and len(strings) > 1 and strings[1] is not None:
            commands = self.types_of(strings[0]) if strings[0] is not None else None
            if strings[0] is not None:
                context = "%s.%s(%r, ...)" % (owner, method, strings[0])
            self.check_property(node, strings[1], context, target=strings[0], commands=commands)
            if strings[1] == "material" and len(strings) > 2 and strings[2] is not None:
                self.check_material(node, strings[2])
            if method == "setnamed" and strings[1] == "name" and len(strings) > 2:
                self.bind_name(strings[2], commands)

        # Commands outside lumapi's addScriptCommands allowlist are bound to plain
        # appCall, which takes positional arguments only. Passing properties= or any
        # keyword to one raises TypeError at runtime, not LumApiError.
        if (node.keywords and method.startswith("add")
                and self.non_constructors
                and method in self.non_constructors):
            self.report(
                node, "error", "constructor",
                "%s() does not accept keyword arguments" % method,
                "it is absent from lumapi's addScriptCommands allowlist, so it is bound "
                "to appCall (positional only); call %s() then set() each property in order"
                % method,
            )
            return

        if not method.startswith("add"):
            return
        # The constructor names its own object type, so its properties are
        # checked against that type and nothing else.
        own = frozenset({method}) if method in self.vocab.object_props else None
        for keyword in node.keywords:
            if keyword.arg == "properties":
                self.check_properties_mapping(keyword.value, owner, method, own)
            elif keyword.arg is not None:
                # kwargs form: lumapi tries the name with underscores as spaces,
                # then exactly as written.
                spaced = keyword.arg.replace("_", " ")
                valid = self.vocab.object_props[method] if own else self.properties
                if spaced not in valid and keyword.arg not in valid:
                    self.check_property(node, spaced, "%s.%s(%s=...)" % (owner, method, keyword.arg),
                                        commands=own)
                if keyword.arg == "name":
                    self.bind_name(literal(keyword.value), own)

    def check_properties_mapping(self, value, owner, method, own=None):
        if isinstance(value, ast.Dict):
            self.maybe_warn_unordered(value, owner, method)
        for key, val in literal_pairs(value):
            name = literal(key)
            if name is None:
                continue
            self.check_property(key, name, "%s.%s(properties=...)" % (owner, method), commands=own)
            if name == "material" and literal(val) is not None:
                self.check_material(val, literal(val))
            if name == "name":
                self.bind_name(literal(val), own)

    def maybe_warn_unordered(self, node, owner, method):
        self.report(
            node,
            "warning",
            "ordering",
            "%s.%s() uses a plain dict for properties" % (owner, method),
            "use collections.OrderedDict - properties are applied in iteration order and "
            "some are inactive until an earlier one is set",
        )


def discover_session_vars(tree):
    """Names bound to lumapi.FDTD(...)/MODE(...), including `with ... as name`."""
    found = set()

    def is_session_ctor(node):
        if not isinstance(node, ast.Call):
            return False
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in ("FDTD", "MODE", "DEVICE", "INTERCONNECT"):
            return True
        return isinstance(func, ast.Name) and func.id in ("FDTD", "MODE", "DEVICE", "INTERCONNECT")

    def bound_name(target):
        if isinstance(target, ast.Name):
            return target.id
        if isinstance(target, ast.Attribute):  # self.fdtd = lumapi.FDTD(...)
            return target.attr
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and is_session_ctor(node.value):
            found.update(name for name in map(bound_name, node.targets) if name)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if is_session_ctor(item.context_expr) and bound_name(item.optional_vars):
                    found.add(bound_name(item.optional_vars))
    return found


def discover_custom_props(tree):
    """Property names the script adds itself, e.g. addanalysisprop("resolution theta", ...).

    Analysis and structure groups carry user-defined properties that no built-in
    object type has, so they must not be reported as unknown.
    """
    found = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr in ("addanalysisprop", "addproperty", "adduserprop"):
            for arg in node.args[:1]:
                if literal(arg) is not None:
                    found.add(arg.value)
    return found


def discover_created_names(tree):
    """Object names this file creates, from set("name", X) and add*(name=X)."""
    found = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        args = node.args
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("set", "setnamed"):
            # set("name", "x")  /  setnamed("old", "name", "new")
            for i, arg in enumerate(args[:-1]):
                if literal(arg) == "name" and literal(args[i + 1]) is not None:
                    found.add(args[i + 1].value)
        for keyword in node.keywords:
            if keyword.arg == "name" and literal(keyword.value) is not None:
                found.add(keyword.value.value)
            if keyword.arg == "properties":
                for key, val in literal_pairs(keyword.value):
                    if literal(key) == "name" and literal(val) is not None:
                        found.add(val.value)
    return found


def lint_source(source, vocab, path="<string>", forced_session_vars=()):
    """Lint one file's text. Returns the list of findings."""
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return [{"file": str(path), "line": exc.lineno or 0, "level": "error", "kind": "syntax",
                 "message": "cannot parse: %s" % exc.msg, "fix": None}]

    session_vars = set(forced_session_vars) if forced_session_vars else discover_session_vars(tree)
    if not session_vars:
        # Fall back to conventional names so a helper module still gets checked.
        session_vars = {"fdtd", "sim", "session", "mode", "lum", "solver"}
    visitor = Visitor(path, session_vars, vocab,
                      discover_custom_props(tree), discover_created_names(tree))
    return visitor.run(tree)


def lint_file(path, vocab, forced_session_vars):
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as exc:
        return [{"file": str(path), "line": 0, "level": "error", "kind": "io",
                 "message": str(exc), "fix": None}]
    return lint_source(source, vocab, path, forced_session_vars)


def resolve_cli_install(args):
    """One installation per invocation. None only when nothing was selected and
    nothing is installed; an invalid selection stops the run."""
    try:
        return resolve_install(install=args.install, docs=args.docs)
    except InstallNotFound:
        return None
    except InstallError as error:
        die(str(error))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("paths", nargs="+", help="Python files to lint (globs allowed)")
    parser.add_argument("--install", metavar="ROOT",
                        help="Lumerical install root (the directory containing api/python); "
                             "docs.json and lumapi.py are both taken from it")
    parser.add_argument("--docs", help="explicit path to docs.json; when it sits inside an "
                                       "installation, lumapi.py is taken from the same one")
    parser.add_argument("--session-var", action="append", default=[],
                        help="treat this variable as a Lumerical session (repeatable)")
    parser.add_argument("--json", action="store_true", help="machine readable output")
    parser.add_argument("--strict", action="store_true",
                        help="treat warnings as errors (use in CI once a project is clean)")
    parser.add_argument("--max-findings", type=int, default=200)
    args = parser.parse_args(argv)

    vocab = load_vocabulary(resolve_cli_install(args))
    meta = vocab.meta

    files = []
    for raw in args.paths:
        matches = [Path(p) for p in _glob.glob(raw)] or [Path(raw)]
        files.extend(m for m in matches if m.suffix == ".py")
    if not files:
        die("no Python files matched " + " ".join(args.paths))

    findings = []
    for path in files:
        findings.extend(lint_file(path, vocab, args.session_var))

    if args.strict:
        for finding in findings:
            finding["level"] = "error"
    errors = [f for f in findings if f["level"] == "error"]
    warnings = [f for f in findings if f["level"] == "warning"]

    if args.json:
        print(json.dumps({
            "status": "fail" if errors else "pass",
            "vocabulary": {"product": meta["product"], "version": meta["version"],
                           "build": meta["dictionary_build"], "generated": meta["generated"],
                           "matches_install": meta["matches_install"],
                           "note": meta["dictionary_note"], "docs": meta["docs"]},
            "install": {"root": meta["install"], "selected_by": meta["selected_by"],
                        "release": meta["install_release"], "build": meta["install_build"],
                        "docs": meta["docs"], "lumapi": meta["lumapi"],
                        "constructor_allowlist": meta["constructor_allowlist"]},
            "files": [str(f) for f in files],
            "total_errors": len(errors),
            "total_warnings": len(warnings),
            "findings": findings[: args.max_findings],
            "findings_truncated": max(0, len(findings) - args.max_findings),
        }, indent=1))
        return 1 if errors else 0

    print("checked %d file(s) against the %s %s name lists (generated %s)"
          % (len(files), meta["product"], meta["version"], meta["generated"]))
    if meta["selected_by"] is None:
        print("install: none found - command names were not checked")
    else:
        print("install: " + meta["install_line"])
        print("  docs.json: %s" % (meta["docs"] or "not available - command names were not checked"))
        print("  constructor allowlist: %s" % (
            meta["lumapi"] or "built-in fallback (no lumapi.py in the selected installation)"))
    print("%sname lists: %s" % ("WARNING - " if meta["matches_install"] is False else "",
                                meta["dictionary_note"]))
    if not findings:
        print("clean - no unknown properties, materials or commands")
        return 0
    for finding in findings[: args.max_findings]:
        print("%s:%d: %s: %s" % (finding["file"], finding["line"], finding["level"], finding["message"]))
        if finding["fix"]:
            print("    -> " + finding["fix"])
    extra = len(findings) - args.max_findings
    if extra > 0:
        print("... %d more (raise --max-findings)" % extra)
    print("%d error(s), %d warning(s)" % (len(errors), len(warnings)))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
