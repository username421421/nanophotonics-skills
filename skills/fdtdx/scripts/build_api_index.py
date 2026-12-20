#!/usr/bin/env python3
"""Index the public FDTDX API of one source tree for offline lookup.

Run by ``refresh_snapshot.py`` with an interpreter that has the FDTDX
dependencies and ``PYTHONPATH`` pointing at the source tree. The package is
imported, never run: no simulation objects are constructed.

The index lists every name in ``fdtdx.__all__`` under ``entries``. A class entry
carries its ``fields`` and a ``members`` list of ``{"name", "ref"}``; ``ref`` is a
key of the top-level ``members`` table, where each method or property is stored
once however many classes inherit it.
"""

from __future__ import annotations

import argparse
import atexit
import importlib
import importlib.metadata
import inspect
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

PACKAGE = "fdtdx"
SOURCE_LABEL = "doc/package-src"


def safe_signature(obj: Any) -> str:
    target = obj.__init__ if inspect.isclass(obj) else obj
    try:
        return str(inspect.signature(target))
    except (TypeError, ValueError):
        return ""


def safe_source(obj: Any, source_root: Path) -> tuple[str, int | None]:
    """File (relative to ``source_root``) and line of ``obj``; empty outside the source tree.

    Paths of dependencies are left out on purpose: they would record the layout of
    the machine that built the index.
    """
    try:
        path = Path(inspect.getsourcefile(obj) or inspect.getfile(obj)).resolve()
        path_text = path.relative_to(source_root.resolve()).as_posix()
    except (TypeError, OSError, ValueError):
        return "", None
    try:
        line = inspect.getsourcelines(obj)[1]
    except (TypeError, OSError):
        line = None
    return path_text, line


def kind_of(obj: Any) -> str:
    if inspect.isclass(obj):
        return "class"
    if inspect.iscoroutinefunction(obj):
        return "async-function"
    if inspect.isfunction(obj) or inspect.ismethod(obj) or inspect.isbuiltin(obj):
        return "function"
    if isinstance(obj, type(None)):
        return "none"
    return "alias" if getattr(obj, "__module__", "").startswith("fdtdx") else "value"


def safe_repr(value: Any) -> str:
    try:
        return repr(value)
    except (RecursionError, RuntimeError, ValueError):
        return f"<{type(value).__module__}.{type(value).__qualname__}>"


def is_field_descriptor(value: Any) -> bool:
    """True for pytreeclass/FDTDX field descriptors, which carry a ``default`` attribute."""
    return type(value).__name__ == "Field" and hasattr(value, "default")


def field_default(value: Any) -> tuple[str, bool]:
    """Return ``(default text, required)`` for a TreeClass field descriptor."""
    default = value.default
    text = safe_repr(default)
    if text.strip("()").rstrip(",").upper() == "NULL":
        return "", True
    return text, False


def class_fields(cls: type) -> list[dict[str, Any]]:
    fields: dict[str, dict[str, Any]] = {}
    for base in reversed(cls.__mro__):
        for name, annotation in getattr(base, "__annotations__", {}).items():
            if name.startswith("_"):
                continue
            default = ""
            required = False
            try:
                value = inspect.getattr_static(cls, name)
                if is_field_descriptor(value):
                    # TreeClass fields keep the user-facing default on the descriptor.
                    default, required = field_default(value)
                else:
                    default = safe_repr(value)
            except AttributeError:
                required = True
            fields[name] = {
                "name": name,
                "annotation": inspect.formatannotation(annotation),
                "default": default,
                "required": required,
                "defined_in": f"{base.__module__}.{base.__qualname__}",
            }
    return list(fields.values())


def intern_member(table: dict[str, dict[str, Any]], record: dict[str, Any]) -> str:
    """Store ``record`` once in ``table`` and return its key."""
    base = f"{record['module']}:{record['qualname']}"
    key, serial = base, 1
    while key in table and table[key] != record:
        serial += 1
        key = f"{base}#{serial}"
    table[key] = record
    return key


def public_members(cls: type, source_root: Path, table: dict[str, dict[str, Any]]) -> list[dict[str, str]]:
    members: list[dict[str, str]] = []
    for name in sorted(dir(cls), key=str.lower):
        if name.startswith("_") or name in {"at"}:
            continue
        try:
            raw = inspect.getattr_static(cls, name)
            value = getattr(cls, name)
        except Exception:
            continue
        if isinstance(raw, property):
            target = raw.fget
            member_kind = "property"
        elif isinstance(raw, (classmethod, staticmethod)):
            target = raw.__func__
            member_kind = "class-method" if isinstance(raw, classmethod) else "static-method"
        elif callable(value):
            target = value
            member_kind = "method"
        else:
            continue
        source, line = safe_source(target, source_root)
        record = {
            "kind": member_kind,
            "signature": safe_signature(value),
            "doc": inspect.getdoc(value) or "",
            "module": getattr(target, "__module__", "") or "",
            "qualname": getattr(target, "__qualname__", name),
            "source": source,
            "line": line,
        }
        members.append({"name": name, "ref": intern_member(table, record)})
    return members


def build_index(source_root: Path, source_commit: str, package_version: str = "") -> dict[str, Any]:
    # tidy3d writes its config on import; keep that in a directory that is removed again.
    temp_base = tempfile.mkdtemp(prefix="fdtdx-skill-api-")
    atexit.register(shutil.rmtree, temp_base, ignore_errors=True)
    os.environ.setdefault("TIDY3D_BASE_DIR", temp_base)
    package = importlib.import_module(PACKAGE)
    package_file = Path(package.__file__ or "").resolve()
    if source_root.resolve() not in package_file.parents:
        raise SystemExit(
            f"error: imported {PACKAGE} from {package_file}, which is outside {source_root.resolve()}; "
            "the index would not describe the requested source tree"
        )
    member_table: dict[str, dict[str, Any]] = {}
    entries: list[dict[str, Any]] = []
    for name in sorted(getattr(package, "__all__", []), key=str.lower):
        obj = getattr(package, name)
        source, line = safe_source(obj, source_root)
        entry: dict[str, Any] = {
            "name": name,
            "qualified_name": f"{PACKAGE}.{name}",
            "kind": kind_of(obj),
            "signature": safe_signature(obj),
            "doc": inspect.getdoc(obj) or "",
            "module": getattr(obj, "__module__", ""),
            "qualname": getattr(obj, "__qualname__", name),
            "source": source,
            "line": line,
        }
        if inspect.isclass(obj):
            entry["fields"] = class_fields(obj)
            entry["members"] = public_members(obj, source_root, member_table)
        entries.append(entry)

    if not package_version:
        try:
            package_version = importlib.metadata.version(PACKAGE)
        except importlib.metadata.PackageNotFoundError:
            package_version = "unknown"
    return {
        "metadata": {
            "package": PACKAGE,
            "version": package_version,
            "export_count": len(entries),
            "source_root": SOURCE_LABEL,
            "source_commit": source_commit,
        },
        "entries": entries,
        "members": dict(sorted(member_table.items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-root", type=Path, required=True, help="directory that contains the fdtdx package")
    parser.add_argument("--source-commit", default="", help="commit of that source tree, recorded in the index")
    parser.add_argument(
        "--package-version",
        default="",
        help="version to record, normally the one in the tree's pyproject.toml (default: distribution metadata)",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    index = build_index(args.source_root, args.source_commit, args.package_version)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(index, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {index['metadata']['export_count']} API entries to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
