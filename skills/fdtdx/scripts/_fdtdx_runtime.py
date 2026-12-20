"""Runtime-provenance and class-introspection helpers shared by the FDTDX skill scripts.

Nothing here imports FDTDX or JAX. Callers pass the already imported module or class,
so these helpers never construct simulation objects and never start a solve.
"""

from __future__ import annotations

import ast
import importlib.metadata
import inspect
import json
import re
import subprocess
import typing
from pathlib import Path
from typing import Any

UNKNOWN = "unknown"
UNDECLARED = "undeclared"
REQUIRED = "required"
#: ``repr`` of the sentinel pytreeclass stores for a field that has no default.
NULL_REPRS = {"null", "NULL"}
MAX_DEFAULT_CHARS = 120
FIELD_LINE_RE = re.compile(r"^(\s+)([A-Za-z_]\w*)\s*:(?!:)")


# --------------------------------------------------------------------------- provenance


def _git(root: Path, *args: str, timeout: float = 5.0) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip()


def git_provenance(module_file: Path | str) -> dict[str, str]:
    """Return the commit of the Git work tree that tracks ``module_file``.

    The result is empty when the file is not tracked. A package installed into a
    virtual environment that merely sits inside some project repository is
    untracked there, so the project's commit is never reported as FDTDX's commit.
    """
    try:
        module_file = Path(module_file).resolve()
    except OSError:
        return {}
    for parent in module_file.parents:
        if not (parent / ".git").exists():
            continue
        relative = module_file.relative_to(parent).as_posix()
        if not _git(parent, "ls-files", "--error-unmatch", "--", relative):
            return {}
        commit = _git(parent, "rev-parse", "HEAD")
        if not commit:
            return {}
        info = {"commit": commit, "root": str(parent)}
        describe = _git(parent, "describe", "--tags", "--always", "--dirty")
        if describe:
            info["describe"] = describe
        return info
    return {}


def distribution_provenance(name: str = "fdtdx") -> dict[str, Any]:
    """Read version and PEP 610 ``direct_url.json`` provenance of an installed distribution."""
    info: dict[str, Any] = {"found": False, "version": UNKNOWN, "commit": UNKNOWN, "editable": None}
    try:
        distribution = importlib.metadata.distribution(name)
    except (importlib.metadata.PackageNotFoundError, ValueError):
        return info
    info["found"] = True
    try:
        info["version"] = str(distribution.version or UNKNOWN)
    except (AttributeError, KeyError, TypeError):
        pass
    try:
        direct_url = json.loads(distribution.read_text("direct_url.json") or "{}")
    except (ValueError, OSError, AttributeError, TypeError):
        # Missing or malformed provenance must not hide the module that was imported.
        direct_url = {}
    if isinstance(direct_url, dict):
        vcs_info = direct_url.get("vcs_info")
        if isinstance(vcs_info, dict) and vcs_info.get("commit_id"):
            info["commit"] = str(vcs_info["commit_id"])
        dir_info = direct_url.get("dir_info")
        if isinstance(dir_info, dict):
            info["editable"] = bool(dir_info.get("editable", False))
        elif direct_url:
            info["editable"] = False
    return info


def source_tree_version(root: Path | str) -> str:
    """Version declared by ``pyproject.toml`` in a source checkout, or an empty string."""
    try:
        import tomllib

        data = tomllib.loads((Path(root) / "pyproject.toml").read_text(encoding="utf-8"))
    except (ImportError, OSError, ValueError):
        return ""
    version = data.get("project", {}).get("version", "") if isinstance(data.get("project"), dict) else ""
    return str(version) if version else ""


def runtime_provenance(module: Any, distribution_name: str = "fdtdx") -> dict[str, Any]:
    """Describe which FDTDX the interpreter imported: path, version and commit.

    ``version`` is the module's ``__version__`` when it declares one, otherwise the
    version of a tracked source checkout, otherwise the installed distribution's.
    ``source_commit`` comes from the Git work tree that tracks the imported file
    (editable and source installs) or from ``direct_url.json`` (VCS installs).
    """
    module_path = getattr(module, "__file__", None)
    distribution = distribution_provenance(distribution_name)
    declared = getattr(module, "__version__", None)
    data: dict[str, Any] = {
        "module_path": module_path,
        "version": UNKNOWN,
        "version_source": "none",
        "module_version": str(declared) if declared is not None else UNDECLARED,
        "distribution_version": distribution["version"],
        "source_commit": UNKNOWN,
        "commit_source": "none",
        "editable": distribution["editable"],
    }
    if distribution["commit"] != UNKNOWN:
        data["source_commit"] = distribution["commit"]
        data["commit_source"] = "direct_url.json"
    git = git_provenance(module_path) if module_path else {}
    if git:
        # The files that were actually imported outrank install-time metadata.
        data["source_commit"] = git["commit"]
        data["commit_source"] = "git work tree"
        if git.get("describe"):
            data["source_describe"] = git["describe"]
    tree_version = source_tree_version(git["root"]) if git else ""
    if declared is not None:
        data["version"], data["version_source"] = str(declared), "module __version__"
    elif tree_version:
        data["version"], data["version_source"] = tree_version, "pyproject.toml of the source checkout"
    elif distribution["version"] != UNKNOWN:
        data["version"], data["version_source"] = distribution["version"], "distribution metadata"
    if tree_version and distribution["version"] not in (UNKNOWN, tree_version):
        data["version_note"] = (
            f"distribution metadata says {distribution['version']} but the imported checkout declares {tree_version}"
        )
    return data


# --------------------------------------------------------------------------- signatures


def _is_informative(signature: inspect.Signature) -> bool:
    kinds = {parameter.kind for parameter in signature.parameters.values()}
    return bool(kinds - {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD})


def constructor_signature(cls: type) -> inspect.Signature | None:
    """Return the most informative constructor signature of ``cls``.

    TreeClass wraps construction in a metaclass call, so ``inspect.signature(cls)``
    degrades to ``(*a, **k)``. The generated ``__init__`` still carries every field.
    """
    fallback: inspect.Signature | None = None
    try:
        signature = inspect.signature(cls)
        if _is_informative(signature):
            return signature
        fallback = signature
    except (TypeError, ValueError):
        pass
    try:
        signature = inspect.signature(cls.__init__)
    except (TypeError, ValueError, AttributeError):
        return fallback
    parameters = list(signature.parameters.values())
    if parameters and parameters[0].kind in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    ):
        parameters = parameters[1:]  # drop self
    signature = signature.replace(parameters=parameters)
    if _is_informative(signature):
        return signature
    return fallback if fallback is not None else signature


def signature_text(symbol: Any) -> str:
    """Signature of a function, method or class; empty when Python cannot provide one."""
    if inspect.isclass(symbol):
        signature = constructor_signature(symbol)
        return str(signature) if signature is not None else ""
    try:
        return str(inspect.signature(symbol))
    except (TypeError, ValueError):
        return ""


# --------------------------------------------------------------------------- class fields


def _annotation_text(annotation: Any) -> str:
    if isinstance(annotation, str):
        return annotation
    try:
        return inspect.formatannotation(annotation)
    except Exception:  # pragma: no cover - exotic annotation objects
        return repr(annotation)


def _own_annotations(cls: type) -> dict[str, Any]:
    try:
        return dict(inspect.get_annotations(cls))
    except Exception:
        return dict(vars(cls).get("__annotations__", {}) or {})


def _default_text(default: Any) -> str:
    if default is inspect.Parameter.empty:
        return REQUIRED
    try:
        text = repr(default)
    except Exception:
        text = f"<{type(default).__module__}.{type(default).__qualname__}>"
    if text in NULL_REPRS:
        return REQUIRED
    text = " ".join(text.split())
    if len(text) > MAX_DEFAULT_CHARS:
        text = text[: MAX_DEFAULT_CHARS - 3] + "..."
    return text


def literal_options(annotation: Any) -> list[str]:
    """Options of every ``Literal[...]`` inside an annotation (object or string), in order."""
    found: list[str] = []
    if isinstance(annotation, str):
        # Modules using ``from __future__ import annotations`` keep annotations as text.
        for inner in re.findall(r"Literal\[([^\[\]]*)\]", annotation):
            try:
                values = ast.literal_eval(f"({inner},)")
            except (ValueError, SyntaxError):
                continue
            found.extend(repr(value) for value in values)
        return found
    stack = [annotation]
    while stack:
        current = stack.pop(0)
        if typing.get_origin(current) is typing.Literal:
            found.extend(repr(item) for item in typing.get_args(current))
        else:
            stack.extend(typing.get_args(current))
    return found


def class_fields(cls: type) -> list[dict[str, Any]]:
    """List annotated public fields of a TreeClass/dataclass-like class.

    Each row has ``name``, ``annotation``, ``default`` (``required`` when the
    constructor has no default), ``defined_in`` and ``init`` (False when the
    constructor does not accept the field).
    """
    signature = constructor_signature(cls)
    parameters = dict(signature.parameters) if signature is not None else {}
    named = {
        name
        for name, parameter in parameters.items()
        if parameter.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    }
    rows: dict[str, dict[str, Any]] = {}
    for base in reversed(cls.__mro__):
        if base is object:
            continue
        for name, annotation in _own_annotations(base).items():
            if name.startswith("_"):
                continue
            text = _annotation_text(annotation)
            if typing.get_origin(annotation) is typing.ClassVar or text.removeprefix("typing.").startswith("ClassVar"):
                continue
            row: dict[str, Any] = {
                "name": name,
                "annotation": text,
                "default": "",
                "defined_in": f"{base.__module__}.{base.__qualname__}",
                "init": name in named if named else None,
            }
            if name in named:
                row["default"] = _default_text(parameters[name].default)
            options = literal_options(annotation)
            if options:
                row["options"] = options
            rows[name] = row
    return list(rows.values())


def comments_from_class_source(lines: list[str]) -> dict[str, str]:
    """Map field name to the ``#:`` comment block written directly above it."""
    docs: dict[str, str] = {}
    pending: list[str] = []
    body_indent: str | None = None
    for raw in lines:
        stripped = raw.strip()
        if stripped.startswith("#:"):
            pending.append(stripped[2:].strip())
            continue
        match = FIELD_LINE_RE.match(raw)
        if match:
            if body_indent is None:
                body_indent = match.group(1)
            if pending and match.group(1) == body_indent:
                docs[match.group(2)] = "\n".join(pending).strip()
        pending = []
    return docs


def field_comments(cls: type) -> dict[str, str]:
    """Collect ``#:`` field documentation for ``cls`` and its bases from their source."""
    docs: dict[str, str] = {}
    for base in reversed(cls.__mro__):
        if base is object:
            continue
        try:
            lines, _ = inspect.getsourcelines(base)
        except (OSError, TypeError):
            continue
        docs.update(comments_from_class_source(lines))
    return docs


def public_member_names(cls: type) -> list[str]:
    """Public methods and properties of a class, without touching instances."""
    names = []
    for name in sorted(dir(cls), key=str.lower):
        if name.startswith("_"):
            continue
        try:
            raw = inspect.getattr_static(cls, name)
        except AttributeError:
            continue
        if isinstance(raw, (property, classmethod, staticmethod)) or inspect.isroutine(raw):
            names.append(name)
    return names


def format_field_rows(
    fields: list[dict[str, Any]],
    owner: str = "",
    docs: dict[str, str] | None = None,
    max_doc_lines: int = 0,
) -> list[str]:
    """Render field rows one per line: ``name: annotation = default``."""
    lines = []
    for row in fields:
        text = f"  {row['name']}: {row.get('annotation', '')}".rstrip(": ")
        default = row.get("default", "")
        if default == REQUIRED:
            text += "  (required)"
        elif default:
            text += f" = {default}"
        if row.get("init") is False:
            text += "  (not a constructor argument)"
        defined_in = row.get("defined_in", "")
        if defined_in and owner and defined_in.rsplit(".", 1)[-1] != owner.rsplit(".", 1)[-1]:
            text += f"  [from {defined_in.rsplit('.', 1)[-1]}]"
        lines.append(text)
        doc = (docs or {}).get(row["name"], "")
        if doc:
            doc_lines = doc.splitlines()
            shown = doc_lines if max_doc_lines <= 0 else doc_lines[:max_doc_lines]
            lines.extend(f"      {item}" for item in shown)
            if len(shown) < len(doc_lines):
                lines.append(f"      ... {len(doc_lines) - len(shown)} more lines; raise --max-doc-lines")
    return lines
