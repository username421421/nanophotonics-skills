#!/usr/bin/env python3
"""Report whether an FDTDX/JAX environment is ready and which backend it uses.

Run this with the project's own interpreter: it describes the Python that executes
it and never switches environments. For GPU jobs add ``--require-backend gpu`` so a
CPU-only JAX fails the check instead of silently running the solve on CPU.

Exit status: 0 ready, 1 FDTDX or JAX failed to import, 2 a requirement is unmet.
The ``--json`` report repeats that verdict as ``ready`` and ``exit_code``; a
requirement that could not be evaluated because JAX did not import is reported as
unmet, never as met.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import json
import os
import platform
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

# The helper sits beside this script. Insert its directory explicitly so the import
# also works under ``python -I``/``-P``/``PYTHONSAFEPATH``.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _fdtdx_runtime as runtime  # noqa: E402


SKILL_ROOT = Path(__file__).resolve().parents[1]
BUNDLED_API_INDEX = SKILL_ROOT / "doc" / "api-index.json"
BUNDLED_PYPROJECT = SKILL_ROOT / "doc" / "pyproject.toml"
SPECIFIER_RE = re.compile(r"\s*(>=|<=|==|!=|~=|>|<)\s*(\d+(?:\.\d+)*)(\.\*)?\s*")
FDTDX_REQUIREMENT_RE = re.compile(r"^\s*fdtdx(?![\w.-])", re.IGNORECASE)
EXIT_IMPORT_FAILED = 1
EXIT_REQUIREMENT_UNMET = 2


def source_git_commit(module_file: Path) -> str:
    """Commit of the work tree that tracks ``module_file`` (empty when untracked)."""
    return runtime.git_provenance(module_file).get("commit", "")


def compare_bundled_api(fdtdx: Any, signature: str) -> dict[str, Any]:
    if not BUNDLED_API_INDEX.exists():
        return {"available": False}
    try:
        index = json.loads(BUNDLED_API_INDEX.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    installed = set(getattr(fdtdx, "__all__", []))
    bundled = {entry["name"] for entry in index.get("entries", [])}
    bundled_config = next(
        (entry.get("signature", "") for entry in index.get("entries", []) if entry.get("name") == "SimulationConfig"),
        "",
    )
    return {
        "available": True,
        "metadata": index.get("metadata", {}),
        "export_names_match": installed == bundled,
        "missing_from_installed": sorted(bundled - installed),
        "extra_in_installed": sorted(installed - bundled),
        "simulation_config_signature_match": signature == bundled_config,
    }


def _load_toml(path: Path) -> dict[str, Any]:
    try:
        import tomllib

        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (ImportError, OSError, ValueError):
        return {}


def requires_python() -> tuple[str, str]:
    """``Requires-Python`` of the installed FDTDX, else of the bundled snapshot, and which one it is."""
    try:
        specifier = importlib.metadata.metadata("fdtdx").get("Requires-Python") or ""
    except (importlib.metadata.PackageNotFoundError, ValueError):
        specifier = ""
    if specifier:
        return str(specifier), "installed distribution"
    project = _load_toml(BUNDLED_PYPROJECT).get("project", {})
    specifier = project.get("requires-python", "") if isinstance(project, dict) else ""
    return (str(specifier), "bundled snapshot") if specifier else ("", "")


def python_satisfies(specifier: str, version: tuple[int, ...]) -> bool | None:
    """Evaluate a ``>=3.11,<3.15`` style specifier; None when it is empty or cannot be read."""
    if not specifier.strip():
        return None
    current = tuple(version[:3]) + (0,) * (3 - len(version[:3]))
    for clause in specifier.split(","):
        match = SPECIFIER_RE.fullmatch(clause)
        if not match:
            return None
        operator, text, wildcard = match.groups()
        bound = tuple(int(part) for part in text.split("."))[:3]
        padded = bound + (0,) * (3 - len(bound))
        if operator in ("==", "!="):
            same = current[: len(bound)] == bound if wildcard else current == padded
            met = same if operator == "==" else not same
        elif wildcard:
            return None
        elif operator == "~=":
            met = current >= padded and current[: len(bound) - 1] == bound[:-1]
        else:
            met = {">=": current >= padded, ">": current > padded, "<=": current <= padded, "<": current < padded}[operator]
        if not met:
            return False
    return True


def _requirement_strings(pyproject: dict[str, Any]) -> list[str]:
    project = pyproject.get("project", {}) if isinstance(pyproject.get("project"), dict) else {}
    found: list[str] = []
    groups: list[Any] = [project.get("dependencies", [])]
    for table in (project.get("optional-dependencies", {}), pyproject.get("dependency-groups", {})):
        if isinstance(table, dict):
            groups.extend(table.values())
    for group in groups:
        if isinstance(group, list):
            found.extend(item for item in group if isinstance(item, str) and FDTDX_REQUIREMENT_RE.match(item))
    return found


def project_report(project: Path) -> dict[str, Any]:
    """Describe a project directory's FDTDX pin and whether this interpreter belongs to it.

    This only reads ``pyproject.toml``, ``uv.lock`` and the ``.venv`` layout. It does
    not activate, create or modify any environment.
    """
    project = project.resolve()
    report: dict[str, Any] = {
        "path": str(project),
        "exists": project.is_dir(),
        "pyproject": (project / "pyproject.toml").exists(),
        "uv_lock": (project / "uv.lock").exists(),
        "git": (project / ".git").exists(),
        "is_fdtdx_checkout": False,
        "fdtdx_requirements": [],
        "fdtdx_uv_source": None,
        "locked": None,
        "venv_python": "",
        "interpreter_is_project_venv": None,
    }
    pyproject = _load_toml(project / "pyproject.toml") if report["pyproject"] else {}
    name = pyproject.get("project", {}).get("name", "") if isinstance(pyproject.get("project"), dict) else ""
    report["is_fdtdx_checkout"] = str(name).lower() == "fdtdx"
    report["fdtdx_requirements"] = _requirement_strings(pyproject)
    sources = pyproject.get("tool", {}).get("uv", {}).get("sources", {}) if isinstance(pyproject.get("tool"), dict) else {}
    if isinstance(sources, dict) and "fdtdx" in sources:
        report["fdtdx_uv_source"] = sources["fdtdx"]
    if report["uv_lock"]:
        for package in _load_toml(project / "uv.lock").get("package", []):
            if isinstance(package, dict) and str(package.get("name", "")).lower() == "fdtdx":
                report["locked"] = {"version": package.get("version", ""), "source": package.get("source", {})}
                break
    venv = project / ".venv"
    for candidate in (venv / "bin" / "python", venv / "Scripts" / "python.exe"):
        if candidate.exists():
            report["venv_python"] = str(candidate)
            break
    if venv.is_dir():
        try:
            report["interpreter_is_project_venv"] = Path(sys.prefix).resolve() == venv.resolve()
        except OSError:
            report["interpreter_is_project_venv"] = None
    return report


def gradient_methods(fdtdx: Any) -> list[str]:
    """``GradientConfig(method=...)`` options of the imported FDTDX, read from its annotations."""
    config = getattr(fdtdx, "GradientConfig", None)
    if not inspect.isclass(config):
        return []
    for row in runtime.class_fields(config):
        if row["name"] == "method":
            return [option.strip("'\"") for option in row.get("options", [])]
    return []


def collect(project: Path | None = None) -> dict[str, Any]:
    specifier, specifier_source = requires_python()
    data: dict[str, Any] = {
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            # The range this FDTDX declares in its own package metadata.
            "requires": specifier,
            "requires_source": specifier_source,
            "supported": python_satisfies(specifier, tuple(sys.version_info[:3])),
            "virtual_environment": sys.prefix != getattr(sys, "base_prefix", sys.prefix),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "environment": {
            key: os.environ.get(key, "")
            for key in (
                "CUDA_VISIBLE_DEVICES",
                "JAX_PLATFORMS",
                "JAX_PLATFORM_NAME",
                "XLA_FLAGS",
                "XLA_PYTHON_CLIENT_ALLOCATOR",
                "XLA_PYTHON_CLIENT_MEM_FRACTION",
                "XLA_PYTHON_CLIENT_PREALLOCATE",
            )
        },
        "warnings": [],
    }
    if project is not None:
        data["project"] = project_report(project)

    try:
        data["fdtdx_distribution_version"] = importlib.metadata.version("fdtdx")
    except importlib.metadata.PackageNotFoundError:
        data["fdtdx_distribution_version"] = None

    with tempfile.TemporaryDirectory(prefix="fdtdx-doctor-") as temp_dir:
        os.environ.setdefault("TIDY3D_BASE_DIR", temp_dir)
        try:
            import fdtdx

            module_file = Path(fdtdx.__file__).resolve()
            provenance = runtime.runtime_provenance(fdtdx)
            config_signature = str(inspect.signature(fdtdx.SimulationConfig.__init__))
            constructor = runtime.constructor_signature(fdtdx.SimulationConfig)
            parameters = constructor.parameters if constructor is not None else {}
            data["fdtdx"] = {
                "import_ok": True,
                "file": str(module_file),
                "version": provenance["version"],
                "version_source": provenance["version_source"],
                "public_exports": len(getattr(fdtdx, "__all__", [])),
                "simulation_config_signature": config_signature,
                "config_api": "grid" if "grid" in parameters else "resolution",
                "gradient_methods": gradient_methods(fdtdx),
                "source_git_commit": provenance["source_commit"] if provenance["source_commit"] != runtime.UNKNOWN else "",
                "commit_source": provenance["commit_source"],
                "source_describe": provenance.get("source_describe", ""),
                "bundled_api_comparison": compare_bundled_api(fdtdx, config_signature),
            }
            if provenance.get("version_note"):
                data["warnings"].append(provenance["version_note"])
        except Exception as exc:
            data["fdtdx"] = {
                "import_ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

        try:
            import jax

            devices = []
            for device in jax.devices():
                devices.append(
                    {
                        "platform": device.platform,
                        "kind": getattr(device, "device_kind", ""),
                        "id": device.id,
                    }
                )
            data["jax"] = {
                "import_ok": True,
                "version": jax.__version__,
                "default_backend": jax.default_backend(),
                "devices": devices,
                "device_count": len(devices),
                "x64_enabled": bool(jax.config.jax_enable_x64),
            }
        except Exception as exc:
            data["jax"] = {
                "import_ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

    project_data = data.get("project")
    if project_data:
        if not project_data["exists"]:
            data["warnings"].append(f"--project {project_data['path']} is not a directory")
        if project_data["interpreter_is_project_venv"] is False:
            hint = f"; rerun with {project_data['venv_python']}" if project_data["venv_python"] else ""
            data["warnings"].append(
                "this interpreter is not the project's .venv, so the report describes a different environment" + hint
            )
        locked = project_data.get("locked") or {}
        installed = data.get("fdtdx_distribution_version")
        if locked.get("version") and installed and locked["version"] != installed:
            data["warnings"].append(
                f"uv.lock pins fdtdx {locked['version']} but this interpreter has distribution {installed}"
            )
    return data


def requirement_errors(data: dict[str, Any], require_backend: str | None, min_devices: int) -> list[str]:
    """Explain every unmet ``--require-backend``/``--min-devices`` requirement.

    A requirement that cannot be evaluated because JAX did not import is unmet: an
    unknown backend must never read as a satisfied one.
    """
    jax_data = data.get("jax", {})
    if not jax_data.get("import_ok"):
        asked = []
        if require_backend:
            asked.append(f"backend {require_backend!r}")
        if min_devices > 0:
            asked.append(f"at least {min_devices} device(s)")
        if not asked:
            return []
        return [
            f"cannot evaluate the requirement ({', '.join(asked)}): JAX failed to import "
            f"({jax_data.get('error', 'unknown error')})"
        ]
    errors = []
    backend = jax_data.get("default_backend")
    devices = jax_data.get("devices", [])
    listing = ", ".join(f"{device['platform']}:{device['id']}" for device in devices) or "none"
    if require_backend and backend != require_backend:
        errors.append(
            f"required backend {require_backend!r} but jax.default_backend() is {backend!r} (devices: {listing}); "
            "a solve started now would not run on the required backend"
        )
    if min_devices > 0:
        wanted = require_backend or backend
        matching = [device for device in devices if device["platform"] == wanted]
        if len(matching) < min_devices:
            errors.append(f"required at least {min_devices} {wanted!r} device(s) but JAX reports {len(matching)} ({listing})")
    return errors


def render(data: dict[str, Any]) -> str:
    python = data["python"]
    if python["supported"] is None:
        supported = "unknown (no readable Requires-Python for FDTDX)"
    else:
        supported = f"{python['supported']} (FDTDX requires {python['requires']}; {python['requires_source']})"
    lines = [
        f"Python: {python['version']} ({python['executable']})",
        f"Supported Python: {supported}",
        f"Virtual environment: {data['python']['virtual_environment']}",
        f"Platform: {data['platform']['system']} {data['platform']['release']} {data['platform']['machine']}",
        f"FDTDX distribution: {data.get('fdtdx_distribution_version') or 'not installed'}",
    ]
    fdtdx_data = data.get("fdtdx", {})
    if fdtdx_data.get("import_ok"):
        lines.append(f"FDTDX import: OK ({fdtdx_data['file']})")
        lines.append(f"FDTDX version: {fdtdx_data['version']} (from {fdtdx_data['version_source']})")
        lines.append(f"Public exports: {fdtdx_data['public_exports']}")
        lines.append(f"SimulationConfig API: {fdtdx_data['config_api']}")
        lines.append(f"SimulationConfig signature: {fdtdx_data['simulation_config_signature']}")
        if fdtdx_data.get("gradient_methods"):
            lines.append(f"GradientConfig methods: {', '.join(fdtdx_data['gradient_methods'])}")
        if fdtdx_data.get("source_git_commit"):
            describe = f" ({fdtdx_data['source_describe']})" if fdtdx_data.get("source_describe") else ""
            lines.append(f"Source commit: {fdtdx_data['source_git_commit']}{describe} [{fdtdx_data['commit_source']}]")
        comparison = fdtdx_data.get("bundled_api_comparison", {})
        if comparison.get("available"):
            exact = comparison.get("export_names_match") and comparison.get("simulation_config_signature_match")
            lines.append(f"Bundled API shape match: {bool(exact)}")
            if not exact:
                lines.append("  Inspect the installed source/lock file; do not mix bundled and installed APIs.")
    else:
        lines.append(f"FDTDX import: FAILED ({fdtdx_data.get('error', 'unknown error')})")
    jax_data = data.get("jax", {})
    if jax_data.get("import_ok"):
        lines.append(
            f"JAX: {jax_data['version']} / backend={jax_data['default_backend']} / devices={jax_data['device_count']}"
        )
        for device in jax_data["devices"]:
            lines.append(f"  device {device['id']}: {device['platform']} {device['kind']}")
        if jax_data.get("default_backend") == "cpu":
            lines.append(
                'Note: JAX sees no accelerator. SimulationConfig(backend="gpu") can then fall back to CPU without '
                "raising; gate GPU jobs with --require-backend gpu and read config.backend after construction."
            )
    else:
        lines.append(f"JAX import: FAILED ({jax_data.get('error', 'unknown error')})")
    if data["platform"]["system"] == "Windows" and jax_data.get("default_backend") == "cpu":
        lines.append("Note: official JAX CUDA wheels require Linux/WSL; native Windows normally uses CPU.")
    if "project" in data:
        project = data["project"]
        lines.append(f"Project: {project['path']}")
        lines.append(f"  pyproject={project['pyproject']} uv.lock={project['uv_lock']} git={project['git']}")
        if project["is_fdtdx_checkout"]:
            lines.append("  This directory is an FDTDX source checkout.")
        if project["fdtdx_requirements"]:
            lines.append(f"  Declared requirement: {'; '.join(project['fdtdx_requirements'])}")
        if project["fdtdx_uv_source"] is not None:
            lines.append(f"  uv source: {json.dumps(project['fdtdx_uv_source'], ensure_ascii=False)}")
        if project["locked"]:
            locked = project["locked"]
            lines.append(f"  uv.lock pin: {locked['version']} {json.dumps(locked['source'], ensure_ascii=False)}")
        if project["venv_python"]:
            lines.append(
                f"  Project .venv interpreter: {project['venv_python']} "
                f"(this interpreter: {project['interpreter_is_project_venv']})"
            )
    overrides = {k: v for k, v in data["environment"].items() if v}
    if overrides:
        lines.append("Relevant environment overrides:")
        lines.extend(f"  {key}={value}" for key, value in overrides.items())
    for warning in data.get("warnings", []):
        lines.append(f"Warning: {warning}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--project",
        type=Path,
        help="Project directory to compare against: report its pyproject/uv.lock FDTDX pin and whether this "
        "interpreter is the project's .venv. Does not select or change the interpreter.",
    )
    parser.add_argument("--json", action="store_true", help="Print the full report as JSON.")
    parser.add_argument(
        "--require-backend",
        choices=("cpu", "gpu", "tpu", "METAL"),
        help="Exit 2 unless jax.default_backend() is this backend. Use gpu before any GPU job.",
    )
    parser.add_argument(
        "--min-devices",
        type=int,
        default=0,
        metavar="N",
        help="Exit 2 unless JAX reports at least N devices of the required (or default) backend.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.min_devices < 0:
        parser.error("--min-devices must be zero or positive")
    data = collect(args.project)
    errors = requirement_errors(data, args.require_backend, args.min_devices)
    jax_ok = bool(data.get("jax", {}).get("import_ok"))
    imports_ok = bool(data.get("fdtdx", {}).get("import_ok")) and jax_ok
    if not imports_ok:
        exit_code = EXIT_IMPORT_FAILED
    elif errors:
        exit_code = EXIT_REQUIREMENT_UNMET
    else:
        exit_code = 0
    data["requirements"] = {
        "require_backend": args.require_backend,
        "min_devices": args.min_devices,
        "requested": bool(args.require_backend) or args.min_devices > 0,
        # False when JAX did not import, so the backend and devices are unknown.
        "evaluated": jax_ok,
        "met": not errors,
        "errors": errors,
    }
    # The JSON carries the same verdict as the process exit status.
    data["ready"] = exit_code == 0
    data["exit_code"] = exit_code
    print(json.dumps(data, indent=2) if args.json else render(data))
    if not imports_ok:
        print("error: FDTDX or JAX failed to import under this interpreter", file=sys.stderr)
    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
