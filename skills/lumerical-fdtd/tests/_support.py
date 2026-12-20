"""Shared helpers for the solver-free tests.

Nothing here needs a Lumerical installation or opens a session. Tests that
exercise install resolution build throwaway install trees in a temporary
directory; tests that exercise session code use small fake session objects.

Run from the repository root:

    python -m unittest discover -s skills/lumerical-fdtd/tests -v
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # keep __pycache__ out of the skill tree

SKILL = Path(__file__).resolve().parents[1]
SCRIPTS = SKILL / "scripts"
EXAMPLES = SKILL / "examples"
GENERATED = SKILL / "references" / "generated" / "fdtd-objects.json"

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

FAKE_LUMAPI = """addScriptCommands = [
    'addfdtd', 'addrect', 'addpower', 'addindex', 'addplane', 'addmode', 'addmesh'
]
"""
FAKE_DOCS = {
    "addfdtd": {"text": "Adds an FDTD solver region."},
    "addrect": {"text": "Adds a rectangle primitive."},
    "addcircle": {"text": "Adds a circle primitive."},
    "adddipole": {"text": "Adds a dipole source."},
    "setnamed": {"text": "Sets a property of a named object."},
    "farfield3d": {"text": "Projects a monitor to the far field.\nSecond line."},
}
FAKE_CATALOG = """<?xml version="1.0"?>
<catalog>
  <simObject>
    <id>directivity</id><categoryName>Far field</categoryName><type>Analysis</type>
    <shortDescription>Directivity</shortDescription>
    <longDescription>Directivity of an antenna from a closed box.</longDescription>
    <tags>directivity far field</tags><projectFileUrl>directivity.fsp</projectFileUrl>
  </simObject>
</catalog>
"""


def load_module(path, name):
    """Import a script or example by file path under a private module name."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def silence(testcase):
    """Swallow what the code under test prints, for the length of one test."""
    for redirect in (contextlib.redirect_stdout, contextlib.redirect_stderr):
        context = redirect(io.StringIO())
        context.__enter__()
        testcase.addCleanup(context.__exit__, None, None, None)


def make_install(base, version="v261", docs=FAKE_DOCS, lumapi=FAKE_LUMAPI, library=False,
                 build=None, release="2026R1", minor="0"):
    """Create <base>/ANSYS Inc/<version>/Lumerical with the requested artefacts.

    `build` also writes the VERSION file an installation states its release and
    build number in; without it the tree has no VERSION file.
    """
    root = Path(base) / "ANSYS Inc" / version / "Lumerical"
    api = root / "api" / "python"
    api.mkdir(parents=True, exist_ok=True)
    if build is not None:
        (root / "VERSION").write_bytes(
            ("MAJORRELEASE=%s\r\nMINORRELEASE=%s\r\nBUILDNUMBER=%s\r\nNUPKGNUMBER=1\r\n"
             % (release, minor, build)).encode("utf-8"))
    if docs is not None:
        (api / "docs.json").write_text(json.dumps(docs), encoding="utf-8")
    if lumapi is not None:
        (api / "lumapi.py").write_text(lumapi, encoding="utf-8")
    if library:
        lib = root / "Resources" / "fdtd-library"
        lib.mkdir(parents=True, exist_ok=True)
        (lib / "catalog.xml").write_text(FAKE_CATALOG, encoding="utf-8")
    return root


def generated_meta():
    """The meta block of the name lists that ship with the skill."""
    return json.loads(GENERATED.read_text(encoding="utf-8"))["meta"]


def clean_env(**overrides):
    """Process environment with no install selectors unless a test adds them."""
    env = {key: value for key, value in os.environ.items()
           if key.upper() != "LUMERICAL_HOME" and not key.upper().startswith("AWP_ROOT")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(overrides)
    return env


def run_script(script, *args, env=None, python_flags=("-B",)):
    """Run one of the skill's scripts as a subprocess, from the skill root."""
    return subprocess.run(
        [sys.executable, *python_flags, str(SCRIPTS / script), *map(str, args)],
        cwd=str(SKILL), env=env if env is not None else clean_env(),
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
    )
