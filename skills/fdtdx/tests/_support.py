"""Shared fixtures for the FDTDX skill tests.

Every test here is hermetic: no FDTDX, JAX, network, GPU or solver is needed. The
CLI tests copy the scripts into a temporary skill root and run them with ``-S`` so
site-packages (and any real FDTDX/JAX) stay out of reach; fake ``fdtdx``/``jax``
modules are written next to the copied scripts when a test needs a "runtime".
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = SKILL_ROOT / "scripts"
SCRIPT_NAMES = ("fdtdx_docs.py", "fdtdx_doctor.py", "_fdtdx_runtime.py")


def make_skill_root(testcase: unittest.TestCase) -> Path:
    """Create ``<tmp>/scripts`` with the real scripts and an empty ``<tmp>/doc``."""
    temporary = tempfile.TemporaryDirectory()
    testcase.addCleanup(temporary.cleanup)
    root = Path(temporary.name).resolve()
    (root / "scripts").mkdir()
    (root / "doc").mkdir()
    for name in SCRIPT_NAMES:
        shutil.copyfile(SCRIPTS / name, root / "scripts" / name)
    return root


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def run_script(root: Path, name: str, *args: str, env: dict[str, str] | None = None, flags: tuple[str, ...] = ("-S", "-B")):
    """Run a copied script without site-packages and without writing bytecode."""
    return subprocess.run(
        [sys.executable, *flags, str(root / "scripts" / name), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        env=env,
    )
