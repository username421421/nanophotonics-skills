"""Doctor argument handling with fake FDTDX/JAX modules (no real backend is queried)."""

from __future__ import annotations

import json
import os
import sys
import unittest

from _support import SCRIPTS, make_skill_root, run_script, write

sys.path.insert(0, str(SCRIPTS))
sys.dont_write_bytecode = True

import fdtdx_doctor  # noqa: E402

FAKE_JAX = '''
import os

__version__ = "0.0-fake"


class _Device:
    def __init__(self, platform, index):
        self.platform = platform
        self.id = index
        self.device_kind = "Fake " + platform


class _Config:
    jax_enable_x64 = False


config = _Config()


def default_backend():
    return os.environ.get("FAKE_JAX_BACKEND", "cpu")


def devices():
    return [_Device(default_backend(), index) for index in range(int(os.environ.get("FAKE_JAX_DEVICES", "1")))]
'''

FAKE_FDTDX = '''
from typing import Literal

__all__ = ["SimulationConfig", "GradientConfig"]


class GradientConfig:
    method: Literal["reversible", "checkpointed", "adjoint"] = "reversible"

    def __init__(self, *, method="reversible"):
        raise RuntimeError("the doctor must not construct objects")


class SimulationConfig:
    def __init__(self, *, time, grid, backend="gpu"):
        raise RuntimeError("the doctor must not construct objects")
'''


class DoctorTests(unittest.TestCase):
    def setUp(self):
        self.root = make_skill_root(self)
        write(self.root / "scripts" / "jax.py", FAKE_JAX)
        self.fdtdx = write(self.root / "scripts" / "fdtdx.py", FAKE_FDTDX)

    def doctor(self, *args, backend="cpu", devices=1):
        env = dict(os.environ, FAKE_JAX_BACKEND=backend, FAKE_JAX_DEVICES=str(devices))
        for name in ("TIDY3D_BASE_DIR", "PYTHONPATH", "PYTHONHOME"):
            env.pop(name, None)
        return run_script(self.root, "fdtdx_doctor.py", *args, env=env)

    def test_report_describes_runtime_without_requirements(self):
        result = self.doctor()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("SimulationConfig API: grid", result.stdout)
        self.assertIn("GradientConfig methods: reversible, checkpointed, adjoint", result.stdout)
        self.assertIn("backend=cpu / devices=1", result.stdout)
        # A CPU-only JAX is reported together with the silent-fallback caveat.
        self.assertIn("--require-backend gpu", result.stdout)

    def test_require_backend_gpu_fails_on_cpu_and_explains(self):
        result = self.doctor("--require-backend", "gpu")
        self.assertEqual(result.returncode, 2)
        self.assertIn("required backend 'gpu' but jax.default_backend() is 'cpu'", result.stderr)
        self.assertIn("cpu:0", result.stderr)

    def test_require_backend_gpu_passes_on_gpu(self):
        result = self.doctor("--require-backend", "gpu", backend="gpu")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        self.assertNotIn("falls back", result.stdout)

    def test_min_devices_counts_devices_of_the_required_backend(self):
        short = self.doctor("--require-backend", "gpu", "--min-devices", "2", backend="gpu", devices=1)
        self.assertEqual(short.returncode, 2)
        self.assertIn("at least 2 'gpu' device(s) but JAX reports 1", short.stderr)
        enough = self.doctor("--require-backend", "gpu", "--min-devices", "2", backend="gpu", devices=2)
        self.assertEqual(enough.returncode, 0, enough.stderr)
        negative = self.doctor("--min-devices", "-1")
        self.assertEqual(negative.returncode, 2)
        self.assertIn("--min-devices must be zero or positive", negative.stderr)

    def test_json_report_records_requirement_outcome(self):
        result = self.doctor("--json", "--require-backend", "gpu")
        self.assertEqual(result.returncode, 2)
        data = json.loads(result.stdout)
        self.assertEqual(data["requirements"]["require_backend"], "gpu")
        self.assertFalse(data["requirements"]["met"])
        self.assertEqual(len(data["requirements"]["errors"]), 1)
        self.assertEqual(data["fdtdx"]["gradient_methods"], ["reversible", "checkpointed", "adjoint"])
        self.assertEqual(data["fdtdx"]["version"], "unknown")
        self.assertEqual(data["fdtdx"]["source_git_commit"], "")

    def test_import_failure_takes_precedence_over_backend_requirement(self):
        self.fdtdx.unlink()
        result = self.doctor("--require-backend", "gpu", backend="gpu")
        self.assertEqual(result.returncode, 1)
        self.assertIn("FDTDX import: FAILED", result.stdout)
        self.assertIn("failed to import", result.stderr)

    def test_json_verdict_matches_exit_status_when_ready(self):
        result = self.doctor("--json", "--require-backend", "gpu", backend="gpu")
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertIs(data["ready"], True)
        self.assertEqual(data["exit_code"], 0)
        self.assertEqual(
            {key: data["requirements"][key] for key in ("requested", "evaluated", "met", "errors")},
            {"requested": True, "evaluated": True, "met": True, "errors": []},
        )

    def test_json_verdict_matches_exit_status_when_requirement_is_unmet(self):
        result = self.doctor("--json", "--require-backend", "gpu")
        data = json.loads(result.stdout)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(data["exit_code"], 2)
        self.assertIs(data["ready"], False)
        self.assertIs(data["requirements"]["evaluated"], True)
        self.assertIs(data["requirements"]["met"], False)

    def test_jax_import_failure_never_reports_a_backend_requirement_as_met(self):
        (self.root / "scripts" / "jax.py").unlink()
        result = self.doctor("--json", "--require-backend", "gpu", "--min-devices", "1")
        self.assertEqual(result.returncode, 1)
        data = json.loads(result.stdout)
        self.assertIs(data["jax"]["import_ok"], False)
        self.assertEqual(data["exit_code"], 1)
        self.assertIs(data["ready"], False)
        requirements = data["requirements"]
        self.assertIs(requirements["evaluated"], False)
        self.assertIs(requirements["met"], False)
        self.assertEqual(len(requirements["errors"]), 1)
        self.assertIn("cannot evaluate the requirement", requirements["errors"][0])
        self.assertIn("backend 'gpu'", requirements["errors"][0])
        self.assertIn("at least 1 device(s)", requirements["errors"][0])
        self.assertIn("JAX failed to import", requirements["errors"][0])
        # The reason is printed for people as well, next to the import error.
        self.assertIn("failed to import under this interpreter", result.stderr)
        self.assertIn("cannot evaluate the requirement", result.stderr)

    def test_jax_import_failure_without_requirements_is_still_not_ready(self):
        (self.root / "scripts" / "jax.py").unlink()
        result = self.doctor("--json")
        self.assertEqual(result.returncode, 1)
        data = json.loads(result.stdout)
        self.assertIs(data["ready"], False)
        self.assertEqual(data["exit_code"], 1)
        self.assertIs(data["requirements"]["requested"], False)
        self.assertIs(data["requirements"]["evaluated"], False)
        self.assertEqual(data["requirements"]["errors"], [])

    def test_fdtdx_import_failure_is_not_ready_even_when_the_backend_matches(self):
        self.fdtdx.unlink()
        result = self.doctor("--json", "--require-backend", "gpu", backend="gpu")
        self.assertEqual(result.returncode, 1)
        data = json.loads(result.stdout)
        self.assertIs(data["fdtdx"]["import_ok"], False)
        self.assertIs(data["requirements"]["met"], True)  # the backend itself is the required one
        self.assertIs(data["ready"], False)
        self.assertEqual(data["exit_code"], 1)

    def test_project_reports_pins_and_interpreter_mismatch(self):
        project = self.root / "project"
        write(project / "pyproject.toml", '[project]\nname = "demo"\ndependencies = ["numpy", "fdtdx>=0.6.3", "fdtdx-extras"]\n\n'
              '[tool.uv.sources]\nfdtdx = { git = "https://example.invalid/fdtdx.git", rev = "abc123" }\n')
        write(project / "uv.lock", 'version = 1\n\n[[package]]\nname = "numpy"\nversion = "2.0.0"\n\n'
              '[[package]]\nname = "fdtdx"\nversion = "0.6.3"\nsource = { git = "https://example.invalid/fdtdx.git?rev=abc123#abc123" }\n')
        write(project / ".venv" / "bin" / "python", "")
        result = self.doctor("--project", str(project), "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        info = report["project"]
        self.assertEqual(info["fdtdx_requirements"], ["fdtdx>=0.6.3"])
        self.assertEqual(info["fdtdx_uv_source"]["rev"], "abc123")
        self.assertEqual(info["locked"]["version"], "0.6.3")
        self.assertFalse(info["is_fdtdx_checkout"])
        self.assertIs(info["interpreter_is_project_venv"], False)
        self.assertTrue(info["venv_python"].replace("\\", "/").endswith(".venv/bin/python"))
        self.assertTrue(any("not the project's .venv" in warning for warning in report["warnings"]))
        text = self.doctor("--project", str(project))
        self.assertIn("Declared requirement: fdtdx>=0.6.3", text.stdout)
        self.assertIn("uv.lock pin: 0.6.3", text.stdout)
        self.assertIn("Warning: this interpreter is not the project's .venv", text.stdout)

    def test_supported_python_follows_the_range_fdtdx_declares(self):
        pyproject = self.root / "doc" / "pyproject.toml"
        # No installed distribution under -S and no snapshot pyproject: nothing to compare with.
        unknown = self.doctor("--json")
        self.assertIsNone(json.loads(unknown.stdout)["python"]["supported"])
        self.assertIn("Supported Python: unknown (no readable Requires-Python for FDTDX)", self.doctor().stdout)
        write(pyproject, '[project]\nname = "fdtdx"\nrequires-python = ">=3.0, <99"\n')
        python = json.loads(self.doctor("--json").stdout)["python"]
        self.assertEqual((python["supported"], python["requires"], python["requires_source"]),
                         (True, ">=3.0, <99", "bundled snapshot"))
        self.assertIn("Supported Python: True (FDTDX requires >=3.0, <99; bundled snapshot)", self.doctor().stdout)
        write(pyproject, '[project]\nname = "fdtdx"\nrequires-python = "<3.0"\n')
        self.assertIn("Supported Python: False (FDTDX requires <3.0; bundled snapshot)", self.doctor().stdout)

    def test_project_without_metadata_or_directory_is_reported_not_fatal(self):
        empty = self.root / "empty"
        empty.mkdir()
        report = json.loads(self.doctor("--project", str(empty), "--json").stdout)
        self.assertEqual(report["project"]["fdtdx_requirements"], [])
        self.assertIsNone(report["project"]["locked"])
        self.assertIsNone(report["project"]["interpreter_is_project_venv"])
        self.assertEqual(report["warnings"], [])
        missing = json.loads(self.doctor("--project", str(self.root / "nope"), "--json").stdout)
        self.assertTrue(any("is not a directory" in warning for warning in missing["warnings"]))

    def test_help_states_what_project_does(self):
        result = self.doctor("--help")
        self.assertEqual(result.returncode, 0)
        help_text = " ".join(result.stdout.split())
        self.assertIn("Does not select or change the interpreter", help_text)
        self.assertIn("Use gpu before any GPU job", help_text)


class RequiresPythonTests(unittest.TestCase):
    def test_specifier_clauses(self):
        cases = [
            (">=3.11,<3.15", (3, 11, 0), True),
            (">=3.11, <3.15", (3, 14, 9), True),
            (">=3.11,<3.15", (3, 15, 0), False),
            (">=3.11,<3.15", (3, 10, 12), False),
            (">3.11", (3, 11, 0), False),
            ("<=3.12", (3, 12, 0), True),
            ("<=3.12", (3, 12, 1), False),
            ("==3.12.*", (3, 12, 7), True),
            ("!=3.12.*", (3, 12, 7), False),
            ("==3.12", (3, 12, 0), True),
            ("~=3.11", (3, 13, 0), True),
            ("~=3.11.2", (3, 12, 0), False),
        ]
        for specifier, version, expected in cases:
            with self.subTest(specifier=specifier, version=version):
                self.assertIs(fdtdx_doctor.python_satisfies(specifier, version), expected)

    def test_unreadable_or_empty_specifier_gives_no_verdict(self):
        for specifier in ("", "  ", ">=3.x", "python3", ">=3.11,", ">=3.11.*"):
            with self.subTest(specifier=specifier):
                self.assertIsNone(fdtdx_doctor.python_satisfies(specifier, (3, 12, 0)))


if __name__ == "__main__":
    unittest.main()
