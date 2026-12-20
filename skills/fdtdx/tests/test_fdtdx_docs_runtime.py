"""Installed-runtime lookup: exact signatures, TreeClass fields, and no snapshot fallback."""

from __future__ import annotations

import json
import unittest

from _support import make_skill_root, run_script, write

# A stand-in for a TreeClass module: construction goes through a metaclass ``__call__``
# so ``inspect.signature(cls)`` degrades to ``(*a, **k)``, exactly like the real library.
TREECLASS_MODULE = '''
from typing import ClassVar, Literal


class _Null:
    def __repr__(self):
        return "null"


null = _Null()


class _Meta(type):
    def __call__(cls, *a, **k):
        raise RuntimeError("lookup must not construct objects")


class Base(metaclass=_Meta):
    #: Object name used by constraints.
    name: str = None

    def __init__(self, *, name=None):
        raise RuntimeError("must not instantiate")


class GradientConfig(Base):
    """Configuration for gradient computation."""

    #: Method for gradient computation.
    #: "reciprocity" is added by this build.
    method: Literal["reversible", "checkpointed", "reciprocity"] = "reversible"
    recorder: "Recorder | None" = None

    #: Required run time in seconds.
    time: float = null
    registry: ClassVar[dict] = {}
    _private: int = 0
    derived: int = 0

    def __init__(self, *, name=None, method="reversible", recorder=None, time=null):
        raise RuntimeError("must not instantiate")

    @property
    def only_forward(self) -> bool:
        """Whether gradients are disabled."""
        return True

    def recorder_time_steps(self, total: int) -> int:
        return total
'''


class RuntimeLookupTests(unittest.TestCase):
    def setUp(self):
        self.root = make_skill_root(self)
        write(self.root / "doc" / "api-index.json", json.dumps({
            "metadata": {"commit": "snapshot-only"},
            "entries": [{"name": "SimulationConfig", "qualified_name": "fdtdx.SimulationConfig",
                         "signature": "(snapshot_argument)", "kind": "class"}],
        }))
        self.package = self.root / "scripts" / "fdtdx.py"

    def run_cli(self, *args, flags=("-S", "-B")):
        return run_script(self.root, "fdtdx_docs.py", "api", *args, flags=flags)

    def test_two_runtime_signatures_and_member(self):
        for argument in ("grid", "resolution"):
            self.package.write_text(f'''__version__ = "test-{argument}"
class SimulationConfig:
    def __init__(self, *, {argument}):
        raise RuntimeError("must not instantiate")
    def place(self, *, offset):
        raise RuntimeError("must not call")
''', encoding="utf-8")
            result = self.run_cli("SimulationConfig", "--source", "installed")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f"(*, {argument})", result.stdout)
            metadata = json.loads(result.stdout.splitlines()[0])
            self.assertIn(str(self.package), metadata["module_path"])
            self.assertEqual(metadata["version"], f"test-{argument}")
            self.assertEqual(metadata["version_source"], "module __version__")
            self.assertNotIn("snapshot_argument", result.stdout)
        result = self.run_cli("SimulationConfig", "--member", "place", "--source", "installed")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("(self, *, offset)", result.stdout)

    def test_snapshot_does_not_import_broken_runtime(self):
        self.package.write_text('raise RuntimeError("broken installation")', encoding="utf-8")
        for suffix in ((), ("--source", "snapshot")):
            result = self.run_cli("SimulationConfig", *suffix)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout.splitlines()[0])["source"], "snapshot")
            self.assertIn("snapshot_argument", result.stdout)
        result = self.run_cli("SimulationConfig", "--source", "installed")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No snapshot fallback", result.stderr)
        self.assertNotIn("snapshot_argument", result.stdout)

    def test_missing_package_fails(self):
        result = self.run_cli("SimulationConfig", "--source", "installed")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No snapshot fallback", result.stderr)

    def test_missing_symbol_and_member_fail(self):
        self.package.write_text("class SimulationConfig: pass", encoding="utf-8")
        for args in (("Missing",), ("SimulationConfig", "--member", "missing")):
            result = self.run_cli(*args, "--source", "installed")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("No snapshot fallback", result.stderr)
            self.assertNotIn("snapshot_argument", result.stdout)

    def test_treeclass_fields_are_listed_with_options_and_defaults(self):
        self.package.write_text(TREECLASS_MODULE, encoding="utf-8")
        result = self.run_cli("GradientConfig", "--source", "installed")
        self.assertEqual(result.returncode, 0, result.stderr)
        out = result.stdout
        # The degraded metaclass signature must not be what the agent sees.
        self.assertNotIn("(*a, **k)", out)
        self.assertIn("fdtdx.GradientConfig(*, name=None, method='reversible', recorder=None, time=null) [class]", out)
        self.assertIn("required-field sentinel", out)
        self.assertIn("  method: Literal['reversible', 'checkpointed', 'reciprocity'] = 'reversible'", out)
        self.assertIn("  recorder: Recorder | None = None", out)
        self.assertIn("  time: float  (required)", out)
        self.assertIn("  name: str = None  [from Base]", out)
        self.assertIn("  derived: int  (not a constructor argument)", out)
        self.assertNotIn("_private", out)
        self.assertNotIn("registry", out)
        members = next(line for line in out.splitlines() if line.startswith("members: "))
        self.assertIn("only_forward", members)
        self.assertIn("recorder_time_steps", members)
        self.assertNotIn("method", members.replace("recorder_time_steps", ""))
        metadata = json.loads(out.splitlines()[0])
        self.assertEqual(metadata["module_version"], "undeclared")
        self.assertEqual(metadata["source_commit"], "unknown")

    def test_field_docs_come_from_source_comments(self):
        self.package.write_text(TREECLASS_MODULE, encoding="utf-8")
        plain = self.run_cli("GradientConfig", "--source", "installed")
        self.assertNotIn("added by this build", plain.stdout)
        self.assertIn("--field-docs", plain.stdout)
        result = self.run_cli("GradientConfig", "--source", "installed", "--field-docs")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('      "reciprocity" is added by this build.', result.stdout)
        self.assertIn("      Object name used by constraints.", result.stdout)
        self.assertIn("      Required run time in seconds.", result.stdout)

    def test_property_member_reports_getter(self):
        self.package.write_text(TREECLASS_MODULE, encoding="utf-8")
        result = self.run_cli("GradientConfig", "--member", "only_forward", "--source", "installed")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("fdtdx.GradientConfig.only_forward(self) -> bool [property]", result.stdout)
        self.assertIn("Whether gradients are disabled.", result.stdout)

    def test_helper_import_survives_isolated_mode(self):
        # ``-I`` removes the script directory from sys.path; the scripts add it back explicitly.
        self.package.write_text(TREECLASS_MODULE, encoding="utf-8")
        result = self.run_cli("GradientConfig", "--source", "installed", flags=("-I", "-S", "-B"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("reciprocity", result.stdout)


if __name__ == "__main__":
    unittest.main()
