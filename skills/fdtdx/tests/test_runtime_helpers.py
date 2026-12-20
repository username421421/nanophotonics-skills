"""Unit tests for the provenance and class-introspection helpers (no FDTDX or JAX).

Annotations are deliberately real objects here (no ``from __future__ import annotations``)
so the tests exercise the same path as FDTDX's own class definitions.
"""

import dataclasses
import importlib.metadata
import json
import shutil
import subprocess
import sys
import tempfile
import types
import typing
import unittest
from pathlib import Path
from unittest import mock

from _support import SCRIPTS, write

sys.path.insert(0, str(SCRIPTS))
sys.dont_write_bytecode = True

import _fdtdx_runtime as runtime  # noqa: E402


class _FakeDistribution:
    def __init__(self, version="1.2.3", direct_url=None):
        self.version = version
        self._direct_url = direct_url

    def read_text(self, name):
        if name != "direct_url.json" or self._direct_url is None:
            return None
        return self._direct_url if isinstance(self._direct_url, str) else json.dumps(self._direct_url)


def _patched_distribution(distribution):
    def lookup(_name):
        if distribution is None:
            raise importlib.metadata.PackageNotFoundError("fdtdx")
        return distribution

    return mock.patch.object(runtime.importlib.metadata, "distribution", lookup)


class ClassFieldTests(unittest.TestCase):
    def test_dataclass_fields_defaults_and_inheritance(self):
        @dataclasses.dataclass
        class Base:
            name: str
            order: int = 0

        @dataclasses.dataclass
        class Child(Base):
            mode: typing.Literal["a", "b"] = "a"
            shared: typing.ClassVar[int] = 3
            _hidden: int = 1

        rows = {row["name"]: row for row in runtime.class_fields(Child)}
        self.assertEqual(list(rows), ["name", "order", "mode"])
        self.assertEqual(rows["name"]["default"], runtime.REQUIRED)
        self.assertEqual(rows["order"]["default"], "0")
        self.assertEqual(rows["mode"]["options"], ["'a'", "'b'"])
        self.assertTrue(rows["name"]["defined_in"].endswith("Base"))
        self.assertTrue(rows["mode"]["defined_in"].endswith("Child"))
        text = "\n".join(runtime.format_field_rows(list(rows.values()), owner=f"{Child.__module__}.{Child.__qualname__}"))
        self.assertIn("  name: str  (required)  [from Base]", text)
        self.assertIn("  mode: Literal['a', 'b'] = 'a'", text)

    def test_uninformative_metaclass_signature_falls_back_to_init(self):
        class Meta(type):
            def __call__(cls, *a, **k):
                return super().__call__(*a, **k)

        class Tree(metaclass=Meta):
            spacing: float = 1.0

            def __init__(self, *, spacing: float = 1.0):
                self.spacing = spacing

        self.assertEqual(str(runtime.constructor_signature(Tree)), "(*, spacing: float = 1.0)")
        self.assertEqual(runtime.signature_text(Tree), "(*, spacing: float = 1.0)")
        self.assertEqual(runtime.class_fields(Tree)[0]["default"], "1.0")

    def test_long_and_unreprable_defaults_stay_bounded(self):
        class Loud:
            def __repr__(self):
                raise RuntimeError("no repr")

        class Thing:
            big: tuple = ()
            loud: object = None

            def __init__(self, big=tuple(range(400)), loud=Loud()):
                pass

        rows = {row["name"]: row for row in runtime.class_fields(Thing)}
        self.assertLessEqual(len(rows["big"]["default"]), runtime.MAX_DEFAULT_CHARS)
        self.assertTrue(rows["big"]["default"].endswith("..."))
        self.assertIn("Loud", rows["loud"]["default"])

    def test_literal_options_from_objects_and_strings(self):
        self.assertEqual(runtime.literal_options(typing.Literal["x", "y"] | None), ["'x'", "'y'"])
        self.assertEqual(runtime.literal_options("Literal['x', 'y'] | None"), ["'x'", "'y'"])
        self.assertEqual(runtime.literal_options("int | Literal['auto']"), ["'auto'"])
        self.assertEqual(runtime.literal_options(int), [])

    def test_comment_blocks_attach_to_the_next_class_field_only(self):
        source = [
            "class Config(TreeClass):\n",
            '    """Docstring."""\n',
            "\n",
            "    #: First line.\n",
            "    #: Second line.\n",
            "    method: str = field()\n",
            "    #: Orphan comment.\n",
            "\n",
            "    undocumented: int = 0\n",
            "\n",
            "    def run(self):\n",
            "        #: Not a field.\n",
            "        local: int = 1\n",
        ]
        self.assertEqual(runtime.comments_from_class_source(source), {"method": "First line.\nSecond line."})


class ProvenanceTests(unittest.TestCase):
    def test_vcs_install_reports_direct_url_commit(self):
        distribution = _FakeDistribution("0.6.3", {"url": "https://example.invalid/fdtdx.git", "vcs_info": {"vcs": "git", "commit_id": "abc123"}})
        with _patched_distribution(distribution):
            info = runtime.distribution_provenance()
            module = types.SimpleNamespace(__file__=None)
            data = runtime.runtime_provenance(module)
        self.assertEqual((info["version"], info["commit"], info["editable"]), ("0.6.3", "abc123", False))
        self.assertEqual((data["version"], data["version_source"]), ("0.6.3", "distribution metadata"))
        self.assertEqual((data["source_commit"], data["commit_source"]), ("abc123", "direct_url.json"))
        self.assertEqual(data["module_version"], runtime.UNDECLARED)

    def test_editable_flag_and_malformed_metadata(self):
        with _patched_distribution(_FakeDistribution("0.6.3", {"url": "file:///src", "dir_info": {"editable": True}})):
            self.assertIs(runtime.distribution_provenance()["editable"], True)
        with _patched_distribution(_FakeDistribution("0.6.3", "{not json")):
            info = runtime.distribution_provenance()
        self.assertEqual((info["found"], info["version"], info["commit"]), (True, "0.6.3", runtime.UNKNOWN))

    def test_missing_distribution_falls_back_to_module_version_or_unknown(self):
        with _patched_distribution(None):
            declared = runtime.runtime_provenance(types.SimpleNamespace(__file__=None, __version__="9.9"))
            bare = runtime.runtime_provenance(types.SimpleNamespace(__file__=None))
        self.assertEqual((declared["version"], declared["version_source"]), ("9.9", "module __version__"))
        self.assertEqual((bare["version"], bare["version_source"]), (runtime.UNKNOWN, "none"))
        self.assertEqual((bare["source_commit"], bare["commit_source"]), (runtime.UNKNOWN, "none"))
        self.assertEqual(bare["distribution_version"], runtime.UNKNOWN)

    def test_source_tree_version_reads_pyproject(self):
        with tempfile.TemporaryDirectory() as temp:
            write(Path(temp) / "pyproject.toml", '[project]\nname = "fdtdx"\nversion = "0.6.3"\n')
            self.assertEqual(runtime.source_tree_version(temp), "0.6.3")
            self.assertEqual(runtime.source_tree_version(Path(temp) / "missing"), "")

    def test_file_outside_any_repository_has_no_git_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            module_file = write(Path(temp) / "pkg" / "__init__.py", "")
            if any((parent / ".git").exists() for parent in module_file.resolve().parents):
                self.skipTest("temporary directory sits inside a Git work tree")
            self.assertEqual(runtime.git_provenance(module_file), {})

    @unittest.skipUnless(shutil.which("git"), "git is not available")
    def test_git_provenance_requires_a_tracked_module_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            tracked = write(root / "src" / "fdtdx" / "__init__.py", "")
            write(root / "pyproject.toml", '[project]\nname = "fdtdx"\nversion = "7.0.1"\n')
            # A PyPI install inside the project's virtual environment is not tracked.
            untracked = write(root / ".venv" / "lib" / "site-packages" / "fdtdx" / "__init__.py", "")

            def git(*args):
                subprocess.run(
                    ["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                     "-c", "commit.gpgsign=false", *args],
                    check=True, capture_output=True, timeout=60,
                )

            git("init", "--quiet")
            git("add", "src", "pyproject.toml")
            git("commit", "--quiet", "--no-verify", "-m", "fixture")
            head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True, capture_output=True, text=True, timeout=60).stdout.strip()

            info = runtime.git_provenance(tracked)
            self.assertEqual(info.get("commit"), head)
            self.assertEqual(runtime.git_provenance(untracked), {})

            with _patched_distribution(_FakeDistribution("0.6.2", {"url": "file:///x", "dir_info": {"editable": True}})):
                data = runtime.runtime_provenance(types.SimpleNamespace(__file__=str(tracked)))
            self.assertEqual((data["source_commit"], data["commit_source"]), (head, "git work tree"))
            # The checkout's own version outranks stale editable-install metadata.
            self.assertEqual((data["version"], data["version_source"]), ("7.0.1", "pyproject.toml of the source checkout"))
            self.assertIn("0.6.2", data["version_note"])


if __name__ == "__main__":
    unittest.main()
