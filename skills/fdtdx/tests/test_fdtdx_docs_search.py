"""Snapshot search, section, snippet, API and manifest lookup on a small fixture snapshot."""

from __future__ import annotations

import json
import unittest

from _support import make_skill_root, run_script, write

INITIALIZATION = '''"""Placement and parameter application."""


def place_objects(object_list, config, constraints, key=None):
    return object_list


def apply_params(arrays, objects, params, key=None, **transform_kwargs):
    """Applies parameters to devices."""
    for device in objects.devices:
        params[device.name]
    return arrays, objects, {}


def helper():
    return apply_params  # a non-definition mention in source
'''

CONFIG = '''class TreeClass:
    pass


class GradientConfig(TreeClass):
    """Configuration for gradient computation."""

    #: Method for gradient computation.
    #: "adjoint" needs phasor-detector losses.
    method: str = "reversible"

    num_checkpoints: int | None = None

    def recorder_time_steps(self, total):
        return total
'''

TUTORIAL = """# Tutorial

## Setup

first setup

## Usage

apply_params is called after place_objects.

## Setup

second setup line 1
second setup line 2
second setup line 3
second setup line 4

```python
config = make_config()
```

Output:

```text
Config()
```
"""

PAGE = """Guide
=====

Overview text.

Lifecycle
---------

Call apply_params after placement.

FAQ
---

Nothing here.
"""

MEMBER_REF = "fdtdx.config:GradientConfig.recorder_time_steps"


class SearchFixture(unittest.TestCase):
    def setUp(self):
        self.root = make_skill_root(self)
        doc = self.root / "doc"
        # Examples sort before the implementation alphabetically; ranking must still put source first.
        for index in range(6):
            write(doc / "examples" / f"a_example_{index}.py", "arrays, objects, info = fdtdx.apply_params(arrays, objects, params, key)\n")
        write(doc / "package-src" / "fdtdx" / "fdtd" / "initialization.py", INITIALIZATION)
        write(doc / "package-src" / "fdtdx" / "config.py", CONFIG)
        write(doc / "tests" / "unit" / "test_initialization.py", "def test_apply_params_runs():\n    fdtdx.apply_params(a, o, p)\n")
        write(doc / "sphinx" / "index.rst", PAGE)
        write(doc / "notebooks" / "quickstart" / "01_intro.md", TUTORIAL)
        write(doc / "pyproject.toml", '[project]\nname = "fdtdx"\n')
        write(doc / "snapshot-manifest.json", json.dumps({"fdtdx": {"commit": "c" * 40, "describe": "v9.9.9-1-gccccccc"}}))
        write(doc / "api-index.json", json.dumps({
            "metadata": {"version": "fixture"},
            "members": {MEMBER_REF: {
                "kind": "method", "signature": "(self, total)", "doc": "Steps the recorder stores.\nSecond line.",
                "module": "fdtdx.config", "qualname": "GradientConfig.recorder_time_steps",
                "source": "fdtdx/config.py", "line": 14,
            }},
            "entries": [{
                "name": "GradientConfig", "qualified_name": "fdtdx.GradientConfig", "kind": "class",
                "signature": "(self, *, method: str = 'reversible', num_checkpoints: int | None = None) -> None",
                "doc": "Configuration for gradient computation.", "module": "fdtdx.config", "qualname": "GradientConfig",
                "source": "fdtdx/config.py", "line": 5,
                "fields": [
                    {"name": "method", "annotation": "str", "default": "<pytreeclass._src.code_build.Field>",
                     "defined_in": "fdtdx.config.GradientConfig"},
                    {"name": "num_checkpoints", "annotation": "int | None", "default": "None",
                     "defined_in": "fdtdx.config.GradientConfig"},
                    {"name": "time", "annotation": "float", "default": "", "required": True,
                     "defined_in": "fdtdx.config.TreeClass"},
                ],
                "members": [{"name": "recorder_time_steps", "ref": MEMBER_REF}],
            }],
        }))

    def cli(self, *args):
        return run_script(self.root, "fdtdx_docs.py", *args)

    def lines(self, *args):
        result = self.cli(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.splitlines()


class SearchTests(SearchFixture):
    def test_definition_ranks_first_and_truncation_is_announced(self):
        lines = self.lines("search", "apply_params", "--max-results", "3")
        self.assertTrue(lines[0].startswith("doc/package-src/fdtdx/fdtd/initialization.py:8: def apply_params("), lines[0])
        # Remaining source hits come before tests, examples, docs and notebooks.
        self.assertTrue(all(line.startswith("doc/package-src/") for line in lines[:2]), lines)
        self.assertNotIn("doc/examples/", "\n".join(lines[:3]))
        notice = lines[-1]
        self.assertTrue(notice.startswith("... showing 3 of 12 matches"), notice)
        for fragment in ("source 2", "tests 2", "examples 6", "docs 1", "notebooks 1", "--kind source,tests", "--max-results 0"):
            self.assertIn(fragment, notice)

    def test_full_listing_orders_kinds_and_has_no_notice(self):
        lines = self.lines("search", "apply_params", "--max-results", "0")
        self.assertEqual(len(lines), 12)
        kinds = [line.split("/")[1] for line in lines]
        self.assertEqual(kinds, ["package-src"] * 2 + ["tests"] * 2 + ["examples"] * 6 + ["sphinx", "notebooks"])

    def test_kind_filter_accepts_one_kind_or_a_list(self):
        lines = self.lines("search", "apply_params", "--kind", "source,tests", "--max-results", "0")
        self.assertEqual(len(lines), 4)
        self.assertTrue(all(line.startswith(("doc/package-src/", "doc/tests/")) for line in lines))
        examples = self.lines("search", "apply_params", "--kind", "examples", "--max-results", "0")
        self.assertEqual(len(examples), 6)
        self.assertTrue(all(line.startswith("doc/examples/") for line in examples))

    def test_files_in_the_snapshot_root_count_as_docs(self):
        lines = self.lines("list", "--kind", "docs")
        self.assertEqual([line.split()[1] for line in lines], ["doc/pyproject.toml", "doc/sphinx/index.rst"])
        self.assertEqual(len(self.lines("list")), 12)  # the JSON index and manifest are not text pages

    def test_path_sort_restores_file_order(self):
        lines = self.lines("search", "apply_params", "--max-results", "2", "--sort", "path")
        self.assertTrue(lines[0].startswith("doc/examples/a_example_0.py:1:"), lines[0])
        self.assertIn("path order", lines[-1])

    def test_alternation_and_literal_patterns_find_each_definition(self):
        lines = self.lines("search", "apply_params|place_objects", "--max-results", "2")
        self.assertIn(": def place_objects(", lines[0])
        self.assertIn(": def apply_params(", lines[1])
        literal = self.lines("search", "place_objects(", "--literal", "--max-results", "1")
        self.assertIn(": def place_objects(", literal[0])

    def test_test_function_names_are_not_mistaken_for_the_definition(self):
        lines = self.lines("search", "apply_params", "--kind", "tests", "--max-results", "0")
        self.assertEqual(len(lines), 2)
        self.assertIn("def test_apply_params_runs", lines[0])

    def test_unknown_kind_and_no_matches_are_explicit(self):
        result = self.cli("search", "apply_params", "--kind", "sorce")
        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown kind sorce", result.stderr)
        lines = self.lines("search", "no_such_symbol_anywhere", "--kind", "source")
        self.assertEqual(lines, ["no matches for 'no_such_symbol_anywhere' in kind=source"])


class SectionTests(SearchFixture):
    def test_python_section_by_bare_symbol(self):
        lines = self.lines("section", "doc/package-src/fdtdx/fdtd/initialization.py", "apply_params")
        self.assertTrue(lines[0].startswith("def apply_params("))
        self.assertNotIn("def helper", "\n".join(lines))

    def test_truncation_notice_and_offset_continuation(self):
        page = "doc/package-src/fdtdx/fdtd/initialization.py"
        first = self.lines("section", page, "apply_params", "--max-lines", "2")
        self.assertEqual(len(first), 3)
        self.assertIn("continue with --offset 2", first[-1])
        self.assertIn("--max-lines 0", first[-1])
        rest = self.lines("section", page, "apply_params", "--max-lines", "0", "--offset", "2")
        self.assertEqual(rest[0].strip(), "for device in objects.devices:")
        self.assertFalse(any(line.startswith("...") for line in rest))
        past = self.cli("section", page, "apply_params", "--offset", "999")
        self.assertNotEqual(past.returncode, 0)
        self.assertIn("past the end", past.stderr)

    def test_ambiguous_heading_lists_matches_and_occurrence_selects(self):
        result = self.cli("section", "doc/notebooks/quickstart/01_intro.md", "Setup")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--occurrence", result.stderr)
        self.assertIn("1) line 3: Setup", result.stderr)
        self.assertIn("2) line 11: Setup", result.stderr)
        second = self.lines("section", "01_intro", "Setup", "--occurrence", "2")
        self.assertIn("second setup line 1", second)
        self.assertNotIn("first setup", second)
        out_of_range = self.cli("section", "01_intro", "Setup", "--occurrence", "3")
        self.assertNotEqual(out_of_range.returncode, 0)
        self.assertIn("out of range", out_of_range.stderr)

    def test_rst_page_headings_and_section(self):
        toc = self.lines("toc", "doc/sphinx/index.rst")
        self.assertEqual(toc[0], "# doc/sphinx/index.rst")
        self.assertEqual([line.split() for line in toc[1:]], [["1", "Guide"], ["6", "Lifecycle"], ["11", "FAQ"]])
        section = self.lines("section", "doc/sphinx/index.rst", "Lifecycle")
        self.assertEqual(section[0], "Lifecycle")
        self.assertIn("Call apply_params after placement.", section)
        self.assertNotIn("Nothing here.", section)


class TutorialTests(SearchFixture):
    def test_examples_lists_scripts_and_notebooks_with_their_code_blocks(self):
        lines = self.lines("examples")
        self.assertEqual(len(lines), 7)
        self.assertEqual(lines[-1], "doc/notebooks/quickstart/01_intro.md | Tutorial | snippets=2")

    def test_compose_prints_code_cells_and_leaves_printed_output_out(self):
        page = "doc/notebooks/quickstart/01_intro.md"
        self.assertEqual(self.lines("compose", page), ["config = make_config()"])
        self.assertEqual(self.lines("compose", page, "--lang", "text"), ["Config()"])
        listing = self.lines("snippets", page, "--title", "Setup", "--occurrence", "2")
        self.assertEqual(len(listing), 1)
        self.assertIn("lang=python | Tutorial > Setup", listing[0])


class SnapshotApiTests(SearchFixture):
    def test_fields_print_one_per_line_without_descriptor_reprs(self):
        lines = self.lines("api", "GradientConfig")
        self.assertIn("  method: str", lines)
        self.assertIn("  num_checkpoints: int | None = None", lines)
        self.assertIn("  time: float  (required)  [from TreeClass]", lines)
        self.assertNotIn("code_build.Field", "\n".join(lines))
        self.assertIn("members: recorder_time_steps", lines)

    def test_member_lookup_joins_the_shared_member_table(self):
        lines = self.lines("api", "GradientConfig", "--member", "recorder_time_steps")
        self.assertIn("GradientConfig.recorder_time_steps(self, total) [method]", lines)
        self.assertIn("source: doc/package-src/fdtdx/config.py:14", lines)
        self.assertIn("Steps the recorder stores.", lines)
        short = self.lines("api", "GradientConfig", "--member", "recorder_time_steps", "--max-doc-lines", "1")
        self.assertIn("... truncated at 1 of 2 lines; raise --max-doc-lines or pass 0", short)
        missing = self.cli("api", "GradientConfig", "--member", "no_such_member")
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("member 'no_such_member' not found on GradientConfig", missing.stderr)

    def test_a_member_name_finds_its_class(self):
        lines = self.lines("api", "recorder_time_steps")
        self.assertTrue(lines[1].startswith("fdtdx.GradientConfig("), lines[1])

    def test_field_docs_are_read_from_the_bundled_source(self):
        lines = self.lines("api", "GradientConfig", "--field-docs")
        self.assertIn('      "adjoint" needs phasor-detector losses.', lines)
        self.assertNotIn('      "adjoint" needs phasor-detector losses.', self.lines("api", "GradientConfig"))


class ManifestTests(SearchFixture):
    def test_manifest_reports_the_snapshot_commit_and_file_counts(self):
        result = self.cli("manifest")
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data["snapshot"]["fdtdx"], {"commit": "c" * 40, "describe": "v9.9.9-1-gccccccc"})
        self.assertEqual(data["api_index"], {"version": "fixture"})
        self.assertEqual(data["text_files"], {"docs": 2, "examples": 6, "notebooks": 1, "source": 2, "tests": 1})

    def test_missing_manifest_names_the_refresh_script(self):
        (self.root / "doc" / "snapshot-manifest.json").unlink()
        result = self.cli("manifest")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("scripts/refresh_snapshot.py", json.loads(result.stdout)["snapshot"]["note"])


if __name__ == "__main__":
    unittest.main()
