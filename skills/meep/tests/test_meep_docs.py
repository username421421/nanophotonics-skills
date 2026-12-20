"""Solver-free tests for scripts/meep_docs.py (no meep import, no simulation, no network).

`BundledSnapshotTests` and the classes after it read the bundled `doc/` tree,
so they also tell whether a refreshed snapshot still has the shape the tool
expects. `SyntheticSnapshotTests` covers the same behaviour on a tiny tree
that no refresh can change.

Run from the repository root:
    python -m unittest discover -s skills/meep/tests -v
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = SKILL_ROOT / "scripts" / "meep_docs.py"
API_PAGE = "Python_User_Interface.md"


def run_cli(*args: str, root: Path | None = None) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(SCRIPT)]
    if root is not None:
        cmd += ["--root", str(root)]
    cmd += list(args)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(cmd, cwd=SKILL_ROOT, capture_output=True, env=env)
    proc.stdout = proc.stdout.decode("utf-8")
    proc.stderr = proc.stderr.decode("utf-8")
    return proc


def continuation_args(stdout: str, root: Path | None = None) -> list[str]:
    """Arguments of the command named on the '... continue:' line, after the `--root` it must name.

    A command printed for a snapshot other than the bundled one names that snapshot
    (absolute); one printed for the bundled snapshot names none.
    """
    for line in stdout.splitlines():
        if line.startswith("... continue: "):
            parts = shlex.split(line[len("... continue: "):])
            assert parts[:2] == ["python", "scripts/meep_docs.py"], parts
            rest = parts[2:]
            if root is None:
                assert "--root" not in rest, rest
                return rest
            assert rest[:2] == ["--root", str(root.resolve())], rest
            return rest[2:]
    raise AssertionError("no continuation line in output")


def run_cli_from(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    """Run the tool from another working directory, with arguments as given."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run([sys.executable, str(SCRIPT), *args], cwd=cwd, capture_output=True, env=env)
    proc.stdout = proc.stdout.decode("utf-8")
    proc.stderr = proc.stderr.decode("utf-8")
    return proc


def read_to_the_end(test: unittest.TestCase, args: list[str], root: Path | None = None) -> str:
    """Follow the continuation commands until nothing is cut; return everything printed."""
    seen = ""
    for _ in range(40):
        proc = run_cli(*args, root=root)
        test.assertEqual(proc.returncode, 0, proc.stderr)
        seen += proc.stdout
        if "... truncated" not in proc.stdout:
            return seen
        args = continuation_args(proc.stdout, root)
    test.fail("continuation never reached the end")


class TruncationTests(unittest.TestCase):
    def test_relative_root_from_two_levels_up(self):
        """From the repository root, or the folder holding an installed skills/ directory."""
        proc = run_cli_from(SKILL_ROOT.parents[1], "--root", "skills/meep/doc",
                            "section", API_PAGE, "Flux Spectra", "--max-lines", "30")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("... truncated: section lines 1-30 of", proc.stdout)
        self.assertEqual(continuation_args(proc.stdout)[:2], ["section", API_PAGE])  # the bundled snapshot

    def test_truncated_section_names_what_was_cut_and_how_to_continue(self):
        proc = run_cli("section", API_PAGE, "Flux Spectra", "--max-lines", "100")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("def load_minus_flux_data", proc.stdout)
        self.assertIn("... truncated: section lines 1-100 of", proc.stdout)
        self.assertIn(
            'section Python_User_Interface.md "Flux Spectra" --offset 100 --max-lines 100',
            proc.stdout,
        )
        pending = [l for l in proc.stdout.splitlines() if l.startswith("... API symbols not shown yet")]
        self.assertEqual(len(pending), 1)
        self.assertIn("Simulation.load_minus_flux_data", pending[0])

    def test_following_the_continuation_reaches_the_cut_symbol(self):
        seen = read_to_the_end(self, ["section", API_PAGE, "Flux Spectra", "--max-lines", "100"])
        self.assertIn('<a id="Simulation.load_minus_flux_data"></a>', seen)
        self.assertIn("def load_minus_flux_data(", seen)

    def test_complete_section_has_no_notice(self):
        proc = run_cli("section", API_PAGE, "Flux Spectra")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("... truncated", proc.stdout)
        self.assertIn("def load_minus_flux_data(", proc.stdout)

    def test_offset_past_the_end_is_an_error(self):
        proc = run_cli("section", API_PAGE, "Flux Spectra", "--offset", "100000")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("past the end", proc.stderr)

    def test_truncated_code_is_flagged_after_the_fence(self):
        proc = run_cli(
            "compose", "Python_Tutorials/Basics.md", "--title", "A Straight Waveguide",
            "--lang", "py", "--max-lines", "5",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = proc.stdout.splitlines()
        fence_close = max(i for i, line in enumerate(lines) if line == "```")
        notice = [i for i, line in enumerate(lines) if line.startswith("... truncated")]
        self.assertTrue(notice and notice[0] > fence_close, proc.stdout)
        self.assertIn("--offset 5 --max-lines 5", proc.stdout)
        self.assertIn("incomplete", proc.stdout)

    def test_no_fence_keeps_stdout_pure_and_warns_on_stderr(self):
        proc = run_cli(
            "compose", "Python_Tutorials/Basics.md", "--title", "A Straight Waveguide",
            "--lang", "py", "--no-fence", "--max-lines", "5",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(proc.stdout.splitlines()), 5)
        self.assertNotIn("truncated", proc.stdout)
        self.assertIn("... truncated: code lines 1-5 of", proc.stderr)

    def test_search_reports_how_many_matches_were_dropped(self):
        proc = run_cli("search", "load_minus_flux_data", "--max-results", "3")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = proc.stdout.splitlines()
        hits = [l for l in lines if not l.startswith(("#", "..."))]
        self.assertEqual(len(hits), 3)
        self.assertTrue(all(hit.split(":", 1)[0].endswith(".md") for hit in hits), hits)
        self.assertTrue(lines[0].startswith("# API symbol Simulation.load_minus_flux_data"), lines[0])
        cut = [l for l in lines if l.startswith("... truncated")]
        self.assertEqual(len(cut), 1)
        self.assertRegex(cut[0], r"^\.\.\. truncated: 3 of \d+ matching lines shown")

    def test_list_caps_announce_themselves(self):
        for args in (("toc", API_PAGE, "--max", "3"), ("list", "--limit", "2"),
                     ("list", "--code", "--limit", "2"), ("examples", "--max-results", "2"),
                     ("news", "--max-lines", "2")):
            proc = run_cli(*args)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(any(l.startswith("... truncated") for l in proc.stdout.splitlines()), args)


class RepeatedHeadingTests(unittest.TestCase):
    TITLE = "Run and Step Functions"

    def test_ambiguous_heading_fails_with_numbered_candidates(self):
        proc = run_cli("section", API_PAGE, self.TITLE, "--max-lines", "5")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("ambiguous", proc.stderr)
        self.assertIn("--occurrence 1: line", proc.stderr)
        self.assertIn("--occurrence 2: line", proc.stderr)
        self.assertIn("Miscellaneous Functions Reference", proc.stderr)

    def test_occurrence_selects_each_copy(self):
        first = run_cli("section", API_PAGE, self.TITLE, "--occurrence", "1")
        second = run_cli("section", API_PAGE, self.TITLE, "--occurrence", "2")
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertNotEqual(first.stdout, second.stdout)
        # The first copy documents the functions; the second only links to them.
        self.assertIn('<a id="Simulation.run"></a>', first.stdout)
        self.assertIn("def stop_after_walltime(", first.stdout)
        self.assertNotIn("def stop_after_walltime(", second.stdout)
        self.assertIn("(#stop_after_walltime)", second.stdout)

    def test_occurrence_out_of_range_is_an_error(self):
        proc = run_cli("section", API_PAGE, self.TITLE, "--occurrence", "3")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("out of range", proc.stderr)

    def test_parent_path_selects_one_copy(self):
        by_path = run_cli("section", API_PAGE, f"Miscellaneous Functions Reference > {self.TITLE}")
        by_index = run_cli("section", API_PAGE, self.TITLE, "--occurrence", "2")
        self.assertEqual(by_path.returncode, 0, by_path.stderr)
        self.assertEqual(by_path.stdout, by_index.stdout)

    def test_toc_marks_repeated_headings(self):
        proc = run_cli("toc", API_PAGE)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        marked = [l for l in proc.stdout.splitlines() if self.TITLE in l]
        self.assertEqual(len(marked), 2)
        self.assertIn("[--occurrence 1 of 2]", marked[0])
        self.assertIn("[--occurrence 2 of 2]", marked[1])

    def test_continuation_keeps_the_occurrence(self):
        proc = run_cli("section", API_PAGE, self.TITLE, "--occurrence", "1", "--max-lines", "10")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        args = continuation_args(proc.stdout)
        self.assertEqual(args[args.index("--occurrence") + 1], "1")
        self.assertEqual(run_cli(*args).returncode, 0)


class SymbolLookupTests(unittest.TestCase):
    def test_bare_method_name_finds_load_minus_flux_data(self):
        proc = run_cli("symbol", "load_minus_flux_data")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("symbol:  Simulation.load_minus_flux_data", proc.stdout)
        self.assertRegex(proc.stdout, rf"(?m)^page:    {API_PAGE}:\d+-\d+ \(.*Flux Spectra\)$")
        self.assertIn("def load_minus_flux_data(", proc.stdout)
        self.assertIn("subtracted", proc.stdout)
        self.assertNotIn("<div", proc.stdout)

    def test_page_entry_carries_the_signature_from_the_sources(self):
        proc = run_cli("symbol", "load_minus_flux_data")
        self.assertRegex(
            proc.stdout, r"(?m)^source:  python/simulation\.py:\d+  def load_minus_flux_data\(self, flux, fdata\)$"
        )
        self.assertIn("symbol Simulation.load_minus_flux_data --source", proc.stdout)

    def test_qualified_and_decorated_names_resolve(self):
        for name, expected in (
            ("Simulation.load_minus_flux_data", "Simulation.load_minus_flux_data"),
            ("mp.stop_when_fields_decayed()", "stop_when_fields_decayed"),
            ("simulation.RUN", "Simulation.run"),
            ("mpa.tanh_projection", "tanh_projection"),
            ("meep.adjoint.OptimizationProblem", "OptimizationProblem"),
        ):
            proc = run_cli("symbol", name, "--max-lines", "5")
            self.assertEqual(proc.returncode, 0, f"{name}: {proc.stderr}")
            self.assertIn(f"symbol:  {expected}\n", proc.stdout)

    def test_class_entry_adds_constructor_and_member_index(self):
        proc = run_cli("symbol", "Simulation", "--max-lines", "40")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("class Simulation(object):", proc.stdout)
        self.assertIn("def __init__(", proc.stdout)
        self.assertIn("symbol Simulation --offset 40 --max-lines 40", proc.stdout)
        self.assertIn("members (", proc.stdout)
        self.assertIn("load_minus_flux_data", proc.stdout.split("members (", 1)[1])

    def test_name_without_a_page_entry_is_printed_from_the_sources(self):
        proc = run_cli("symbol", "OptimizationProblem", "--max-lines", "60")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertRegex(
            proc.stdout,
            r"(?m)^source:  python/adjoint/optimization_problem\.py:\d+-\d+ \(.*no API entry in the reference page\)$",
        )
        self.assertNotIn("\npage:", proc.stdout)
        self.assertIn("class OptimizationProblem", proc.stdout)
        self.assertIn("def __init__(", proc.stdout)
        self.assertIn("symbol OptimizationProblem --source --offset 60 --max-lines 60", proc.stdout)
        self.assertIn("calculate_fd_gradient", proc.stdout.split("members (", 1)[1])

    def test_source_flag_prints_the_definition_of_a_documented_symbol(self):
        seen = read_to_the_end(self, ["symbol", "Simulation.run", "--source", "--max-lines", "40"])
        self.assertRegex(seen, r"(?m)^source:  python/simulation\.py:\d+-\d+ \(bundled upstream source\)$")
        self.assertIn("def run(self, *step_funcs, **kwargs):", seen)
        self.assertIn("until_after_sources", seen)
        self.assertNotIn("\npage:", seen)

    def test_exact_spelling_wins_over_another_case(self):
        """`LDOS` is the adjoint objective (sources only); `Ldos` is the documented step function."""
        objective = run_cli("symbol", "LDOS", "--max-lines", "5")
        self.assertEqual(objective.returncode, 0, objective.stderr)
        self.assertIn("symbol:  LDOS\n", objective.stdout)
        self.assertIn("source:  python/adjoint/objective.py:", objective.stdout)
        step = run_cli("symbol", "Ldos", "--max-lines", "5")
        self.assertIn("symbol:  Ldos\n", step.stdout)
        self.assertIn(f"page:    {API_PAGE}:", step.stdout)
        self.assertTrue(run_cli("search", "LDOS", "--max-results", "1").stdout.startswith("# source definition LDOS:"))
        self.assertTrue(run_cli("search", "Ldos", "--max-results", "1").stdout.startswith("# API symbol Ldos:"))

    def test_example_scripts_are_not_api(self):
        """A function that only an example script defines is not offered as a Meep symbol."""
        code = SKILL_ROOT / "doc" / "python"

        def defined(paths) -> set[str]:
            names = set()
            for path in paths:
                for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                        names.add(node.name.lower())
            return names

        examples = sorted((code / "examples").rglob("*.py"))
        package = [p for p in code.rglob("*.py") if p not in examples]
        page = (SKILL_ROOT / "doc" / "docs" / API_PAGE).read_text(encoding="utf-8").lower()
        only_in_examples = sorted(n for n in defined(examples) - defined(package) if f'{n}"></a>' not in page)
        self.assertTrue(only_in_examples, "no example script defines a function of its own")
        name = only_in_examples[0]
        proc = run_cli("symbol", name)
        self.assertEqual(proc.returncode, 1, f"{name}: {proc.stdout[:200]}")
        self.assertIn("API symbol not found", proc.stderr)
        found = run_cli("search", name, "--in", "code", "--max-results", "3")
        self.assertIn("python/examples/", found.stdout)

    def test_unknown_symbol_points_to_search(self):
        proc = run_cli("symbol", "load_minus_flux_dat")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("Similar: Simulation.load_minus_flux_data", proc.stderr)
        self.assertIn("search", proc.stderr)
        self.assertEqual(run_cli("symbol", "load_minus_flux_dat", "--source").returncode, 1)

    def test_ambiguous_member_lists_qualified_names(self):
        proc = run_cli("symbol", "__init__")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("ambiguous", proc.stderr)
        self.assertIn("symbol Simulation.__init__", proc.stderr)

    def test_non_ascii_text_survives(self):
        proc = run_cli("symbol", "Harminv")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("\u03c9", proc.stdout)  # omega in the frequency description


class BundledSnapshotTests(unittest.TestCase):
    """The tool against the bundled tree: Python files, release notes, snapshot report."""

    def test_code_prints_a_script_and_continues_after_a_cut(self):
        proc = run_cli("code", "examples/mie_scattering.py", "--max-lines", "20")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertRegex(proc.stdout.splitlines()[0], r"^file:    python/examples/mie_scattering\.py \(\d+ lines\)$")
        self.assertIn("... truncated: code lines 1-20 of", proc.stdout)
        self.assertEqual(
            continuation_args(proc.stdout),
            ["code", "python/examples/mie_scattering.py", "--offset", "20", "--max-lines", "20"],
        )
        whole = read_to_the_end(self, ["code", "examples/mie_scattering.py", "--max-lines", "60"])
        on_disk = (SKILL_ROOT / "doc" / "python" / "examples" / "mie_scattering.py").read_text(encoding="utf-8")
        printed = [l for l in whole.splitlines() if not l.startswith(("...", "```", "file:"))]
        self.assertEqual([l for l in printed if l.strip()], [l for l in on_disk.splitlines() if l.strip()])

    def test_code_accepts_a_bare_name_and_a_package_module(self):
        for name, expected in (("mie_scattering", "python/examples/mie_scattering.py"),
                               ("adjoint/filters.py", "python/adjoint/filters.py"),
                               ("python/simulation.py", "python/simulation.py")):
            proc = run_cli("code", name, "--max-lines", "3")
            self.assertEqual(proc.returncode, 0, f"{name}: {proc.stderr}")
            self.assertIn(f"file:    {expected} (", proc.stdout)

    def test_code_rejects_an_unknown_name(self):
        missing = run_cli("code", "no_such_script")
        self.assertEqual(missing.returncode, 1)
        self.assertIn("list --code", missing.stderr)

    def test_list_code_matches_the_tree(self):
        proc = run_cli("list", "--code")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        on_disk = sorted(p.relative_to(SKILL_ROOT / "doc").as_posix()
                         for p in (SKILL_ROOT / "doc" / "python").rglob("*.py"))
        self.assertEqual(sorted(proc.stdout.splitlines()), on_disk)
        self.assertNotEqual(run_cli("list").stdout, proc.stdout)

    def test_search_scopes(self):
        pages = run_cli("search", "tanh_projection", "--max-results", "0").stdout.splitlines()
        code = run_cli("search", "tanh_projection", "--in", "code", "--max-results", "0").stdout.splitlines()
        both = run_cli("search", "tanh_projection", "--in", "all", "--max-results", "0").stdout.splitlines()

        def rows(lines):
            return [l for l in lines if not l.startswith(("#", "..."))]

        self.assertTrue(rows(pages) and rows(code))
        self.assertTrue(all(r.split(":", 1)[0].endswith(".md") for r in rows(pages)))
        self.assertTrue(all(r.startswith("python/") for r in rows(code)))
        self.assertEqual(rows(both), rows(pages) + rows(code))
        # A page search says that the Python files match too, and how to see them.
        self.assertIn(f"... {len(rows(code))} more matching lines in the bundled Python files", pages[-1])
        self.assertIn('search "tanh_projection" --in code', pages[-1])
        self.assertFalse(any("bundled Python files" in l for l in code + both))
        # No page entry exists for this name, so the header points at the source definition.
        self.assertTrue(pages[0].startswith("# source definition tanh_projection:"), pages[0])

    def test_news_lists_releases_and_prints_the_notes_after_one(self):
        listing = run_cli("news")
        self.assertEqual(listing.returncode, 0, listing.stderr)
        releases = [l.split()[0] for l in listing.stdout.splitlines() if l[:1].isdigit()]
        self.assertGreaterEqual(len(releases), 10)
        newest, previous = releases[0], releases[1]

        notes = run_cli("news", "--since", previous)
        self.assertEqual(notes.returncode, 0, notes.stderr)
        headings = [l for l in notes.stdout.splitlines() if l.startswith("## Meep ")]
        self.assertEqual(headings, [f"## Meep {newest}"])

        none = run_cli("news", "--since", newest)
        self.assertEqual(none.returncode, 0, none.stderr)
        self.assertIn(f"no release after {newest}", none.stdout)

        bad = run_cli("news", "--since", "latest")
        self.assertEqual(bad.returncode, 1)
        self.assertIn("not a version number", bad.stderr)

    def test_snapshot_reports_the_manifest(self):
        manifest = json.loads((SKILL_ROOT / "doc" / "snapshot-manifest.json").read_text(encoding="utf-8"))
        proc = run_cli("snapshot")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn(manifest["commit"], proc.stdout)
        self.assertIn(manifest["commit_date"], proc.stdout)
        self.assertIn(manifest["repository"], proc.stdout)
        self.assertIn("python scripts/refresh_snapshot.py", proc.stdout)
        self.assertIn("installed Meep is the authority", proc.stdout)

    def test_figure_links_are_flagged_as_unresolvable(self):
        with_figure = run_cli("section", "Python_Tutorials/Basics.md", "A Straight Waveguide")
        self.assertEqual(with_figure.returncode, 0, with_figure.stderr)
        self.assertIn("![", with_figure.stdout)
        self.assertTrue(with_figure.stdout.rstrip().endswith(
            "... note: figures are not bundled; the image links above do not resolve."))
        without = run_cli("section", API_PAGE, "Flux Spectra")
        self.assertNotIn("figures are not bundled", without.stdout)


class SyntheticSnapshotTests(unittest.TestCase):
    """Same behaviour on a tiny snapshot, so a refreshed doc tree cannot hide a regression."""

    PAGE = "\n".join(
        [
            "# Guide",
            "",
            "## Alpha",
            "",
            "### Setup",
            "",
            "alpha setup line 1",
            "alpha setup line 2",
            "alpha setup line 3",
            "",
            "## Beta",
            "",
            "### Setup",
            "",
            '<a id="Thing.go"></a>',
            "",
            '<div class="class_members" markdown="1">',
            "",
            "```python",
            "def go(n):",
            "```",
            "",
            "Run the thing.",
            "",
            "</div>",
            "",
            '<a id="helper"></a>',
            "",
            "```python",
            "def helper():",
            "```",
            "",
            "## Gamma",
            "",
            "A figure follows.",
            "",
            "![layout](images/layout.png)",
            "",
        ]
    )
    MODULE = "\n".join(
        [
            '"""Synthetic package module."""',
            "",
            "",
            "class Thing:",
            '    """A thing."""',
            "",
            "    def __init__(self, size=1):",
            "        self.size = size",
            "",
            "    def go(self, n, fast=False):",
            '        """Run the thing quickly."""',
            "        return n",
            "",
            "",
            "def helper():",
            "    return 1",
            "",
            "",
            "def only_in_source(a, b=2):",
            '    """Not on the page."""',
            "    return a + b",
            "",
        ]
    )
    EXAMPLE = "\n".join(
        [
            "import meep as mp",
            "",
            "",
            "def example_only():",
            "    return only_in_source(1)",
            "",
            "",
            "example_only()",
            "",
        ]
    )
    NEWS = "\n".join(
        [
            "# Meep Release Notes",
            "",
            "## Meep 1.3.0",
            "",
            "1/2/2030",
            "",
            "* Third thing.",
            "",
            "## Meep 1.2.0",
            "",
            "1/1/2029",
            "",
            "* Second thing.",
            "",
            "## Meep 1.1.0",
            "",
            "1/1/2028",
            "",
            "* First thing.",
            "",
        ]
    )
    MANIFEST = {
        "repository": "https://example.invalid/meep.git",
        "ref": "main",
        "commit": "a" * 40,
        "commit_date": "2030-01-03T00:00:00+00:00",
        "describe": "v1.3.0-4-gabcdef0",
    }

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        for relative, text in (
            ("docs/Guide.md", self.PAGE),
            ("python/thing.py", self.MODULE),
            ("python/examples/demo.py", self.EXAMPLE),
            ("NEWS.md", self.NEWS),
            ("snapshot-manifest.json", json.dumps(self.MANIFEST)),
        ):
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8", newline="\n")

        # What every printed follow-up command for this snapshot starts with.
        self.cmd = f'python scripts/meep_docs.py --root "{self.root.resolve()}"'

    def tearDown(self):
        self._tmp.cleanup()

    def cli(self, *args: str) -> subprocess.CompletedProcess:
        return run_cli(*args, root=self.root)

    def test_root_without_pages_is_an_error(self):
        with tempfile.TemporaryDirectory() as empty:
            proc = run_cli("list", root=Path(empty))
        self.assertEqual(proc.returncode, 1)
        self.assertIn("no docs/ directory", proc.stderr)

    def test_repeated_heading_needs_and_accepts_occurrence(self):
        self.assertEqual(self.cli("section", "Guide.md", "Setup").returncode, 1)
        first = self.cli("section", "Guide.md", "Setup", "--occurrence", "1")
        second = self.cli("section", "Guide.md", "Beta > Setup")
        self.assertIn("alpha setup line 1", first.stdout)
        self.assertIn("def go(n):", second.stdout)

    def test_truncation_and_continuation(self):
        cut = self.cli("section", "Guide.md", "Alpha", "--max-lines", "4")
        self.assertIn("... truncated: section lines 1-4 of", cut.stdout)
        rest = self.cli(*continuation_args(cut.stdout, self.root))
        self.assertIn("alpha setup line 3", cut.stdout + rest.stdout)

    def test_relative_root_is_named_absolutely_in_printed_commands(self):
        cut = run_cli_from(self.root.parent, "--root", self.root.name, "section", "Guide.md", "Alpha",
                           "--max-lines", "4")
        self.assertEqual(cut.returncode, 0, cut.stderr)
        args = continuation_args(cut.stdout, self.root)  # checks the absolute --root
        rest = run_cli_from(SKILL_ROOT.parent, "--root", str(self.root), *args)  # any working directory
        self.assertIn("alpha setup line 3", cut.stdout + rest.stdout)

    def test_repeated_calls_in_one_process_name_only_their_own_snapshot(self):
        spec = importlib.util.spec_from_file_location("meep_docs_in_process", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module  # dataclasses look their module up while it loads
        self.addCleanup(sys.modules.pop, spec.name, None)
        spec.loader.exec_module(module)

        def call(*args: str) -> str:
            out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
            with contextlib.redirect_stdout(out):
                self.assertEqual(module.main(list(args)), 0)
                out.flush()
            return out.buffer.getvalue().decode("utf-8")

        for _ in range(2):
            here = call("--root", str(self.root), "section", "Guide.md", "Alpha", "--max-lines", "4")
            self.assertNotIn("--root", continuation_args(here, self.root), "an earlier --root was kept")
            bundled = call("section", API_PAGE, "Flux Spectra", "--max-lines", "30")
            continuation_args(bundled)  # names no --root

    def test_symbol_prints_the_page_entry_with_the_source_signature(self):
        sym = self.cli("symbol", "go")
        self.assertEqual(sym.returncode, 0, sym.stderr)
        lines = sym.stdout.splitlines()
        self.assertEqual(lines[0], "symbol:  Thing.go")
        self.assertEqual(lines[1], "page:    Guide.md:15-26 (Guide > Beta > Setup)")
        # The page says go(n); the code says go(self, n, fast=False). Both are shown.
        self.assertEqual(lines[2], "source:  python/thing.py:10  def go(self, n, fast=False)")
        self.assertIn("symbol Thing.go --source", lines[3])
        self.assertIn("def go(n):", sym.stdout)
        self.assertIn("Run the thing.", sym.stdout)
        self.assertNotIn("def helper", sym.stdout)

    def test_source_flag_prints_the_definition_instead(self):
        sym = self.cli("symbol", "go", "--source")
        self.assertEqual(sym.returncode, 0, sym.stderr)
        lines = sym.stdout.splitlines()
        self.assertEqual(lines[:2], ["symbol:  Thing.go", "source:  python/thing.py:10-12 (bundled upstream source)"])
        self.assertIn("    def go(self, n, fast=False):", lines)
        self.assertIn('        """Run the thing quickly."""', lines)
        self.assertNotIn("Run the thing.", lines)

    def test_symbol_without_a_page_entry_falls_back_to_the_sources(self):
        function = self.cli("symbol", "mp.only_in_source()")
        self.assertEqual(function.returncode, 0, function.stderr)
        self.assertIn(
            "source:  python/thing.py:19-21 (bundled upstream source; no API entry in the reference page)",
            function.stdout,
        )
        self.assertIn("def only_in_source(a, b=2):", function.stdout)
        self.assertIn("    return a + b", function.stdout)

        cls = self.cli("symbol", "Thing")
        self.assertEqual(cls.returncode, 0, cls.stderr)
        self.assertIn("class Thing:", cls.stdout)
        self.assertIn("    def __init__(self, size=1):", cls.stdout)
        self.assertNotIn("def go", cls.stdout)  # members are listed, not printed
        self.assertEqual(cls.stdout.split("members (", 1)[1].splitlines()[1].strip(), "go")

    def test_case_is_ignored_only_when_no_spelling_matches(self):
        (self.root / "python" / "upper.py").write_text('class HELPER:\n    """Upper."""\n', encoding="utf-8")
        exact = self.cli("symbol", "HELPER").stdout.splitlines()
        self.assertEqual(exact[:2], [
            "symbol:  HELPER",
            "source:  python/upper.py:1-2 (bundled upstream source; no API entry in the reference page)",
        ])
        self.assertEqual(self.cli("symbol", "helper").stdout.splitlines()[:2],
                         ["symbol:  helper", "page:    Guide.md:27-32 (Guide > Beta > Setup)"])
        # Neither is spelled `Helper`: the page entry is the answer.
        self.assertEqual(self.cli("symbol", "Helper").stdout.splitlines()[0], "symbol:  helper")
        self.assertEqual(self.cli("symbol", "thing.GO").stdout.splitlines()[0], "symbol:  Thing.go")
        self.assertEqual(self.cli("search", "HELPER", "--in", "code").stdout.splitlines()[0],
                         f"# source definition HELPER: {self.cmd} symbol HELPER")

    def test_source_definition_is_cut_and_continued(self):
        cut = self.cli("symbol", "only_in_source", "--max-lines", "2")
        self.assertIn("... truncated: lines 1-2 of 3 shown; 1 not shown.", cut.stdout)
        args = continuation_args(cut.stdout, self.root)
        self.assertEqual(args, ["symbol", "only_in_source", "--source", "--offset", "2", "--max-lines", "2"])
        self.assertIn("    return a + b", self.cli(*args).stdout)

    def test_names_defined_only_in_example_scripts_are_not_symbols(self):
        proc = self.cli("symbol", "example_only")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("API symbol not found", proc.stderr)
        self.assertIn('search "example_only" --in all', proc.stderr)
        self.assertEqual(self.cli("symbol", "example_only", "--source").returncode, 1)

    def test_search_scopes_and_hint(self):
        pages = self.cli("search", "only_in_source").stdout.splitlines()
        self.assertEqual(pages, [
            f"# source definition only_in_source: {self.cmd} symbol only_in_source",
            '... 2 matching lines in the bundled Python files: '
            f'{self.cmd} search "only_in_source" --in code --max-results 8',
        ])
        code = self.cli("search", "only_in_source", "--in", "code").stdout.splitlines()
        self.assertEqual(code, [
            f"# source definition only_in_source: {self.cmd} symbol only_in_source",
            "python/examples/demo.py:5:     return only_in_source(1)",
            "python/thing.py:19: def only_in_source(a, b=2):",
        ])
        both = self.cli("search", "helper", "--in", "all").stdout.splitlines()
        self.assertEqual(both, [
            f"# API symbol helper: {self.cmd} symbol helper",
            'Guide.md:27: <a id="helper"></a>',
            "Guide.md:30: def helper():",
            "python/thing.py:15: def helper():",
        ])
        capped = self.cli("search", "helper", "--in", "all", "--max-results", "1").stdout.splitlines()
        self.assertEqual(capped[1:], [
            'Guide.md:27: <a id="helper"></a>',
            "... truncated: 1 of 3 matching lines shown; narrow the pattern or raise --max-results (0 = all)",
        ])

    def test_code_and_list_code(self):
        listing = self.cli("list", "--code").stdout.splitlines()
        self.assertEqual(listing, ["python/examples/demo.py", "python/thing.py"])
        self.assertEqual(self.cli("list").stdout.splitlines(), ["Guide.md"])
        capped = self.cli("list", "--code", "--limit", "1").stdout.splitlines()
        self.assertEqual(capped, ["python/examples/demo.py", "... truncated: 1 of 2 files shown; rerun with --limit 0"])

        whole = self.cli("code", "demo")
        self.assertEqual(whole.returncode, 0, whole.stderr)
        self.assertEqual(
            whole.stdout.splitlines(),
            ["file:    python/examples/demo.py (8 lines)", "", "```python", *self.EXAMPLE.splitlines(), "```"],
        )
        cut = self.cli("code", "examples/demo.py", "--max-lines", "3")
        self.assertIn("... truncated: code lines 1-3 of 8 shown; 5 not shown.", cut.stdout)
        self.assertIn("incomplete", cut.stdout)
        args = continuation_args(cut.stdout, self.root)
        self.assertEqual(args, ["code", "python/examples/demo.py", "--offset", "3", "--max-lines", "3"])
        self.assertIn("def example_only():", self.cli(*args).stdout)
        self.assertEqual(self.cli("code", "thing.py").stdout.splitlines()[0], "file:    python/thing.py (21 lines)")
        self.assertEqual(self.cli("code", "missing").returncode, 1)

    def test_code_name_shared_by_two_files_needs_a_longer_path(self):
        other = self.root / "python" / "examples" / "more" / "demo.py"
        other.parent.mkdir()
        other.write_text("x = 1\n", encoding="utf-8")
        ambiguous = self.cli("code", "demo")
        self.assertEqual(ambiguous.returncode, 1)
        self.assertIn("ambiguous file 'demo'", ambiguous.stderr)
        self.assertIn("python/examples/demo.py, python/examples/more/demo.py", ambiguous.stderr)
        self.assertEqual(self.cli("code", "examples/demo.py").stdout.splitlines()[0],
                         "file:    python/examples/demo.py (8 lines)")
        self.assertEqual(self.cli("code", "more/demo.py").stdout.splitlines()[0],
                         "file:    python/examples/more/demo.py (1 lines)")

    def test_news(self):
        listing = self.cli("news").stdout.splitlines()
        self.assertEqual(listing[0], "snapshot: 4 commits after release v1.3.0: "
                                     "those changes are in the pages and sources but not yet in NEWS.md")
        self.assertEqual([l.split() for l in listing[1:4]],
                         [["1.3.0", "1/2/2030"], ["1.2.0", "1/1/2029"], ["1.1.0", "1/1/2028"]])
        self.assertIn("news --since <version>", listing[-1])

        notes = self.cli("news", "--since", "v1.1.0").stdout
        self.assertIn("## Meep 1.3.0", notes)
        self.assertIn("* Second thing.", notes)
        self.assertNotIn("First thing", notes)
        self.assertNotIn("## Meep 1.1.0", notes)
        self.assertTrue(notes.startswith("snapshot: 4 commits after release v1.3.0"))

        only_newest = self.cli("news", "--since", "1.2").stdout  # 1.2 sorts before 1.2.0
        self.assertIn("* Second thing.", only_newest)
        self.assertNotIn("Second thing", self.cli("news", "--since", "1.2.0").stdout)

        none = self.cli("news", "--since", "1.3.0")
        self.assertEqual(none.returncode, 0, none.stderr)
        self.assertIn("no release after 1.3.0 in the bundled NEWS.md (newest: 1.3.0)", none.stdout)
        self.assertEqual(self.cli("news", "--since", "newest").returncode, 1)

        whole = read_to_the_end(self, ["news", "--since", "1.1.0", "--max-lines", "3"], root=self.root)
        self.assertIn("news --since 1.1.0 --offset 3 --max-lines 3", whole)
        self.assertIn("* Second thing.", whole)

    def test_news_without_a_release_notes_file_is_an_error(self):
        (self.root / "NEWS.md").unlink()
        proc = self.cli("news")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("refresh the snapshot", proc.stderr)

    def test_snapshot_report(self):
        report = self.cli("snapshot").stdout.splitlines()
        self.assertEqual(report[0], "snapshot: https://example.invalid/meep.git main at v1.3.0-4-gabcdef0")
        self.assertEqual(report[1], f"commit:   {'a' * 40} (2030-01-03T00:00:00+00:00)")
        self.assertTrue(report[2].startswith("ahead:    4 commits after release v1.3.0"))
        self.assertEqual(report[3], "contents: 1 pages, 1 package source files, 1 example scripts; "
                                    "figures are not bundled")

        tagged = dict(self.MANIFEST, describe="v1.3.0-0-gabcdef0")
        (self.root / "snapshot-manifest.json").write_text(json.dumps(tagged), encoding="utf-8")
        self.assertFalse(any(l.startswith("ahead:") for l in self.cli("snapshot").stdout.splitlines()))
        self.assertFalse(self.cli("news").stdout.startswith("snapshot:"))

        for broken in ("{not json", "[]"):
            (self.root / "snapshot-manifest.json").write_text(broken, encoding="utf-8")
            proc = self.cli("snapshot")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("the upstream commit is unknown", proc.stdout.splitlines()[0])

    def test_figure_note(self):
        gamma = self.cli("section", "Guide.md", "Gamma").stdout
        self.assertTrue(gamma.rstrip().endswith("... note: figures are not bundled; the image links above do not resolve."))
        self.assertNotIn("figures are not bundled", self.cli("section", "Guide.md", "Alpha").stdout)


if __name__ == "__main__":
    unittest.main()
