"""Keep SKILL.md and references/ consistent with the bundled snapshot.

These checks read only files inside the skill. After a snapshot refresh they fail
when a cited file moved, an API name used in a code block left the public
exports, a gradient method is not described yet, or a note about a lagging
tutorial stopped being true.
"""

from __future__ import annotations

import ast
import json
import re
import unittest
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parents[1]
DOC_ROOT = SKILL_ROOT / "doc"
API_INDEX = DOC_ROOT / "api-index.json"
GUIDES = [SKILL_ROOT / "SKILL.md", *sorted((SKILL_ROOT / "references").glob("*.md"))]

FENCE_RE = re.compile(r"^```([A-Za-z]*)\s*$")
DOC_PATH_RE = re.compile(r"doc/(?:tests|examples|package-src|notebooks|sphinx)/[A-Za-z0-9_./-]*[A-Za-z0-9_/]")
TEST_NAME_RE = re.compile(r"(?<![\w/])test_[a-z0-9_]+\.py")
#: Names that are in no release; the guides may mention them only to say so.
UNRELEASED_NAMES = ("CCPRPole",)
#: Text that goes stale with every refresh or belongs to one machine.
SNAPSHOT_BOUND = {
    "commit hash": re.compile(r"\b[0-9a-f]{40}\b"),
    "git describe string": re.compile(r"\bv\d+\.\d+\.\d+-\d+-g[0-9a-f]{7,}\b"),
    "source line number": re.compile(r"\.py:\d+"),
    "absolute path": re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]|(?<![\w.])/(?:home|Users|scratch|mnt)/"),
}


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def python_blocks(text: str) -> list[tuple[int, str]]:
    blocks, current, start, language = [], [], 0, None
    for number, line in enumerate(text.splitlines(), start=1):
        match = FENCE_RE.match(line.strip())
        if match and language is None:
            language, current, start = match.group(1).lower(), [], number + 1
        elif line.strip() == "```" and language is not None:
            if language in {"python", "py"}:
                blocks.append((start, "\n".join(current)))
            language = None
        elif language is not None:
            current.append(line)
    return blocks


class GuideSyntaxTests(unittest.TestCase):
    def test_python_code_blocks_parse(self):
        checked = 0
        for path in GUIDES:
            for start, code in python_blocks(read(path)):
                with self.subTest(file=path.name, line=start):
                    ast.parse(code)
                    checked += 1
        self.assertGreater(checked, 3)

    def test_skill_frontmatter_names_the_trigger_cues(self):
        text = read(SKILL_ROOT / "SKILL.md")
        self.assertTrue(text.startswith("---"))
        frontmatter = text.split("---")[1]
        self.assertRegex(frontmatter, r"(?m)^name: fdtdx\s*$")
        description = re.search(r"(?m)^description: (.+)$", frontmatter).group(1)
        self.assertLessEqual(len(description), 1024)
        for cue in ("import fdtdx", "place_objects", "apply_params", "inverse design", "debug"):
            self.assertIn(cue, description)
        # The run-authorization wording stays in the entry point.
        self.assertIn("rules on what may be run before solves", text)
        self.assertIn("--require-backend gpu", text)

    def test_mode_overlap_objective_normalizes_per_frequency_then_reduces(self):
        """references/workflows.md: the differentiable objective must be a per-frequency ratio, then a scalar."""
        try:
            import numpy
        except ImportError:  # pragma: no cover - NumPy is the stand-in for jax.numpy here
            self.skipTest("NumPy is not installed")
        text = read(SKILL_ROOT / "references" / "workflows.md")
        block = next(code for _, code in python_blocks(text) if "def mode_transmission(" in code)
        tree = ast.parse(block)
        helper = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "band_average_transmission")
        namespace = {"jnp": numpy}
        exec(compile(ast.Module(body=[helper], type_ignores=[]), "workflows.md", "exec"), namespace)
        objective = namespace["band_average_transmission"]

        power = numpy.array([1.0, 4.0])
        amplitude = numpy.sqrt(power) * numpy.exp(1j * numpy.array([0.3, -1.1]))  # phases must not matter
        value = objective(amplitude, power)
        self.assertEqual(numpy.ndim(value), 0, "the objective must be a scalar for jax.grad")
        self.assertAlmostEqual(float(value), 1.0)
        # The defect this replaces: sum over frequency first, then divide by the per-frequency reference.
        wrong = numpy.sum(numpy.abs(amplitude) ** 2) / power
        self.assertEqual([round(float(item), 6) for item in wrong], [5.0, 1.25])
        # Half the power at one frequency must show up as that frequency's ratio, not a reweighted sum.
        self.assertAlmostEqual(float(objective(amplitude * numpy.array([1.0, numpy.sqrt(0.5)]), power)), 0.75)

        runner = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "mode_transmission")
        returned = ast.unparse(runner.body[-1])
        self.assertEqual(returned, "return band_average_transmission(amplitude, reference_power)")
        self.assertNotIn("jnp.sum(jnp.abs(amplitude) ** 2) / reference_power", block)

    def test_scripts_named_in_guides_exist(self):
        for path in GUIDES:
            for name in set(re.findall(r"scripts/([A-Za-z0-9_]+\.py)", read(path))):
                with self.subTest(file=path.name, script=name):
                    self.assertTrue((SKILL_ROOT / "scripts" / name).is_file())

    def test_guides_hold_nothing_bound_to_one_snapshot_or_machine(self):
        """The manifest names the snapshot commit; guides cite files and symbols, not line numbers."""
        for path in GUIDES:
            text = read(path)
            for label, pattern in SNAPSHOT_BOUND.items():
                with self.subTest(file=path.name, kind=label):
                    self.assertIsNone(pattern.search(text))


class SnapshotConsistencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        index = json.loads(API_INDEX.read_text(encoding="utf-8"))
        cls.exports = {entry["name"]: entry for entry in index["entries"]}

    def test_cited_snapshot_paths_exist(self):
        found = 0
        for path in GUIDES:
            for cited in set(DOC_PATH_RE.findall(read(path))):
                with self.subTest(file=path.name, cited=cited):
                    self.assertTrue((SKILL_ROOT / cited).exists())
                    found += 1
        self.assertGreater(found, 20)

    def test_bare_test_file_names_exist_in_the_snapshot(self):
        available = {path.name for path in (DOC_ROOT / "tests").rglob("test_*.py")}
        for path in GUIDES:
            for name in set(TEST_NAME_RE.findall(read(path))):
                with self.subTest(file=path.name, test=name):
                    self.assertIn(name, available)

    def test_fdtdx_names_in_code_blocks_are_public_exports(self):
        for path in GUIDES:
            for start, code in python_blocks(read(path)):
                for node in ast.walk(ast.parse(code)):
                    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "fdtdx":
                        with self.subTest(file=path.name, line=start, name=node.attr):
                            self.assertIn(node.attr, self.exports)

    def test_unreleased_names_are_only_mentioned_as_such(self):
        for name in UNRELEASED_NAMES:
            self.assertNotIn(name, self.exports)
            for path in GUIDES:
                for line in read(path).splitlines():
                    if name in line:
                        with self.subTest(file=path.name, line=line[:80]):
                            self.assertIn("not in any release", line)

    def test_every_snapshot_gradient_method_is_documented(self):
        fields = {field["name"]: field for field in self.exports["GradientConfig"]["fields"]}
        methods = re.findall(r"'([a-z_]+)'", fields["method"]["annotation"])
        self.assertGreaterEqual(len(methods), 2)
        table = read(SKILL_ROOT / "references" / "jax-performance.md")
        versions = read(SKILL_ROOT / "references" / "capabilities-and-versioning.md")
        skill = read(SKILL_ROOT / "SKILL.md")
        for method in methods:
            with self.subTest(method=method):
                self.assertIn(f'| `"{method}"` |', table)
                self.assertIn(f"`{method}`", versions)
                self.assertIn(f"`{method}`", skill)
        # Companion fields that change how a method is configured must be named too.
        for name in fields:
            if name.startswith(("adjoint_", "recording_", "num_checkpoints")):
                with self.subTest(field=name):
                    self.assertIn(name, table)

    def test_grid_api_statement_matches_the_snapshot(self):
        names = {field["name"] for field in self.exports["SimulationConfig"]["fields"]}
        self.assertIn("grid", names)
        self.assertNotIn("resolution", names)

    def test_sparam_limits_still_hold_in_the_snapshot_source(self):
        # references/workflows.md states these three facts; re-audit that text if they change.
        sparams = read(DOC_ROOT / "package-src" / "fdtdx" / "utils" / "sparams.py")
        self.assertIn("apply_params(arrays, objects, {}, subkey)", sparams)
        self.assertIn("EnergyThresholdCondition(", sparams)
        wrapper = read(DOC_ROOT / "package-src" / "fdtdx" / "fdtd" / "wrapper.py")
        self.assertIn("Custom stopping conditions are not yet compatible with gradient computation", wrapper)

    def test_silent_backend_fallback_still_holds_in_the_snapshot_source(self):
        # SKILL.md and three references say backend="gpu" turns into "cpu" without raising or logging.
        config = read(DOC_ROOT / "package-src" / "fdtdx" / "config.py")
        self.assertRegex(
            config,
            r'if __name__ == "__main__":\s+logger\.warning\(f"\{str\.upper\(self\.backend\)\} not found, falling back to CPU!"\)'
            r'\s+self\.backend = "cpu"',
        )

    def test_compose_examples_build_objects_with_current_keywords(self):
        """A `compose` command shown in the guides must not print constructor keywords the snapshot dropped."""
        import os
        import subprocess
        import sys

        entries = self.exports
        command_re = re.compile(r"fdtdx_docs\.py compose (\S+) --title \"([^\"]+)\"")
        commands = [match.groups() for path in GUIDES for match in command_re.finditer(read(path))]
        self.assertTrue(commands, "no compose example found in the guides")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        for page, title in commands:
            with self.subTest(page=page, title=title):
                done = subprocess.run(
                    [sys.executable, str(SKILL_ROOT / "scripts" / "fdtdx_docs.py"), "compose", page, "--title", title],
                    cwd=SKILL_ROOT, capture_output=True, text=True, encoding="utf-8", env=env, check=False,
                )
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertTrue(done.stdout.strip(), "the compose example prints no code")
                for node in ast.walk(ast.parse(done.stdout)):
                    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                            and isinstance(node.func.value, ast.Name) and node.func.value.id == "fdtdx"):
                        continue
                    entry = entries.get(node.func.attr)
                    signature = (entry or {}).get("signature") or ""
                    if entry is None or "**" in signature:
                        continue
                    accepted = {field["name"] for field in entry.get("fields", [])}
                    accepted |= set(re.findall(r"[(,]\s*\*?(\w+)", signature))
                    for keyword in node.keywords:
                        if keyword.arg is not None:
                            self.assertIn(keyword.arg, accepted, f"fdtdx.{node.func.attr}({keyword.arg}=...)")

    def test_tutorial_drift_notes_still_apply(self):
        """Each assertion backs one sentence in the references; drop the sentence with the assertion."""
        notebooks = DOC_ROOT / "notebooks"
        # capabilities-and-versioning.md: the materials tutorial denies dispersion support.
        self.assertIn("neither dispersion nor non-linear materials are implemented",
                      read(notebooks / "quickstart" / "02_basic_materials.md"))
        self.assertIn("DispersionModel", self.exports)
        # capabilities-and-versioning.md and workflows.md: tutorials still pass resolution=.
        outdated = [path.name for path in sorted(notebooks.rglob("*.md")) if re.search(r"\bresolution\s*=\s*[\d.]", read(path))]
        self.assertGreaterEqual(len(outdated), 2, outdated)
        self.assertIn("01_2d_simulation.md", outdated)
        # workflows.md: the S-parameter test asserts 99% while its docstring says 90%.
        sparams_test = read(DOC_ROOT / "tests" / "simulation" / "physics" / "test_sparams.py")
        self.assertIn("should exceed 0.90", sparams_test)
        self.assertRegex(sparams_test, r"(?m)^_TOLERANCE = 0\.01\b")


if __name__ == "__main__":
    unittest.main()
