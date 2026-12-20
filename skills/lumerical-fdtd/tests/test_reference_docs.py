"""Solver-free checks on the reference text of the lumerical-fdtd skill.

These tests read Markdown. They need no Lumerical installation and open no
session. They hold the points that are easy to regress: every copyable Python
block parses, the measurement definitions are in place, recipes do not refer to
code the reader cannot see, the guidance on run status, imports, data transfer
and duplicate names is consistent across files, and nothing in the skill is
specific to one machine or treats one release as the rule.

A few recipes are also executed: the far-field helper functions against
synthetic patterns, and the standalone engine runner against a fake engine
process in a temporary directory. No engine binary is ever started.

Run from the repository root:

    python -m unittest discover -s skills/lumerical-fdtd/tests -p test_reference_docs.py -v
"""

from __future__ import annotations

import ast
import inspect
import math
import os
import re
import tempfile
import textwrap
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

SKILL = Path(__file__).resolve().parents[1]
REFERENCES = SKILL / "references"
SKILL_MD = SKILL / "SKILL.md"

# tooling.md documents the helper scripts, whose own wording it quotes, and
# generated/ is machine output, so neither is held to the prose rules below.
PROSE_DOCS = sorted(p for p in REFERENCES.glob("*.md") if p.name != "tooling.md")
ALL_DOCS = sorted(REFERENCES.glob("*.md")) + [SKILL_MD]
# Everything a user of the skill reads or runs.
SHIPPED_TEXT = ALL_DOCS + sorted((SKILL / "scripts").glob("*.py")) + sorted(
    (SKILL / "examples").glob("*.py")) + [SKILL / "agents" / "openai.yaml"]

FENCE = re.compile(
    r"^(?P<indent>[ \t]*)```(?P<lang>[A-Za-z0-9_+-]*)[ \t]*\n"
    r"(?P<body>.*?)"
    r"^(?P=indent)```[ \t]*$",
    re.MULTILINE | re.DOTALL,
)

# Python blocks that are deliberately not standalone Python. Keyed by
# (file name, first non-blank line). Each entry must still exist and must still
# fail to parse, so this list cannot outlive the block it excuses.
KNOWN_FRAGMENTS: dict[tuple[str, str], str] = {}


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def fenced_blocks(path: Path, lang: str | None = None):
    """Yield (line number, language, dedented body) for each fenced block."""
    text = read(path)
    for match in FENCE.finditer(text):
        if lang is not None and match.group("lang") != lang:
            continue
        line = text.count("\n", 0, match.start()) + 1
        yield line, match.group("lang"), textwrap.dedent(match.group("body"))


def first_line(body: str) -> str:
    return next((ln.strip() for ln in body.splitlines() if ln.strip()), "")


def github_slug(heading: str) -> str:
    """Anchor GitHub generates for a heading (enough for these files)."""
    slug = heading.strip().lower()
    slug = re.sub(r"[^\w\- ]", "", slug)
    return slug.replace(" ", "-")


def headings(path: Path) -> set[str]:
    text = FENCE.sub("", read(path))
    return {github_slug(m.group(1)) for m in re.finditer(r"^#{1,6}[ \t]+(.+?)[ \t]*$", text, re.M)}


def python_block(path: Path, marker: str) -> str:
    """The one python block of `path` that contains `marker`."""
    blocks = [body for _line, _lang, body in fenced_blocks(path, "python") if marker in body]
    if len(blocks) != 1:
        raise AssertionError(f"{path.name}: {len(blocks)} python blocks contain {marker!r}")
    return blocks[0]


def definitions(body: str, constants: tuple[str, ...] = ()) -> dict:
    """Execute only the imports, functions, classes and named constants of a block.

    Statements that talk to a session are left out, so a recipe's helper
    functions can be exercised without one.
    """
    kept = []
    for node in ast.parse(body).body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)):
            kept.append(node)
        elif isinstance(node, ast.Assign) and all(
                isinstance(target, ast.Name) and target.id in constants for target in node.targets):
            kept.append(node)
    namespace = {"np": np}
    exec(compile(ast.Module(body=kept, type_ignores=[]), "<reference block>", "exec"), namespace)
    return namespace


class PythonBlocksParse(unittest.TestCase):
    def test_python_blocks_parse(self):
        seen_fragments = set()
        failures = []
        for path in ALL_DOCS:
            for line, _lang, body in fenced_blocks(path, "python"):
                key = (path.name, first_line(body))
                try:
                    ast.parse(body)
                except SyntaxError as exc:
                    if key in KNOWN_FRAGMENTS:
                        seen_fragments.add(key)
                    else:
                        failures.append(f"{path.name}:{line}: {exc.msg} (block starts {key[1]!r})")
                else:
                    self.assertNotIn(
                        key, KNOWN_FRAGMENTS,
                        f"{path.name}:{line} parses now; remove it from KNOWN_FRAGMENTS",
                    )
        self.assertEqual(failures, [], "python blocks that do not parse:\n" + "\n".join(failures))
        self.assertEqual(
            set(KNOWN_FRAGMENTS) - seen_fragments, set(),
            "KNOWN_FRAGMENTS entries that no longer match a block",
        )

    def test_there_are_blocks_to_check(self):
        count = sum(1 for path in ALL_DOCS for _ in fenced_blocks(path, "python"))
        self.assertGreater(count, 40, "the fence parser stopped finding python blocks")


class MeasurementDefinitions(unittest.TestCase):
    def setUp(self):
        self.results = read(REFERENCES / "results.md")
        self.how_to = read(REFERENCES / "how-to.md")

    def table_row(self, label: str) -> str:
        for row in self.results.splitlines():
            if row.startswith("|") and row.split("|")[1].strip().lower().startswith(label.lower()):
                return row
        self.fail(f"results.md has no definitions-table row starting with {label!r}")

    def test_definitions_table_present(self):
        self.assertIn("4*pi*U(theta, phi) / P_rad", self.table_row("Directivity"))
        self.assertIn("P_cone / P_upper", self.table_row("Upper-hemisphere collection fraction"))
        self.assertIn("P_cone / P_injected", self.table_row("Extraction efficiency"))
        self.assertIn("P_rad / P_injected", self.table_row("Radiative efficiency"))
        self.assertIn("P_injected / P_homogeneous", self.table_row("Emission enhancement"))

    def test_table_precedes_the_recipes(self):
        table_at = self.results.index("### Name the quantity before computing it")
        self.assertLess(table_at, self.results.index("farfield3dintegrate(E2, ux, uy, cone_deg"))
        self.assertLess(table_at, self.results.index('fdtd.runanalysis("directivity")'))

    def test_cone_over_hemisphere_is_a_collection_fraction(self):
        self.assertIn("collection_fraction = P_cone / P_upper", self.results)
        self.assertNotIn("A directivity calculation", self.results)
        self.assertNotIn("this is how directivity is computed", self.how_to)
        for line in self.results.splitlines():
            if re.search(r"directivity\w*\s*=", line) and "P_upper" in line:
                self.fail(f"directivity is assigned from the hemisphere power: {line.strip()}")

    def test_both_projection_cases_are_separated(self):
        self.assertIn("**Closed projection in one homogeneous medium.**", self.results)
        self.assertIn("**Substrate-supported emitter, incomplete angular coverage.**", self.results)
        self.assertIn("justify the denominator independently", self.results)

    def test_directivity_recipe_checks_its_own_normalization(self):
        block = next(
            body for _line, _lang, body in fenced_blocks(REFERENCES / "results.md", "python")
            if 'runanalysis("directivity")' in body
        )
        self.assertIn('d["Dtheta"]', block)
        self.assertIn('d["Dphi"]', block)
        self.assertIn("4 * np.pi", block)
        self.assertNotIn("Dtot", self.results)

    def test_injected_power_is_not_called_radiated(self):
        for name, text in (("results.md", self.results), ("how-to.md", self.how_to)):
            for line in text.splitlines():
                if "dipolepower" in line and re.search(r"(power|is what)[^.|]*actually radiated", line):
                    self.fail(f"{name} calls dipolepower the radiated power: {line.strip()}")
        self.assertIn("**injected**", self.how_to)

    def test_closure_is_described_as_a_consistency_check_only(self):
        flat = " ".join(self.results.split())
        self.assertIn("The closure test is a numerical consistency check and nothing more", flat)
        self.assertIn("a projection that reaches only one hemisphere passes it too", flat)
        self.assertNotIn("The closure test is what distinguishes", flat)
        self.assertNotIn("a directivity integrates to 4 pi", flat)
        block = python_block(REFERENCES / "results.md", 'runanalysis("directivity")')
        self.assertIn("Numerical consistency only", block)
        # Coverage is decided before the closure is even computed.
        self.assertLess(block.index("covered = coverage(theta, phi"), block.index("closure ="))

    def test_box_flux_statement_does_not_require_a_lossless_interior(self):
        flat = " ".join(self.results.split())
        self.assertIn("whenever the medium outside the box is homogeneous and lossless, "
                      "whether or not something inside the box absorbs", flat)
        self.assertIn("It shows up as `P_rad` below `P_injected`", flat)
        self.assertNotIn("In a lossless structure the net power through the box equals", flat)
        self.assertNotIn("The two agree only in a lossless structure", flat)

    def test_substrate_row_recomputes_instead_of_relabelling(self):
        row = self.table_row('"Directivity" of an emitter on a substrate')
        self.assertIn("Do not relabel", row)
        self.assertIn("`P_cone / P_upper`", row)
        self.assertIn("farfield3dintegrate", row)
        self.assertNotIn("Report it as a collection fraction", row)


class FarFieldRecipes(unittest.TestCase):
    """The helper functions of the directivity recipes, run on synthetic patterns."""

    def setUp(self):
        self.theta = np.linspace(0.0, math.pi, 91)
        self.phi = np.linspace(0.0, 2.0 * math.pi, 121)
        self.directivity = definitions(python_block(REFERENCES / "results.md",
                                                    'runanalysis("directivity")'))
        self.absolute = definitions(python_block(REFERENCES / "results.md", "def farfield_power("),
                                    constants=("ETA0", "integrate"))

    def test_hemisphere_only_pattern_closes_to_4_pi_and_is_rejected_by_coverage(self):
        coverage = self.directivity["coverage"]
        upper = self.theta[self.theta <= 0.5 * math.pi + 1e-12]
        integrate = getattr(np, "trapezoid", None) or np.trapz
        radiance = np.ones((self.phi.size, upper.size))
        p_upper = integrate(integrate(radiance * np.sin(upper), upper, axis=1), self.phi)
        pseudo_directivity = 4.0 * math.pi * radiance / p_upper     # 4 pi U / P_upper
        closure = integrate(integrate(pseudo_directivity * np.sin(upper), upper, axis=1), self.phi)
        # This is the defect: the closure is satisfied by a hemisphere-only pattern...
        self.assertAlmostEqual(closure / (4.0 * math.pi), 1.0, places=9)
        # ...so coverage has to be what rejects it.
        with self.assertRaises(ValueError):
            coverage(upper, self.phi)
        self.assertEqual(coverage(self.theta, self.phi), "sphere")

    def test_half_space_is_accepted_only_when_the_ground_plane_is_declared(self):
        coverage = self.directivity["coverage"]
        upper = self.theta[self.theta <= 0.5 * math.pi + 1e-12]
        self.assertEqual(coverage(upper, self.phi, pec_ground_plane=True), "half-space")
        self.assertEqual(coverage(self.theta, self.phi, pec_ground_plane=True), "sphere")
        with self.assertRaises(ValueError):                      # theta stops at 120 deg
            coverage(self.theta[:61], self.phi, pec_ground_plane=True)

    def test_incomplete_azimuth_or_missing_pole_is_rejected(self):
        coverage = self.directivity["coverage"]
        with self.assertRaises(ValueError):
            coverage(self.theta, self.phi[:61])                  # half a turn
        with self.assertRaises(ValueError):
            coverage(self.theta, self.phi[:-1])                  # first angle not repeated
        with self.assertRaises(ValueError):
            coverage(self.theta[1:], self.phi)                   # theta does not start at 0

    def test_orientation_helper_raises_rather_than_guessing(self):
        namespace = dict(self.directivity, theta=self.theta, phi=self.phi)
        as_phi_theta = types.FunctionType(self.directivity["as_phi_theta"].__code__, namespace)
        good = np.zeros((self.phi.size, self.theta.size))
        self.assertEqual(as_phi_theta(good).shape, good.shape)
        self.assertEqual(as_phi_theta(good.T).shape, good.shape)
        with self.assertRaises(ValueError):
            as_phi_theta(np.zeros((5, 7)))

    class DipoleFaces:
        """Far field of a z dipole, E = sin(theta) theta_hat, all through face z2."""

        def farfieldexact(self, name, x, y, z, findex):
            field = np.zeros((x.size, 3), dtype=complex)
            if name != "z2":
                return field
            r = np.sqrt(x * x + y * y + z * z)
            rho = np.sqrt(x * x + y * y)
            cos_t, sin_t = z / r, rho / r
            cos_p = np.where(rho > 0, x / np.where(rho > 0, rho, 1.0), 1.0)
            sin_p = np.where(rho > 0, y / np.where(rho > 0, rho, 1.0), 0.0)
            field[:, 0] = sin_t * cos_t * cos_p
            field[:, 1] = sin_t * cos_t * sin_p
            field[:, 2] = -sin_t * sin_t
            return field

    FACES = {"x2": +1, "x1": -1, "y2": +1, "y1": -1, "z2": +1, "z1": -1}

    def test_absolute_far_field_power_of_a_dipole_pattern(self):
        farfield_power = self.absolute["farfield_power"]
        eta0 = self.absolute["ETA0"]
        self.assertAlmostEqual(eta0, 376.730313, places=5)
        for radius in (1.0, 100.0):
            expected = radius ** 2 * (8.0 * math.pi / 3.0) / (2.0 * eta0)
            got = farfield_power(self.DipoleFaces(), self.FACES, self.theta, self.phi, 1, radius=radius)
            with self.subTest(radius=radius):
                self.assertAlmostEqual(got / expected, 1.0, delta=1e-3)

    def test_absolute_power_exposes_what_the_closure_hides(self):
        # Integrating the same far field over the upper hemisphere only gives half
        # the power: against the box flux that is a ratio of 0.5, while a pattern
        # normalized by its own integral would still close to 4 pi.
        farfield_power = self.absolute["farfield_power"]
        upper = self.theta[self.theta <= 0.5 * math.pi + 1e-12]
        whole = farfield_power(self.DipoleFaces(), self.FACES, self.theta, self.phi, 1)
        half = farfield_power(self.DipoleFaces(), self.FACES, upper, self.phi, 1)
        self.assertAlmostEqual(half / whole, 0.5, delta=1e-3)

    def test_independent_check_compares_watts_with_watts(self):
        block = python_block(REFERENCES / "results.md", "def farfield_power(")
        self.assertIn("fdtd.transmission(name)", block)
        self.assertIn("fdtd.sourcepower(f_hz)", block)
        self.assertIn("farfield_over_box = P_far / P_box", block)
        flat = " ".join(read(REFERENCES / "results.md").split())
        self.assertIn("it has not been compared with a live session", flat)


class NoDanglingReferences(unittest.TestCase):
    # Phrases that point at an implementation the reader of this skill cannot open.
    FORBIDDEN = [
        r"that file's",
        r"that code\b",
        r"that working code",
        r"\bthat block\b",
        r"the reference pipeline",
        r"the user's pipeline",
        r"the same pipeline",
        r"existing repo script",
        r"\bclean_power\b",
        r"\borient_directivity\b",
        r"\bassert_design_grid\b",
        r"directional_gradient_test\.json",
    ]

    def test_no_reference_to_unseen_code(self):
        hits = []
        for path in PROSE_DOCS + [SKILL_MD]:
            for number, line in enumerate(read(path).splitlines(), 1):
                for pattern in self.FORBIDDEN:
                    if re.search(pattern, line):
                        hits.append(f"{path.name}:{number}: /{pattern}/ in {line.strip()[:90]!r}")
        self.assertEqual(hits, [], "dangling references:\n" + "\n".join(hits))

    def test_custom_adjoint_states_its_conventions(self):
        text = read(REFERENCES / "sweeps-optimization.md")
        section = text[text.index("### Hand-rolled adjoint"):text.index("## Troubleshooting")]
        for needle in ("exp(-i*omega*t)", "reciprocal", "without a conjugate", "1j*2*pi*f/4",
                       "directional gradient test", "def require_same_grid"):
            self.assertIn(needle, section)

    def test_links_and_anchors_resolve(self):
        broken = []
        for path in ALL_DOCS:
            text = FENCE.sub("", read(path))
            own = headings(path)
            for target in re.findall(r"\]\(([^)\s]+)\)", text):
                if re.match(r"[a-z][a-z0-9+.-]*:", target):
                    continue                      # http:, https:, mailto:
                file_part, _, anchor = target.partition("#")
                if file_part:
                    linked = (path.parent / file_part).resolve()
                    if not linked.exists():
                        broken.append(f"{path.name}: missing file {target}")
                        continue
                    anchors = headings(linked) if linked.suffix == ".md" else set()
                else:
                    anchors = own
                if anchor and anchor not in anchors:
                    broken.append(f"{path.name}: no heading for {target}")
        self.assertEqual(broken, [], "broken links:\n" + "\n".join(broken))

    def test_files_named_in_backticks_exist(self):
        # `references/x.md`, `scripts/x.py` and `examples/x.py` written as code
        # rather than as links are routing too.
        missing = []
        for path in ALL_DOCS:
            for target in re.findall(r"`((?:references|scripts|examples)/[\w./-]+\.(?:md|py|json))`",
                                     read(path)):
                if not (SKILL / target).exists():
                    missing.append(f"{path.name}: {target}")
        self.assertEqual(missing, [], "files that do not exist:\n" + "\n".join(missing))


class RunStatusGuidance(unittest.TestCase):
    def setUp(self):
        self.running = read(REFERENCES / "running.md")
        self.pitfalls = read(REFERENCES / "api-pitfalls.md")

    def test_status_codes_match_installed_lumopt(self):
        self.assertIn('`1` is "run to full simulation time"', self.running)
        self.assertIn('`2` is\n"autoshutoff triggered"', self.running)
        self.assertNotIn("is a mode flag", self.running)

    def test_three_decisions_are_separate_in_both_files(self):
        for needle in ("1. Did the engine finish?",
                       "2. Was temporal decay adequate for this measurement?",
                       "3. Is the reported metric converged within tolerance?"):
            self.assertIn(needle, self.running)
        flat = " ".join(self.pitfalls.split())
        self.assertIn("three separate questions", flat)
        self.assertIn("status and log together", flat)

    def test_autoshutoff_is_not_called_proof_of_convergence(self):
        for path in PROSE_DOCS:
            text = read(path)
            self.assertNotIn("The only line that proves it", text, path.name)
            self.assertNotIn("UNCONVERGED", text, path.name)
            self.assertNotRegex(text, r"\*\*Not converged\.\*\*", path.name)
            self.assertNotIn("is unconverged even though", text, path.name)

    def test_no_universal_99_percent_rule(self):
        for path in PROSE_DOCS:
            self.assertNotRegex(read(path), r">=\s*0\.99\s*\*", f"{path.name} hard-codes the 99% rule")
        self.assertIn("ceiling_fraction", self.running)
        self.assertIn("a threshold on the ratio is a project policy, not a physical test",
                      " ".join(self.running.split()))

    def test_runner_never_overrules_a_genuine_autoshutoff(self):
        block = next(body for _l, _lang, body in fenced_blocks(REFERENCES / "running.md", "python")
                     if "def run_fsp(" in body)
        self.assertIn('termination = "autoshutoff" if _SHUTOFF_FIRED in text else "time_limit"', block)
        self.assertIn('if require_shutoff and termination != "autoshutoff":', block)
        self.assertNotIn("or hit_ceiling", block)


GOOD_LOG = (
    "Starting 2027 total iterations\n"
    "100% complete. Max time remaining: 0 mins, 0 secs. Auto Shutoff: 7.81657e-06\n"
    "Early termination of simulation, the autoshutoff criteria are satisfied.\n"
    "Completed 972 iterations, or 9.58927e-14s of Simulation Time\n"
    "Simulation completed successfully\n"
)


class StandaloneRunner(unittest.TestCase):
    """run_fsp from running.md, executed against a fake engine process."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.block = python_block(REFERENCES / "running.md", "def run_fsp(")
        self.namespace = {}
        exec(compile(self.block, "<running.md run_fsp>", "exec"), self.namespace)
        engine = self.tmp / "fdtd-engine.exe"
        engine.write_text("not an engine", encoding="utf-8")
        self.namespace["FDTD_ENGINE"] = engine
        self.project = self.tmp / "device.fsp"
        self.project.write_text("not a project", encoding="utf-8")
        self.engine_log = self.tmp / "device_p0.log"
        self.calls = []

    def fake_engine(self, log_text=GOOD_LOG, returncode=0):
        """Replace subprocess in the block: records the call, optionally writes a log."""
        real = self.namespace["subprocess"]

        def run(command, cwd=None, env=None, stdout=None, stderr=None, timeout=None):
            self.calls.append({"command": command, "env": dict(env), "cwd": cwd})
            if log_text is not None:
                self.engine_log.write_text(log_text, encoding="utf-8")
            return types.SimpleNamespace(returncode=returncode)

        self.namespace["subprocess"] = types.SimpleNamespace(
            run=run, list2cmdline=real.list2cmdline, STDOUT=real.STDOUT)

    def run_fsp(self, **kwargs):
        return self.namespace["run_fsp"](self.project, gpu=False, **kwargs)

    def previous_logs(self):
        return sorted(self.tmp.glob("device_p0.previous-*.log"))

    # ---- licensing -----------------------------------------------------------

    def test_default_does_not_name_a_licence_server(self):
        signature = inspect.signature(self.namespace["run_fsp"])
        self.assertIsNone(signature.parameters["license_server"].default)
        for block in (body for _l, _lang, body in fenced_blocks(REFERENCES / "running.md", "python")):
            self.assertNotIn('setdefault("ANSYSLMD_LICENSE_FILE"', block)

    def test_child_inherits_the_callers_licence_environment(self):
        self.fake_engine()
        with mock.patch.dict(os.environ, {"ANSYSLMD_LICENSE_FILE": "27000@licences.example"}):
            self.run_fsp()
        self.assertEqual(self.calls[-1]["env"]["ANSYSLMD_LICENSE_FILE"], "27000@licences.example")

    def test_child_gets_no_invented_server_when_the_caller_has_none(self):
        self.fake_engine()
        clean = {k: v for k, v in os.environ.items() if k.upper() != "ANSYSLMD_LICENSE_FILE"}
        with mock.patch.dict(os.environ, clean, clear=True):
            self.run_fsp()
        self.assertNotIn("ANSYSLMD_LICENSE_FILE",
                         {key.upper() for key in self.calls[-1]["env"]})

    def test_explicit_server_overrides_for_the_child_only(self):
        self.fake_engine()
        with mock.patch.dict(os.environ, {"ANSYSLMD_LICENSE_FILE": "27000@licences.example"}):
            self.run_fsp(license_server="1234@other.example")
            self.assertEqual(os.environ["ANSYSLMD_LICENSE_FILE"], "27000@licences.example")
        self.assertEqual(self.calls[-1]["env"]["ANSYSLMD_LICENSE_FILE"], "1234@other.example")

    # ---- the previous engine log ---------------------------------------------

    def test_previous_log_is_moved_aside_and_survives_a_good_run(self):
        self.engine_log.write_text("PREVIOUS RUN\n" + GOOD_LOG, encoding="utf-8")
        self.fake_engine()
        result = self.run_fsp()
        self.assertEqual(result["termination"], "autoshutoff")
        self.assertEqual(result["log"], self.engine_log)
        self.assertEqual(self.previous_logs(), [result["previous_log"]])
        self.assertTrue(result["previous_log"].read_text(encoding="utf-8").startswith("PREVIOUS RUN"))
        self.assertNotIn("PREVIOUS RUN", self.engine_log.read_text(encoding="utf-8"))

    def test_first_run_reports_no_previous_log(self):
        self.fake_engine()
        self.assertIsNone(self.run_fsp()["previous_log"])
        self.assertEqual(self.previous_logs(), [])

    def test_engine_that_writes_no_log_fails_and_keeps_the_previous_one(self):
        # The old log says "completed successfully". The engine dies before opening
        # a new one. That must be a failure, and the old log must still exist.
        self.engine_log.write_text("PREVIOUS RUN\n" + GOOD_LOG, encoding="utf-8")
        self.fake_engine(log_text=None)
        with self.assertRaises(self.namespace["SolveError"]) as raised:
            self.run_fsp()
        self.assertFalse(self.engine_log.exists())
        kept = self.previous_logs()
        self.assertEqual(len(kept), 1)
        self.assertTrue(kept[0].read_text(encoding="utf-8").startswith("PREVIOUS RUN"))
        self.assertIn(kept[0].name, str(raised.exception))

    def test_failed_engine_keeps_the_previous_log(self):
        self.engine_log.write_text("PREVIOUS RUN\n" + GOOD_LOG, encoding="utf-8")
        self.fake_engine(log_text=None, returncode=3)
        with self.assertRaises(self.namespace["SolveError"]):
            self.run_fsp()
        self.assertEqual(len(self.previous_logs()), 1)

    def test_repeated_runs_never_overwrite_an_earlier_log(self):
        self.fake_engine()
        self.run_fsp()
        self.run_fsp()
        self.run_fsp()
        self.assertEqual(len(self.previous_logs()), 2)

    def test_runner_does_not_delete_logs(self):
        self.assertNotIn(".unlink(", self.block)
        sweep = python_block(REFERENCES / "sweeps-optimization.md", "def run_one(row)")
        self.assertNotIn(".unlink(", sweep)
        self.assertIn(".rename(", sweep)
        running = read(REFERENCES / "running.md")
        self.assertIn("**Move a stale `_p0.log` aside before launching.**", running)
        self.assertNotIn("Delete a stale", running)
        self.assertNotRegex(running, r"\| Delete `_p0\.log` before launching")


class ApiRecipes(unittest.TestCase):
    IMPORT_CALL = re.compile(
        r"importnk2\(\s*([A-Za-z_]\w*)\s*,\s*([A-Za-z_]\w*)\s*,\s*([A-Za-z_]\w*)\s*,\s*([A-Za-z_]\w*)\s*\)"
    )

    def test_importnk2_recipes_transfer_every_variable(self):
        checked = 0
        for path in ALL_DOCS:
            for line, _lang, body in fenced_blocks(path, "python"):
                for call in self.IMPORT_CALL.finditer(body):
                    checked += 1
                    for name in call.groups():
                        self.assertIn(
                            f'putv("{name}"', body,
                            f"{path.name}:{line}: importnk2 uses {name} without a putv",
                        )
        self.assertGreaterEqual(checked, 2, "the importnk2 recipes were not found")

    def test_importnk2_is_never_given_permittivity(self):
        for path in ALL_DOCS:
            self.assertNotRegex(read(path), r"importnk2\(\s*eps", path.name)
        geometry = read(REFERENCES / "geometry-materials.md")
        self.assertIn("**refractive index**, not the permittivity", geometry)
        self.assertIn("np.sqrt(np.asarray(eps_grid, dtype=complex))", geometry)

    def test_numeric_putv_does_not_send_a_list(self):
        for path in ALL_DOCS:
            for line, _lang, body in fenced_blocks(path, "python"):
                self.assertNotRegex(body, r"putv\(\s*[\"'][^\"']+[\"']\s*,\s*\[",
                                    f"{path.name}:{line}: putv of a list literal becomes a cell")

    def test_duplicate_name_story_is_per_operation(self):
        pitfalls = read(REFERENCES / "api-pitfalls.md")
        for needle in ('`setnamed("name", prop, value)`', '`getnamed("name", prop)`',
                       '`select("name")`', "smallest value is returned", "getnamednumber"):
            self.assertIn(needle, pitfalls)
        for path in PROSE_DOCS:
            flat = " ".join(read(path).split())
            self.assertNotRegex(flat, r"acts? on the (\*\*)?first(\*\*)? match", path.name)

    def test_install_discovery_snippet_reuses_the_shared_module(self):
        running = read(REFERENCES / "running.md")
        text = running[running.index("### 1a."):running.index("### 1b.")]
        self.assertNotIn("glob.glob", text)
        self.assertNotRegex(text, r"sorted\([^)]*glob")
        order = [text.index(step) for step in ("an explicit path", "`LUMERICAL_HOME`;",
                                               "`AWP_ROOT<ver>`", "a search of the usual install")]
        self.assertEqual(order, sorted(order), "resolution order is listed out of sequence")

        # The snippet is run as written, against a throwaway install tree.
        namespace = {}
        exec(compile(python_block(REFERENCES / "running.md", "def find_lumapi("),
                     "<running.md find_lumapi>", "exec"), namespace)
        namespace["SKILL_SCRIPTS"] = SKILL / "scripts"
        with tempfile.TemporaryDirectory() as tmp:
            lumapi = Path(tmp) / "ANSYS Inc" / "v999" / "Lumerical" / "api" / "python" / "lumapi.py"
            lumapi.parent.mkdir(parents=True)
            lumapi.write_text("", encoding="utf-8")
            self.assertEqual(namespace["find_lumapi"](str(lumapi)), lumapi)
            with self.assertRaises(FileNotFoundError):
                namespace["find_lumapi"](str(Path(tmp) / "nowhere" / "lumapi.py"))


class EntryPointGuidance(unittest.TestCase):
    """Bundled lumapi.py and PyLumerical are described the same way everywhere."""

    def test_the_choice_is_stated_once_and_the_other_files_point_to_it(self):
        running = read(REFERENCES / "running.md")
        section = running[running.index("## 1. Choosing and importing the Python API"):
                          running.index("### 1a.")]
        for needle in ("ansys-lumerical-core", "import ansys.lumerical.core as lumapi",
                       "<install>/api/python/lumapi.py", "Use one per process"):
            self.assertIn(needle, section)
        pylumerical = read(REFERENCES / "pylumerical.md")
        self.assertIn("[running.md](running.md), section 1", " ".join(pylumerical.split()))
        self.assertNotIn("ANSYS Optics", pylumerical)       # discovery folders live in running.md
        skill = read(SKILL_MD)
        self.assertIn("Bundled `lumapi.py` or PyLumerical", skill)

    def test_neither_entry_point_is_described_by_its_history(self):
        for path in ALL_DOCS:
            flat = " ".join(read(path).split())
            self.assertNotRegex(flat, r"(?i)legacy `?lumapi", path.name)
            self.assertNotRegex(flat, r"(?i)legacy (script|command style)", path.name)
            self.assertNotRegex(flat, r"(?i)\bthe newer (PyAnsys|PyLumerical)", path.name)


class GeneralNotPersonal(unittest.TestCase):
    """Nothing shipped is specific to one machine, or makes one release the rule."""

    def test_no_machine_specific_paths_or_license_servers(self):
        patterns = {
            r"\b[ABD-Zabd-z]:[\\/]+(Program Files|ANSYS|Lumerical|Users)": "an install path on a named drive",
            r"\b[A-Za-z]:[\\/]+Users[\\/]": "a user profile path",
            r"\b\d{2,5}@(\d{1,3}\.){3}\d{1,3}\b": "a license server address",
            r"\b\d{3,5}@[A-Za-z0-9]": "a license server address",
        }
        hits = []
        for path in SHIPPED_TEXT:
            for number, line in enumerate(read(path).splitlines(), 1):
                for pattern, what in patterns.items():
                    if re.search(pattern, line):
                        hits.append(f"{path.name}:{number}: {what}: {line.strip()[:80]!r}")
        self.assertEqual(hits, [], "machine-specific content:\n" + "\n".join(hits))

    def test_entry_point_names_no_release(self):
        body = read(SKILL_MD)
        self.assertNotRegex(body, r"\bv\d{3}\b")
        self.assertNotRegex(body, r"\b20\d\d ?R\d")
        self.assertNotRegex(body, r"\b\d+\.\d+\.\d{3,}\b")

    def test_a_quoted_build_is_tied_to_a_release_not_to_this_machine(self):
        for path in SHIPPED_TEXT:
            for number, line in enumerate(read(path).splitlines(), 1):
                self.assertNotRegex(
                    line, r"(?i)\b(on|in) this (install|installation|machine|workstation|system)\b",
                    f"{path.name}:{number}")


class SkillEntryPoint(unittest.TestCase):
    def setUp(self):
        self.text = read(SKILL_MD)
        match = re.match(r"---\n(.*?)\n---\n", self.text, re.DOTALL)
        self.assertIsNotNone(match, "SKILL.md has no frontmatter")
        self.frontmatter = dict(
            line.split(": ", 1) for line in match.group(1).splitlines() if ": " in line
        )

    def test_frontmatter(self):
        self.assertEqual(self.frontmatter.get("name"), "lumerical-fdtd")
        description = self.frontmatter.get("description", "")
        self.assertLessEqual(len(description), 1024)
        for cue in (".fsp", ".lsf", "lumapi", "lumopt", "PyLumerical"):
            self.assertIn(cue, description)
        self.assertIn("generic FDTD", description)
        self.assertIn("FDTD-only", description)
        self.assertNotIn("FDTD/MODE projects", description)

    def test_entry_point_stays_compact_and_asks_before_running(self):
        self.assertLessEqual(len(self.text.splitlines()), 100)
        flat = " ".join(self.text.split())
        self.assertIn("Ask before anything that runs a solver or holds a license seat", flat)
        for covered in ("a solve", "sweep", "optimization", "far-field or directivity export",
                        "opens a Lumerical session"):
            self.assertIn(covered, flat)
        self.assertIn("wait for a yes", flat)
        self.assertIn("do not authorize changed mesh, runtime, resource", flat)

    def test_routing_table_points_only_at_files_that_exist(self):
        targets = re.findall(r"\]\(((?:references|examples)/[^)#\s]+)", self.text)
        self.assertGreater(len(targets), 12)
        for target in targets:
            self.assertTrue((SKILL / target).is_file(), target)
        on_disk = {p.name for p in REFERENCES.glob("*.md")}
        routed = {Path(target).name for target in targets if target.startswith("references/")}
        self.assertEqual(on_disk - routed, set(), "reference files SKILL.md never routes to")

    def test_openai_yaml_has_prompt_and_cues(self):
        yaml_text = read(SKILL / "agents" / "openai.yaml")
        self.assertIn("default_prompt:", yaml_text)
        self.assertIn("$lumerical-fdtd", yaml_text)
        for cue in (".fsp", ".lsf", "lumapi", "lumopt"):
            self.assertIn(cue, yaml_text)


if __name__ == "__main__":
    unittest.main()
