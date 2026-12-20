"""Solver-free checks of the Meep skill's own guidance (no meep import, no simulation, no network).

The workflow code is parsed with ast and, where numpy is available, executed against a
small stand-in for the `meep` module that records what the code does. The guidance is
also checked against the bundled snapshot in `doc/`: commands, headings, paths, call
signatures and version statements. After `scripts/refresh_snapshot.py` has replaced the
snapshot, a failure here names the sentence or command that the new upstream outdated.

Run from the repository root:
    python -m unittest discover -s skills/meep/tests -v
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import math
import os
import re
import shlex
import subprocess
import sys
import types
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:  # the execution tests need numpy; the static ones do not
    np = None

SKILL_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = SKILL_ROOT / "scripts" / "meep_docs.py"
REFERENCES = SKILL_ROOT / "references"
DOC = SKILL_ROOT / "doc"
GUIDANCE = ("SKILL.md", "references/navigation.md", "references/examples.md",
            "references/troubleshooting.md", "references/workflows.md")
BOM = b"\xef\xbb\xbf"

FENCE_RE = re.compile(r"^```([A-Za-z0-9_+-]*)\s*\n(.*?)^```\s*$", re.DOTALL | re.MULTILINE)
COMMAND_RE = re.compile(r"python scripts/meep_docs\.py[^`\n]*")
PLACEHOLDERS = {
    "<Class.method or function>": "load_minus_flux_data",
    "<regex>": "stop_when_fields_decayed",
    "<heading>": "Flux Spectra",
    "<relative-page>": "Python_Tutorials/Basics.md",
    "<section>": "A Straight Waveguide",
    "<example-or-module>": "examples/mie_scattering.py",
    "<installed version>": "1.34.0",
}


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def python_blocks(text: str) -> list[str]:
    return [body for lang, body in FENCE_RE.findall(text) if lang.lower() in ("python", "py")]


def workflow_section(number: int) -> str:
    text = read_text(REFERENCES / "workflows.md")
    match = re.search(rf"^## Workflow {number}:.*?(?=^## Workflow |\Z)", text, re.DOTALL | re.MULTILINE)
    assert match, f"Workflow {number} not found"
    return match.group(0)


def run_cli(args: list[str]) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=SKILL_ROOT, capture_output=True, env=env)


def call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return ""


def prose(text: str) -> str:
    """The text without its fenced code blocks."""
    return re.sub(r"(?ms)^```.*?^```[ \t]*$", "", text)


def package_sources() -> list[Path]:
    return sorted((DOC / "python").glob("*.py")) + sorted((DOC / "python" / "adjoint").glob("*.py"))


def bundled_definitions() -> dict[str, list[ast.AST]]:
    """Classes and functions of the bundled `meep` package sources: `Name` and `Class.method`."""
    found: dict[str, list[ast.AST]] = {}
    for path in package_sources():
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.FunctionDef):
                found.setdefault(node.name, []).append(node)
            elif isinstance(node, ast.ClassDef):
                found.setdefault(node.name, []).append(node)
                for child in node.body:
                    if isinstance(child, ast.FunctionDef):
                        found.setdefault(f"{node.name}.{child.name}", []).append(child)
            elif (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                  and isinstance(node.value, ast.Name) and node.value.id in found):
                alias, target = node.targets[0].id, node.value.id  # e.g. ModeRegion = FluxRegion
                for key in [k for k in found if k == target or k.startswith(target + ".")]:
                    found.setdefault(alias + key[len(target):], []).extend(found[key])
    return found


def call_contract(name: str, defs: dict[str, list[ast.AST]], seen: tuple[str, ...] = ()):
    """What the bundled sources accept when `name` (a function, class or `Class.method`) is called.

    Returns (keyword names, positional limit or None for `*args`, open). `open`
    means part of the signature is not visible here (`**kwargs` handed to code
    outside the bundled sources), so an unknown keyword cannot be called wrong.
    """
    node = defs[name][0]
    bases: list[str] = []
    bound = "." in name
    if isinstance(node, ast.ClassDef):
        bases = [b for b in (getattr(b, "attr", getattr(b, "id", "")) for b in node.bases) if b != "object"]
        init = defs.get(f"{name}.__init__")
        if init is None:  # the constructor is inherited
            for base in bases:
                if base in defs and base not in seen:
                    return call_contract(base, defs, (*seen, name))
            return set(), 0, bool(bases)
        node, bound = init[0], True
    if any(getattr(d, "id", "") == "staticmethod" for d in node.decorator_list):
        bound = False
    args = node.args
    positional = [a.arg for a in args.posonlyargs + args.args][1 if bound else 0:]
    keywords = set(positional[len(args.posonlyargs) - (1 if bound and args.posonlyargs else 0):])
    keywords |= {a.arg for a in args.kwonlyargs}
    limit = None if args.vararg else len(positional)
    is_open = args.kwarg is not None
    if is_open:  # a constructor passes **kwargs on to its base class
        for base in bases:
            if base in defs and base not in seen:
                more, _, is_open = call_contract(base, defs, (*seen, name))
                keywords |= more
                break
    return keywords, limit, is_open


# --------------------------------------------------------------------------- stand-in meep


def build_fake_meep(
    decay_time: float,
    nfreq_peak_fraction: float = 0.125,
    *,
    reference_decay_time: float | None = None,
    scatter_decay_time: float | None = None,
    incident_scale: float = 1.0,
    zero_bins: tuple[int, ...] = (),
    nan_bins: tuple[int, ...] = (),
    source_end: float = 100.0,
    max_steps: float = 1e6,
) -> types.ModuleType:
    """A recording stand-in: flux values depend on the geometry and on load order.

    `decay_time` is when the probe field "decays" (inf: never). The reference run
    (one geometry object) and the scattering run (two) can be given their own
    times. `incident_scale`, `zero_bins` and `nan_bins` shape the source spectrum.
    `source_end` is when the last source turns off (inf: a continuous source).
    Spectra stay finite however long a run lasted, as a truncated DFT would.
    """
    mp = types.ModuleType("meep")
    mp.inf = float("inf")
    mp.Ez = "Ez"
    mp.NO_PARITY = 0
    mp.flux_reads = []  # one entry per get_fluxes call

    def decay_time_for(sim) -> float:
        objects = len(sim.geometry)
        if objects == 1 and reference_decay_time is not None:
            return reference_decay_time
        if objects >= 2 and scatter_decay_time is not None:
            return scatter_decay_time
        return decay_time

    class Vector3:
        def __init__(self, x=0.0, y=0.0, z=0.0):
            self.x, self.y, self.z = x, y, z

    class Record:
        def __init__(self, *args, **kwargs):
            self.args, self.kwargs = args, kwargs

    class FluxRegion(Record):
        def __init__(self, center=None, size=None, **kwargs):
            super().__init__(center=center, size=size, **kwargs)
            self.center = center

    class Flux:
        def __init__(self, sim, nfreq, region):
            self.sim, self.nfreq, self.region = sim, nfreq, region
            self.minus = None
            self.minus_loaded_before_run = False

    def incident(nfreq):
        mid, width = (nfreq - 1) / 2.0, nfreq * nfreq_peak_fraction
        values = [incident_scale * math.exp(-(((i - mid) / width) ** 2)) for i in range(nfreq)]
        for i in zero_bins:
            values[i] = 0.0
        for i in nan_bins:
            values[i] = float("nan")
        return values

    class Simulation:
        instances: list = []

        def __init__(self, cell_size=None, geometry=None, sources=None, boundary_layers=None,
                     resolution=None, **kwargs):
            self.geometry = list(geometry or [])
            self.kwargs = kwargs
            self.events: list[str] = []
            self.t = 0.0
            self.ran = False
            Simulation.instances.append(self)

        def add_flux(self, fcen, df, nfreq, *regions):
            self.events.append("add_flux")
            return Flux(self, nfreq, regions[0])

        def get_flux_data(self, flux):
            self.events.append("get_flux_data")
            return ("flux-data", flux)

        def load_minus_flux_data(self, flux, data):
            self.events.append("load_minus_flux_data")
            flux.minus = data
            flux.minus_loaded_before_run = not self.ran

        def meep_time(self):
            return self.t

        def round_time(self):
            return self.t

        @property
        def fields(self):
            return types.SimpleNamespace(last_source_time=lambda: source_end)

        def run(self, *step_funcs, until=None, until_after_sources=None):
            """Meep's rules: a number is a duration (counted from the end of the sources
            under `until_after_sources`); a condition is called on every step, and under
            `until_after_sources` it ends the run only once the sources have ended."""
            self.events.append("run")
            self.ran = True
            after_sources = until_after_sources is not None
            cond = until_after_sources if after_sources else until
            if not callable(cond):
                self.t = max(self.t, source_end + float(cond)) if after_sources else self.t + float(cond)
                return
            while True:
                self.t += 1.0
                if cond(self) and (not after_sources or self.t >= source_end):
                    return
                if self.t > max_steps:
                    raise AssertionError("stop condition never fired")

    def get_fluxes(flux):
        mp.flux_reads.append(flux)
        inc = incident(flux.nfreq)
        has_scatterer = len(flux.sim.geometry) > 1
        if flux.region.center.x > 0:  # transmission monitor
            return [0.6 * v if has_scatterer else v for v in inc]
        net = [0.7 * v if has_scatterer else v for v in inc]  # incident minus reflected
        subtracted = (
            flux.minus is not None
            and flux.minus_loaded_before_run
            and len(flux.minus[1].sim.geometry) == 1
        )
        return [n - v for n, v in zip(net, inc)] if subtracted else net

    mp.Vector3 = Vector3
    mp.Medium = mp.Block = mp.Source = mp.GaussianSource = mp.PML = Record
    mp.FluxRegion = FluxRegion
    mp.Simulation = Simulation
    mp.get_fluxes = get_fluxes
    mp.get_flux_freqs = lambda flux: [0.1 + 0.001 * i for i in range(flux.nfreq)]
    mp.stop_when_fields_decayed = lambda dt, c, pt, decay_by: (lambda sim: sim.t >= decay_time_for(sim))
    return mp


def run_workflows(decay_time: float, transform=lambda code: code, numbers=(1, 2), **fake_options):
    """Run workflow code blocks against the stand-in module.

    Returns (namespace, fake module, exception or None): a workflow that stops
    itself is a result to inspect, not a test error.
    """
    fake = build_fake_meep(decay_time, **fake_options)
    saved = sys.modules.get("meep")
    sys.modules["meep"] = fake
    namespace: dict = {}
    error = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            for number in numbers:
                for block in python_blocks(workflow_section(number)):
                    exec(compile(transform(block), f"workflows.md#workflow{number}", "exec"), namespace)
    except Exception as exc:  # noqa: BLE001 - the workflow's own stop is what is under test
        error = exc
    finally:
        if saved is None:
            sys.modules.pop("meep", None)
        else:
            sys.modules["meep"] = saved
    return namespace, fake, error


def execute_workflows(decay_time: float, transform=lambda code: code, **fake_options) -> tuple[dict, types.ModuleType]:
    """Run the Workflow 1 and Workflow 2 code blocks; any exception is a test error."""
    namespace, fake, error = run_workflows(decay_time, transform, **fake_options)
    if error is not None:
        raise error
    return namespace, fake


def scattering_sims(fake: types.ModuleType) -> list:
    return [sim for sim in fake.Simulation.instances if len(sim.geometry) >= 2]


RETURN_ON_CEILING = (lambda code: code.replace("max_time=max_time)", 'max_time=max_time, on_ceiling="return")'))


def build_fake_adjoint(run_length: float) -> tuple[types.ModuleType, types.ModuleType, types.ModuleType]:
    """Stand-ins for `meep`, `meep.adjoint` and `autograd`, enough to execute Workflow 7.

    The monitored amplitudes are linear in the design weights (t = weights @ coupling),
    so every objective has an exact gradient. As in the bundled sources: the adjoint
    gradient has one column per frequency, the part that comes through that frequency;
    `update_design` clips the weights to [0, 1] as MaterialGrid does; a call with
    need_gradient=False makes a forward run only; each run starts its clock at zero and
    calls the step functions when it ends. A run lasts `run_length`, or ends just past
    `maximum_run_time` when that comes first.
    """
    rng = np.random.default_rng(7)
    mp = types.ModuleType("meep")
    mpa = types.ModuleType("meep.adjoint")
    autograd = types.ModuleType("autograd")
    autograd.numpy = np
    mp.adjoint = mpa

    class Record:
        def __init__(self, *args, **kwargs):
            self.args, self.kwargs = args, kwargs

    class Volume(Record):
        def __init__(self, center=None, size=None, **kwargs):
            super().__init__(center=center, size=size, **kwargs)
            self.center, self.size = center, size

    class Simulation(Record):
        t = 0.0

        def meep_time(self):
            return self.t

    def at_end(*funcs):
        def _end(sim, todo):
            if todo == "finish":
                for func in funcs:
                    func(sim)
        return _end

    class DesignRegion:
        def __init__(self, design, volume=None, **kwargs):
            self.design, self.center, self.size = design, volume.center, volume.size

    class OptimizationProblem:
        instances: list = []

        def __init__(self, simulation, objective_functions, objective_arguments, design_regions,
                     frequencies, maximum_run_time=None, step_funcs=None, **kwargs):
            (self.objective,) = objective_functions
            self.sim, self.nf = simulation, len(frequencies)
            self.max_time, self.step_funcs = maximum_run_time, list(step_funcs or [])
            self.weights = self.coupling = self.f0 = self.gradient = None
            OptimizationProblem.instances.append(self)

        def _run(self):
            self.sim.t = run_length if run_length < self.max_time else self.max_time + 0.5
            for func in self.step_funcs:
                func(self.sim, "finish")

        def _forward(self, weights):
            self._run()
            if self.coupling is None:
                self.coupling = rng.normal(size=(weights.size, self.nf))
            return self.objective(weights @ self.coupling)

        def update_design(self, rho_vector, beta=None):
            self.weights = np.clip(np.array(rho_vector[0], dtype=float), 0.0, 1.0)

        def __call__(self, rho_vector=None, need_value=True, need_gradient=True, beta=None):
            if rho_vector:
                self.update_design(rho_vector)
            if need_value:
                self.f0 = self._forward(self.weights)
            if need_gradient:
                self._run()  # the adjoint run
                t, h = self.weights @ self.coupling, 1e-6
                dJ = np.array([(self.objective(t + h * e) - self.objective(t - h * e)) / (2 * h)
                               for e in np.eye(self.nf)])
                if dJ.ndim == 2:  # one value per frequency: value k through frequency k
                    dJ = dJ.sum(axis=1)
                grad = (self.coupling * dJ).T  # (frequencies, weights), as DesignRegion.get_gradient builds it
                self.gradient = np.squeeze(grad).T  # and as it returns it
            return self.f0, self.gradient

    mp.Vector3 = mp.MaterialGrid = mp.Block = mp.PML = Record
    mp.Volume, mp.Simulation, mp.at_end = Volume, Simulation, at_end
    mpa.DesignRegion, mpa.OptimizationProblem, mpa.EigenmodeCoefficient = DesignRegion, OptimizationProblem, Record
    return mp, mpa, autograd


ADJOINT_PLACEHOLDERS = dict(
    nx=4, ny=3, low_medium=None, high_medium=None, design_size=None, fixed_geometry=[], cell=None,
    sources=[], dpml=1.0, resolution=10, out_pt=None, out_size=None, frequencies=[0.6, 0.65, 0.7],
    max_time=1000.0,
)


def run_adjoint_workflow(run_length: float, transform=lambda code: code, **placeholders):
    """Execute the Workflow 7 code against the stand-ins: (namespace, problem, exception or None)."""
    mp, mpa, autograd = build_fake_adjoint(run_length)
    names = ("meep", "meep.adjoint", "autograd")
    saved = {name: sys.modules.get(name) for name in names}
    sys.modules.update(zip(names, (mp, mpa, autograd)))
    namespace = {**ADJOINT_PLACEHOLDERS, **placeholders}
    error = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            for block in python_blocks(workflow_section(7)):
                exec(compile(transform(block), "workflows.md#workflow7", "exec"), namespace)
    except Exception as exc:  # noqa: BLE001 - the workflow's own stop is what is under test
        error = exc
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    problems = mpa.OptimizationProblem.instances
    return namespace, (problems[-1] if problems else None), error


# --------------------------------------------------------------------------- tests


class WorkflowCodeTests(unittest.TestCase):
    def test_every_python_block_parses(self):
        checked = 0
        for path in sorted(REFERENCES.glob("*.md")) + [SKILL_ROOT / "SKILL.md"]:
            for block in python_blocks(read_text(path)):
                try:
                    ast.parse(block)
                except SyntaxError as exc:
                    self.fail(f"{path.name}: python block does not parse: {exc}\n{block}")
                checked += 1
        self.assertGreaterEqual(checked, 6)

    def test_decay_runs_carry_a_time_ceiling(self):
        """No run may hand a bare decay condition to until/until_after_sources."""
        bare = []
        for block in python_blocks(read_text(REFERENCES / "workflows.md")):
            for node in ast.walk(ast.parse(block)):
                if isinstance(node, ast.Call) and call_name(node) == "run":
                    for kw in node.keywords:
                        if kw.arg in ("until", "until_after_sources") and call_name(kw.value).startswith(
                            ("stop_when_fields_decayed", "stop_when_energy_decayed")
                        ):
                            bare.append(ast.unparse(node))
        self.assertEqual(bare, [], "decay-only stop conditions without a ceiling")

        helper = next(
            node
            for block in python_blocks(workflow_section(1))
            for node in ast.walk(ast.parse(block))
            if isinstance(node, ast.FunctionDef) and node.name == "run_to_decay"
        )
        source = ast.unparse(helper)
        arguments = [a.arg for a in helper.args.args]
        self.assertIn("max_time", arguments)
        self.assertIn("meep_time()", source)
        self.assertIn("time_ceiling", source)
        # The ceiling sits in `until`: under `until_after_sources` it could not end the run
        # before the sources do. The decay test applies the after-sources rule itself.
        runs = [n for n in ast.walk(helper) if isinstance(n, ast.Call) and call_name(n) == "run"]
        self.assertEqual([[kw.arg for kw in n.keywords] for n in runs], [["until"]])
        self.assertIn("fields.last_source_time()", source)
        # Reaching the ceiling stops the script unless the caller opts out.
        defaults = dict(zip(reversed(arguments), reversed(helper.args.defaults)))
        self.assertEqual(ast.literal_eval(defaults["on_ceiling"]), "raise")
        self.assertIn("raise UnconvergedRun", source)

    def test_rt_workflow_builds_the_scatterer_in_a_second_simulation(self):
        code = "\n".join(python_blocks(workflow_section(2)))
        tree = ast.parse(code)
        self.assertNotIn("reset_meep", code)

        make_sim = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "make_sim")
        self.assertEqual(make_sim.args.args[0].arg, "structure")
        conditional = [n for n in ast.walk(make_sim) if isinstance(n, ast.If) and "structure" in ast.unparse(n.test)]
        self.assertTrue(conditional, "make_sim never branches on `structure`")
        self.assertIn("geometry.append", ast.unparse(conditional[0]))
        returned = next(n for n in ast.walk(make_sim) if isinstance(n, ast.Return))
        self.assertEqual(call_name(returned.value), "Simulation")
        self.assertIn("geometry=geometry", ast.unparse(returned.value))

        built = {}  # variable name -> structure flag
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and call_name(node.value) == "make_sim":
                flag = next(kw.value.value for kw in node.value.keywords if kw.arg == "structure")
                built[node.targets[0].id] = (flag, node.lineno)
        self.assertEqual(sorted(flag for flag, _ in built.values()), [False, True])
        scatter_var = next(name for name, (flag, _) in built.items() if flag)

        def first_line(method: str) -> int:
            lines = [
                n.lineno
                for n in ast.walk(tree)
                if isinstance(n, ast.Call) and call_name(n) == method and scatter_var in
                [a.id for a in ast.walk(n) if isinstance(a, ast.Name)]
            ]
            self.assertTrue(lines, f"{method} is never applied to the scattering simulation")
            return min(lines)

        self.assertLess(first_line("add_monitors"), first_line("load_minus_flux_data"))
        self.assertLess(first_line("load_minus_flux_data"), first_line("run_to_decay"))

    def test_rt_steps_and_code_comments_share_one_order(self):
        section = workflow_section(2)
        prose = [int(n) for n in re.findall(r"^(\d)\. ", section.split("```")[0], re.MULTILINE)]
        code = "\n".join(python_blocks(section))
        comments = [(int(m.group(1)), m.start()) for m in re.finditer(r"^# (\d)\. ", code, re.MULTILINE)]
        self.assertEqual(prose, [1, 2, 3, 4, 5])
        self.assertEqual([n for n, _ in comments], prose)
        position = dict(comments)
        self.assertLess(position[3], code.index("make_sim(structure=True"))
        self.assertLess(position[4], code.index("load_minus_flux_data("))
        self.assertLess(code.index("load_minus_flux_data("), position[5])

    @unittest.skipIf(np is None, "numpy is needed to execute the workflow code")
    def test_rt_workflow_runs_correctly_against_a_stand_in_meep(self):
        ns, fake = execute_workflows(decay_time=300.0)
        reference, scattering = fake.Simulation.instances[-2:]
        self.assertEqual(len(reference.geometry), 1)
        self.assertEqual(len(scattering.geometry), 2, "the scattering run has no scatterer")
        self.assertEqual(scattering.events, ["add_flux", "add_flux", "load_minus_flux_data", "run"])
        self.assertEqual((ns["ref_stop"], ns["stop"]), ("decayed", "decayed"))

        mid = ns["nfreq"] // 2
        self.assertAlmostEqual(float(ns["R"][mid]), 0.3, places=12)
        self.assertAlmostEqual(float(ns["T"][mid]), 0.6, places=12)
        self.assertTrue(np.isnan(ns["R"][0]) and np.isnan(ns["T"][-1]), "weak bins were not rejected")
        self.assertGreater(int((~ns["usable"]).sum()), 0)
        self.assertTrue(np.all(np.isfinite(ns["R"][ns["usable"]])))
        self.assertAlmostEqual(ns["peak"], float(np.max(ns["incident"])), places=12)
        self.assertGreater(ns["peak"], 0.0)

    @unittest.skipIf(np is None, "numpy is needed to execute the workflow code")
    def test_stand_in_exposes_the_reference_run_twice_mistake(self):
        """Guards the test above: without the scatterer the stand-in returns R=0, T=1."""
        ns, _ = execute_workflows(300.0, lambda code: code.replace("structure=True", "structure=False"))
        mid = ns["nfreq"] // 2
        self.assertAlmostEqual(float(ns["R"][mid]), 0.0, places=12)
        self.assertAlmostEqual(float(ns["T"][mid]), 1.0, places=12)

    def test_run_that_never_decays_stops_at_the_ceiling_and_raises(self):
        ns, fake, error = run_workflows(float("inf"), numbers=(1,))
        self.assertIsNotNone(error, "a run that hit its ceiling was allowed to continue")
        self.assertEqual(type(error).__name__, "UnconvergedRun")
        self.assertIsInstance(error, RuntimeError)
        self.assertNotIn("stop_reason", ns)
        (sim,) = fake.Simulation.instances
        self.assertLessEqual(sim.t, 2000 + 1.0)

    def test_ceiling_status_is_returned_only_on_request(self):
        opt_in = lambda code: code.replace("max_time=2000)", 'max_time=2000, on_ceiling="return")')  # noqa: E731
        ns, _, error = run_workflows(float("inf"), opt_in, numbers=(1,))
        self.assertIsNone(error)
        self.assertEqual(ns["stop_reason"], "time_ceiling")
        ns, _, error = run_workflows(300.0, numbers=(1,))
        self.assertIsNone(error)
        self.assertEqual(ns["stop_reason"], "decayed")

    def test_ceiling_ends_a_run_whose_sources_never_end(self):
        """A continuous source never turns off; the ceiling must end the run anyway."""
        ns, fake, error = run_workflows(float("inf"), numbers=(1,), source_end=float("inf"))
        self.assertEqual(type(error).__name__, "UnconvergedRun")
        (sim,) = fake.Simulation.instances
        self.assertLessEqual(sim.t, 2000 + 1.0)

    def test_ceiling_wins_when_decay_is_first_seen_on_the_same_step(self):
        ns, fake, error = run_workflows(2000.0, numbers=(1,))
        self.assertEqual(type(error).__name__, "UnconvergedRun", "decay seen at the ceiling was trusted")
        (sim,) = fake.Simulation.instances
        self.assertEqual(sim.t, 2000.0)
        ns, fake, error = run_workflows(1999.0, numbers=(1,))
        self.assertIsNone(error)
        self.assertEqual(ns["stop_reason"], "decayed")

    def test_decay_counts_only_after_the_sources_end(self):
        ns, fake, error = run_workflows(50.0, numbers=(1,), source_end=400.0)
        self.assertIsNone(error)
        self.assertEqual(ns["stop_reason"], "decayed")
        (sim,) = fake.Simulation.instances
        self.assertGreaterEqual(sim.t, 400.0, "the run ended while the source was still on")
        self.assertLessEqual(sim.t, 401.0)

    @unittest.skipIf(np is None, "numpy is needed to execute the workflow code")
    def test_rt_workflow_stops_after_an_unconverged_reference_run(self):
        ns, fake, error = run_workflows(300.0, reference_decay_time=float("inf"))
        self.assertEqual(type(error).__name__, "UnconvergedRun")
        self.assertEqual(fake.flux_reads, [], "fluxes were read from an unconverged reference run")
        self.assertEqual(scattering_sims(fake), [], "a scattering run was built on a failed reference")
        for name in ("incident", "R", "T", "usable"):
            self.assertNotIn(name, ns)
        self.assertLessEqual(fake.Simulation.instances[-1].t, ns["max_time"] + 1.0)

    @unittest.skipIf(np is None, "numpy is needed to execute the workflow code")
    def test_rt_workflow_gives_no_spectra_from_an_unconverged_scattering_run(self):
        ns, fake, error = run_workflows(300.0, scatter_decay_time=float("inf"))
        self.assertEqual(type(error).__name__, "UnconvergedRun")
        self.assertEqual(ns["ref_stop"], "decayed")
        (scattering,) = scattering_sims(fake)
        self.assertLessEqual(scattering.t, ns["max_time"] + 1.0)
        self.assertTrue(all(flux.sim is not scattering for flux in fake.flux_reads),
                        "fluxes were read from the unconverged scattering run")
        for name in ("stop", "R", "T", "usable"):
            self.assertNotIn(name, ns)

    @unittest.skipIf(np is None, "numpy is needed to execute the workflow code")
    def test_stand_in_gives_finite_spectra_when_the_ceiling_check_is_bypassed(self):
        """Guards the two tests above: only the explicit opt-in yields numbers, with the status attached."""
        ns, _ = execute_workflows(300.0, RETURN_ON_CEILING, reference_decay_time=float("inf"),
                                  scatter_decay_time=float("inf"))
        self.assertEqual((ns["ref_stop"], ns["stop"]), ("time_ceiling", "time_ceiling"))
        self.assertGreater(int(np.isfinite(ns["T"]).sum()), 50)

    @unittest.skipIf(np is None, "numpy is needed to execute the workflow code")
    def test_rt_workflow_rejects_an_incident_spectrum_without_a_positive_peak(self):
        cases = {
            "all zero": {"incident_scale": 0.0},
            "all non-finite": {"nan_bins": tuple(range(100))},
            "zero or non-finite": {"zero_bins": tuple(range(0, 100, 2)), "nan_bins": tuple(range(1, 100, 2))},
        }
        for label, options in cases.items():
            with self.subTest(incident=label):
                ns, fake, error = run_workflows(300.0, **options)
                self.assertIsInstance(error, RuntimeError)
                self.assertNotEqual(type(error).__name__, "UnconvergedRun")
                self.assertIn("incident spectrum", str(error))
                self.assertEqual(ns["nfreq"], 100)
                self.assertEqual(scattering_sims(fake), [], "a scattering run followed an empty incident spectrum")
                for name in ("R", "T", "usable"):
                    self.assertNotIn(name, ns)

    @unittest.skipIf(np is None, "numpy is needed to execute the workflow code")
    def test_zero_and_non_finite_bins_are_excluded_without_help_from_the_threshold(self):
        no_threshold = lambda code: code.replace("min_fraction = 1e-3", "min_fraction = 0.0")  # noqa: E731
        ns, _ = execute_workflows(300.0, no_threshold, zero_bins=(48,), nan_bins=(52,))
        self.assertEqual(ns["min_fraction"], 0.0, "the threshold line changed; update this test")
        usable = ns["usable"]
        self.assertFalse(usable[48] or usable[52])
        self.assertEqual(int((~usable).sum()), 2)
        for name in ("R", "T"):
            self.assertTrue(np.isnan(ns[name][48]) and np.isnan(ns[name][52]))
            self.assertTrue(np.all(np.isfinite(ns[name][usable])))
        self.assertAlmostEqual(float(ns["R"][50]), 0.3, places=12)
        self.assertAlmostEqual(float(ns["T"][50]), 0.6, places=12)


@unittest.skipIf(np is None, "numpy is needed to execute the workflow code")
class AdjointWorkflowTests(unittest.TestCase):
    """Workflow 7's code against stand-ins that follow the bundled meep.adjoint sources."""

    @staticmethod
    def compared(ns):
        """The two sides the workflow prints: differences and adjoint gradient at the same indices."""
        return ns["fd"], ns["adjoint"][ns["idx"]]

    def test_gradient_check_compares_like_with_like(self):
        ns, _, error = run_adjoint_workflow(300.0)
        self.assertIsNone(error)
        self.assertEqual(np.ndim(ns["value"]), 0)
        self.assertEqual(np.shape(ns["gradient"]), (12, 3), "one column per frequency")
        self.assertEqual(np.shape(ns["fd"]), (5,))
        np.testing.assert_allclose(*self.compared(ns), rtol=1e-3)

    def test_stand_in_exposes_a_check_against_one_frequency_column(self):
        """Guards the test above: one column instead of the sum disagrees with the differences."""
        ns, _, error = run_adjoint_workflow(300.0, lambda code: code.replace("adjoint.sum(axis=1)", "adjoint[:, 0]"))
        self.assertIsNone(error)
        self.assertFalse(np.allclose(*self.compared(ns), rtol=1e-3))

    def test_per_frequency_objective_is_compared_column_by_column(self):
        per_frequency = lambda code: code.replace("return npa.mean(npa.abs(t) ** 2)", "return npa.abs(t) ** 2")  # noqa: E731
        ns, _, error = run_adjoint_workflow(300.0, per_frequency)
        self.assertIsNone(error)
        self.assertEqual(np.shape(ns["value"]), (3,), "the objective line changed; update this test")
        self.assertEqual(np.shape(ns["fd"]), (5, 3))
        np.testing.assert_allclose(*self.compared(ns), rtol=1e-3)

    def test_each_difference_starts_from_the_original_weights(self):
        """The objective is quadratic in the weights, so central differences from the original
        design are exact at any step; differences taken from a drifted design are not."""
        large_step = lambda code: code.replace("db = 1e-4", "db = 0.05")  # noqa: E731
        ns, _, error = run_adjoint_workflow(300.0, large_step)
        self.assertIsNone(error)
        np.testing.assert_allclose(*self.compared(ns), rtol=1e-6)
        no_copy = lambda code: large_step(code).replace("w = weights.copy()", "w = weights")  # noqa: E731
        ns, _, error = run_adjoint_workflow(300.0, no_copy)
        self.assertIsNone(error)
        self.assertFalse(np.allclose(*self.compared(ns), rtol=1e-3), "the stand-in no longer shows drift")

    def test_sampled_weights_stay_inside_the_bounds(self):
        """Weights within `db` of 0 or 1 would be clipped, so their differences would be one-sided."""
        at_bounds = lambda code: code.replace(  # noqa: E731
            "weights = np.full(nx * ny, 0.5)", "weights = np.where(np.arange(nx * ny) < 7, 0.0, 0.5)")
        ns, _, error = run_adjoint_workflow(300.0, at_bounds)
        self.assertIsNone(error)
        self.assertEqual(sorted(ns["idx"]), [7, 8, 9, 10, 11])
        np.testing.assert_allclose(*self.compared(ns), rtol=1e-3)
        unfiltered = lambda code: at_bounds(code).replace(  # noqa: E731
            "np.flatnonzero((weights >= db) & (weights <= 1 - db))", "np.arange(weights.size)")
        ns, _, error = run_adjoint_workflow(300.0, unfiltered)
        self.assertIsNone(error)
        self.assertFalse(np.allclose(*self.compared(ns), rtol=1e-3), "the stand-in no longer clips")

    def test_design_weights_are_handed_back_after_the_check(self):
        ns, opt, error = run_adjoint_workflow(300.0)
        self.assertIsNone(error)
        np.testing.assert_array_equal(opt.weights, ns["weights"])
        ns, opt, _ = run_adjoint_workflow(300.0, lambda code: code.replace("opt.update_design([weights])", "pass"))
        self.assertFalse(np.array_equal(opt.weights, ns["weights"]), "the stand-in no longer shifts the weights")

    def test_gradient_shapes_with_one_weight_or_one_frequency(self):
        """DesignRegion.get_gradient squeezes axes of length one; the check restores them."""
        per_frequency = lambda code: code.replace("return npa.mean(npa.abs(t) ** 2)", "return npa.abs(t) ** 2")  # noqa: E731
        for size, frequencies in (((1, 1), [0.6, 0.65, 0.7]), ((1, 1), [0.6]), ((2, 2), [0.6])):
            for objective, transform in (("one number", lambda code: code), ("per frequency", per_frequency)):
                with self.subTest(size=size, frequencies=len(frequencies), objective=objective):
                    ns, _, error = run_adjoint_workflow(300.0, transform, nx=size[0], ny=size[1],
                                                        frequencies=frequencies)
                    self.assertIsNone(error)
                    np.testing.assert_allclose(*self.compared(ns), rtol=1e-3)

    def test_small_designs_check_every_eligible_weight(self):
        ns, _, error = run_adjoint_workflow(300.0, lambda code: code.replace("weights = np.full(nx * ny, 0.5)",
                                                                             "weights = np.full(nx * ny, 0.5); weights[3:] = 0.0"))
        self.assertIsNone(error)
        self.assertEqual(sorted(ns["idx"]), [0, 1, 2])
        np.testing.assert_allclose(*self.compared(ns), rtol=1e-3)
        ns, _, error = run_adjoint_workflow(300.0, lambda code: code.replace("weights = np.full(nx * ny, 0.5)",
                                                                             "weights = np.zeros(nx * ny)"))
        self.assertIsInstance(error, RuntimeError)
        self.assertIn("nothing to check", str(error))
        self.assertNotIn("fd", ns)

    def test_every_run_is_checked_against_the_ceiling(self):
        ns, _, error = run_adjoint_workflow(float("inf"))
        self.assertIsInstance(error, RuntimeError)
        self.assertIn("maximum_run_time", str(error))
        self.assertNotIn("fd", ns, "the gradient check ran after an unconverged run")
        self.assertEqual(len(ns["run_end_times"]), 2, "one forward and one adjoint run")
        ns, _, error = run_adjoint_workflow(300.0)
        self.assertIsNone(error)
        self.assertEqual(len(ns["run_end_times"]), 2 + 2 * 5, "the finite-difference runs were not recorded")


class GuidanceTextTests(unittest.TestCase):
    def test_near_to_far_prerequisites_are_stated(self):
        section = workflow_section(4)
        for phrase in ("homogeneous", "isotropic", "PML", "non-periodic", "weight"):
            self.assertIn(phrase, section)
        self.assertLess(section.index("Prerequisites"), section.index("add_near2far("))

    def test_saved_flux_data_rule_is_consistent(self):
        workflows = workflow_section(2)
        troubleshooting = read_text(REFERENCES / "troubleshooting.md")
        for text in (workflows, troubleshooting):
            self.assertIn("chunk_layout", text)
            self.assertIn("split_chunks_evenly=False", text)
        self.assertRegex(workflows, r"same number of MPI processes")

    def test_resolution_doubling_is_not_mandatory(self):
        troubleshooting = read_text(REFERENCES / "troubleshooting.md")
        self.assertNotRegex(troubleshooting, r"(?m)^1\. Double `resolution`\.\s*$")
        self.assertIn("not a requirement", troubleshooting)
        self.assertIn("doubling resolution is optional", read_text(SKILL_ROOT / "SKILL.md"))

    def test_no_byte_order_marks(self):
        paths = [SKILL_ROOT / "SKILL.md", SKILL_ROOT / "agents" / "openai.yaml", *REFERENCES.glob("*.md"),
                 *(SKILL_ROOT / "scripts").glob("*.py")]
        for path in paths:
            self.assertFalse(path.read_bytes().startswith(BOM), f"{path.name} starts with a BOM")

    def test_trigger_metadata(self):
        skill = read_text(SKILL_ROOT / "SKILL.md")
        front = skill.split("---")[1]
        self.assertRegex(front, r"(?m)^name: meep$")
        description = re.search(r"(?m)^description: (.+)$", front).group(1)
        self.assertIn("Generic FDTD requests alone do not select Meep.", description)
        self.assertIn("installed Meep version", description)
        self.assertNotRegex(description, r": |\s#")  # stays a plain YAML scalar

        agent = read_text(SKILL_ROOT / "agents" / "openai.yaml")
        prompt = re.search(r'(?m)^  default_prompt: "(.+)"$', agent)
        self.assertIsNotNone(prompt, "agents/openai.yaml has no default_prompt")
        self.assertIn("$meep", prompt.group(1))


class RecommendedCommandTests(unittest.TestCase):
    def commands(self) -> list[tuple[str, str]]:
        found = []
        for rel in GUIDANCE:
            for raw in COMMAND_RE.findall(read_text(SKILL_ROOT / rel)):
                command = raw.strip().rstrip("|").strip()
                for placeholder, value in PLACEHOLDERS.items():
                    command = command.replace(placeholder, value)
                found.append((rel, command))
        return found

    def example_rows(self) -> list[list[str]]:
        """Rows of the request table in examples.md: [request, page, section title, script]."""
        table = read_text(REFERENCES / "examples.md").split("## Request to example", 1)[1].split("\n## ", 1)[0]
        rows = [[cell.strip().strip("`") for cell in line.strip().strip("|").split("|")]
                for line in table.splitlines() if line.startswith("|")]
        self.assertEqual(rows[0], ["Request", "Tutorial page", "Section title", "Script"])
        return rows[2:]

    def test_every_recommended_command_exits_zero(self):
        commands = self.commands()
        self.assertGreaterEqual(len(commands), 25)
        self.assertEqual({rel for rel, _ in commands}, set(GUIDANCE), "a guidance file names no command")
        for rel, command in commands:
            with self.subTest(doc=rel, command=command):
                self.assertNotRegex(command, r"<[^>]+>", "placeholder without a test value")
                parts = shlex.split(command)
                proc = run_cli(parts[2:])
                self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))
                self.assertTrue(proc.stdout.strip(), "command printed nothing")

    def test_every_example_row_resolves(self):
        rows = self.example_rows()
        self.assertGreaterEqual(len(rows), 20)
        for request, page, title, script in rows:
            with self.subTest(request=request):
                composed = run_cli(["compose", page, "--title", title, "--lang", "py", "--max-lines", "8"])
                self.assertEqual(composed.returncode, 0, composed.stderr.decode("utf-8", "replace"))
                self.assertIn("```py", composed.stdout.decode("utf-8"))
                section = run_cli(["section", page, title, "--max-lines", "3"])
                self.assertEqual(section.returncode, 0, section.stderr.decode("utf-8", "replace"))
                self.assertTrue(script.startswith("examples/") and (DOC / "python" / script).is_file(), script)
                printed = run_cli(["code", script, "--max-lines", "3"])
                self.assertEqual(printed.returncode, 0, printed.stderr.decode("utf-8", "replace"))
                self.assertIn(f"file:    python/{script} (", printed.stdout.decode("utf-8"))

    def test_listed_api_headings_resolve(self):
        text = read_text(REFERENCES / "navigation.md")
        section = text.split("## High-Value API Sections In Python_User_Interface", 1)[1].split("\n## ", 1)[0]
        bullets = [line for line in section.splitlines() if line.startswith("- ")]
        self.assertGreaterEqual(len(bullets), 10)
        for bullet in bullets:
            head = bullet.split("(", 1)[0]
            repeated = "--occurrence" in bullet
            for heading in re.findall(r"`([^`]+)`", head):
                with self.subTest(heading=heading):
                    plain = run_cli(["section", "Python_User_Interface.md", heading, "--max-lines", "3"])
                    if not repeated:
                        self.assertEqual(plain.returncode, 0, plain.stderr.decode("utf-8", "replace"))
                        continue
                    self.assertEqual(plain.returncode, 1, "listed as repeated but resolves uniquely")
                    for n in re.findall(r"--occurrence (\d+)", bullet):
                        picked = run_cli(["section", "Python_User_Interface.md", heading,
                                          "--occurrence", n, "--max-lines", "3"])
                        self.assertEqual(picked.returncode, 0, picked.stderr.decode("utf-8", "replace"))

    def test_repeated_run_heading_is_described_correctly(self):
        """navigation.md and troubleshooting.md say the first copy holds `run` and the stop conditions."""
        for rel in ("references/navigation.md", "references/troubleshooting.md"):
            self.assertRegex(read_text(SKILL_ROOT / rel), r"`Run and Step Functions`[^\n]*`--occurrence 1`", rel)
        first = run_cli(["section", "Python_User_Interface.md", "Run and Step Functions", "--occurrence", "1"])
        second = run_cli(["section", "Python_User_Interface.md", "Run and Step Functions", "--occurrence", "2"])
        first, second = first.stdout.decode("utf-8"), second.stdout.decode("utf-8")
        for name in ("Simulation.run", "stop_when_fields_decayed", "stop_when_dft_decayed", "stop_after_walltime"):
            self.assertIn(f'<a id="{name}"></a>', first)
        self.assertNotIn("<a id=", second)
        self.assertNotIn("```", second)


class SnapshotTests(unittest.TestCase):
    """The bundled tree is the lean set that scripts/refresh_snapshot.py writes, and nothing else."""

    def manifest(self) -> dict:
        return json.loads((DOC / "snapshot-manifest.json").read_text(encoding="utf-8"))

    def files(self) -> list[str]:
        return sorted(p.relative_to(DOC).as_posix() for p in DOC.rglob("*") if p.is_file())

    def test_manifest_records_the_upstream_commit(self):
        manifest = self.manifest()
        self.assertEqual(manifest["tool"], "skills/meep/scripts/refresh_snapshot.py")
        self.assertRegex(manifest["repository"], r"^https://\S+\.git$")
        self.assertRegex(manifest["commit"], r"^[0-9a-f]{40}$")
        self.assertRegex(manifest["commit_date"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(Z|[+-]\d{2}:\d{2})$")
        self.assertTrue(manifest["ref"])
        self.assertIsInstance(manifest["ref_is_default_branch"], bool)
        if manifest["describe"]:
            self.assertTrue(manifest["describe"].endswith("-g" + manifest["commit"][:7]), manifest["describe"])

    def test_manifest_counts_match_the_tree(self):
        manifest, files = self.manifest(), self.files()
        bundled = [f for f in files if f != "snapshot-manifest.json"]
        self.assertEqual(manifest["files"], len(bundled))
        counted = {
            "docs": sum(1 for f in bundled if f.startswith("docs/") and f.count("/") == 1),
            "docs/Python_Tutorials": sum(1 for f in bundled if f.startswith("docs/Python_Tutorials/")),
            "python": sum(1 for f in bundled if f.startswith("python/") and f.count("/") == 1),
            "python/adjoint": sum(1 for f in bundled if f.startswith("python/adjoint/")),
            "python/examples": sum(1 for f in bundled if f.startswith("python/examples/")),
        }
        self.assertEqual(manifest["files_by_directory"], counted)
        self.assertEqual(sum(counted.values()) + 1, len(bundled), "a file outside the counted directories besides NEWS.md")

    def test_only_the_lean_set_is_bundled(self):
        files = self.files()
        for name in files:
            with self.subTest(file=name):
                if name in ("NEWS.md", "snapshot-manifest.json"):
                    continue
                top, suffix = name.split("/", 1)[0], name.rsplit(".", 1)[-1]
                self.assertIn((top, suffix), (("docs", "md"), ("python", "py")))
        for needed in ("docs/Python_User_Interface.md", "docs/Python_Tutorials/Basics.md", "python/simulation.py",
                       "python/adjoint/optimization_problem.py", "python/examples/bend-flux.py", "NEWS.md"):
            self.assertIn(needed, files)
        for absent in ("docs/Scheme_User_Interface.md", "docs/C++_Tutorial.md", "docs/Python_Developer_Information.md"):
            self.assertNotIn(absent, files)
        self.assertLess(sum((DOC / f).stat().st_size for f in files), 6_000_000, "the snapshot is no longer lean")

    def test_bundled_python_files_parse(self):
        """The tool reads signatures with ast; a file it cannot parse would drop out of `symbol` silently."""
        for path in package_sources():
            with self.subTest(file=path.name):
                ast.parse(path.read_text(encoding="utf-8"))

    def test_skill_names_no_version_as_the_rule(self):
        skill = read_text(SKILL_ROOT / "SKILL.md")
        self.assertNotRegex(skill, r"\bv?\d+\.\d+\.\d+\b", "SKILL.md names a Meep version; the snapshot is whatever was refreshed last")
        self.assertIn("python scripts/meep_docs.py snapshot", skill)
        self.assertIn("python scripts/refresh_snapshot.py", skill)
        self.assertIn("installed Meep is the authority", skill)
        self.assertNotIn(self.manifest()["commit"][:7], "".join(read_text(SKILL_ROOT / rel) for rel in GUIDANCE))

    def test_doc_paths_named_in_the_guidance_exist(self):
        checked = 0
        for rel in GUIDANCE:
            for path in re.findall(r"`(doc/[^`\s]+)`", read_text(SKILL_ROOT / rel)):
                with self.subTest(doc=rel, path=path):
                    checked += 1
                    if "*" in path:
                        self.assertTrue(list(SKILL_ROOT.glob(path)), "pattern matches nothing")
                    else:
                        self.assertTrue((SKILL_ROOT / path).exists(), "not in the snapshot")
        self.assertGreaterEqual(checked, 60)


class GuidanceAgainstSnapshotTests(unittest.TestCase):
    """What the guidance says about the Meep API holds in the bundled sources and release notes."""

    def guidance(self) -> dict[str, str]:
        return {rel: read_text(SKILL_ROOT / rel) for rel in GUIDANCE}

    def test_every_meep_name_in_the_guidance_exists_in_the_snapshot(self):
        pages = "\n".join(p.read_text(encoding="utf-8") for p in sorted((DOC / "docs").rglob("*.md")))
        package = "\n".join(p.read_text(encoding="utf-8") for p in package_sources())
        adjoint = "\n".join(p.read_text(encoding="utf-8") for p in sorted((DOC / "python" / "adjoint").glob("*.py")))
        names = set()
        for rel, text in self.guidance().items():
            names |= {(rel, *m.groups()) for m in re.finditer(r"\b(mp|mpa)\.([A-Za-z_]\w*)", text)}
        self.assertGreaterEqual(len(names), 30)
        self.assertTrue(any(module == "mpa" for _, module, _ in names))
        for rel, module, name in sorted(names):
            with self.subTest(doc=rel, name=f"{module}.{name}"):
                word = re.compile(rf"\b{re.escape(name)}\b")
                if module == "mpa":
                    self.assertRegex(adjoint, word, "not in the bundled meep.adjoint sources")
                else:
                    self.assertTrue(word.search(pages) or word.search(package), "not in the bundled pages or sources")

    def calls(self):
        """(where, call node, in prose) for every Meep call in the guidance code blocks and inline code."""
        for rel, text in self.guidance().items():
            for block in python_blocks(text):
                for node in ast.walk(ast.parse(block)):
                    if isinstance(node, ast.Call):
                        yield rel, node, False
            for span in re.findall(r"`([^`\n]+\([^`\n]*\)[^`\n]*)`", prose(text)):
                try:
                    tree = ast.parse(span.strip())
                except SyntaxError:
                    continue  # a shell command or a fragment such as `if mp.am_master():`
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call):
                        yield rel, node, True

    def test_calls_match_the_bundled_signatures(self):
        """Keywords, argument counts and signatures quoted in prose agree with the bundled sources."""
        defs = bundled_definitions()
        checked = set()
        for rel, node, in_prose in self.calls():
            func = node.func
            if not isinstance(func, ast.Attribute):
                continue
            receiver = ast.unparse(func.value)
            if receiver in ("mp", "mpa"):
                target = func.attr
                if receiver == "mpa":
                    self.assertIn(target, defs, f"{rel}: mpa.{target} is not defined in the bundled sources")
            elif receiver in ("opt",):
                target = f"OptimizationProblem.{func.attr}"
            elif receiver.split(".")[-1].endswith("sim"):
                target = f"Simulation.{func.attr}"
            else:
                continue
            if target not in defs:
                continue  # from the compiled part of the package: nothing to compare with here
            keywords, limit, is_open = call_contract(target, defs)
            shown = ast.unparse(node)
            with self.subTest(doc=rel, call=shown):
                checked.add(target)
                if limit is not None and not any(isinstance(a, ast.Starred) for a in node.args):
                    self.assertLessEqual(len(node.args), limit, "more positional arguments than parameters")
                for kw in node.keywords:
                    if kw.arg is not None and not is_open:
                        self.assertIn(kw.arg, keywords, f"no parameter `{kw.arg}` in the bundled sources")
                if in_prose and node.args and all(isinstance(a, ast.Name) for a in node.args) and not is_open:
                    # A signature quoted in a sentence: every name is a parameter name.
                    for arg in node.args:
                        self.assertIn(arg.id, keywords, f"no parameter `{arg.id}` in the bundled sources")
        for expected in ("Simulation", "OptimizationProblem", "DesignRegion", "EigenmodeCoefficient", "MaterialGrid",
                         "Near2FarRegion", "ModeRegion", "stop_when_fields_decayed", "stop_when_dft_decayed",
                         "stop_when_flux_decayed", "stop_after_walltime", "Simulation.solve_cw",
                         "Simulation.get_farfields", "Simulation.get_eigenmode_coefficients",
                         "OptimizationProblem.calculate_fd_gradient"):
            self.assertIn(expected, checked, "this call was not found in the guidance or not compared")

    def test_adjoint_workflow_uses_the_return_values_the_sources_define(self):
        defs = bundled_definitions()
        call = ast.unparse(defs["OptimizationProblem.__call__"][0])
        self.assertIn("return (self.f0, self.gradient)", call)
        self.assertIn("if need_gradient:", call)  # need_gradient=False: no adjoint run
        update = ast.unparse(defs["OptimizationProblem.update_design"][0])
        self.assertIn("self.current_state = 'INIT'", update)  # so the next call runs a forward run
        section = workflow_section(7)
        self.assertIn("value, gradient = opt([weights])", section)
        self.assertIn("opt([w], need_gradient=False)[0]", section)
        # The problem builds its own stop condition from these three attributes.
        for method in ("OptimizationProblem.forward_run", "OptimizationProblem.adjoint_run"):
            self.assertIn(
                "until_after_sources=mp.stop_when_dft_decayed(self.decay_by, self.minimum_run_time, self.maximum_run_time)",
                ast.unparse(defs[method][0]), method,
            )
        self.assertIn("`decay_by`, `minimum_run_time`, and `maximum_run_time`", section)

    def test_stop_and_adjoint_rules_rest_on_the_bundled_sources(self):
        """The source behaviour that Workflows 1 and 7 state; a refresh that changes it fails here."""
        defs = bundled_definitions()

        def source(name: str) -> str:
            return ast.unparse(defs[name][0])

        # until_after_sources: a condition ends the run only once the sources have ended.
        self.assertIn("return c(sim) and sim.round_time() >= ts", source("Simulation._run_sources_until"))
        # The ceiling of the DFT condition is total time since the fields started.
        self.assertIn("if maximum_run_time and _sim.round_time() > maximum_run_time:", source("stop_when_dft_decayed"))
        # One gradient column per frequency.
        gradient = source("DesignRegion.get_gradient")
        self.assertIn("onp.zeros((num_freqs, self.num_design_params))", gradient)
        self.assertIn("return onp.squeeze(grad).T", gradient)
        # The built-in finite-difference check starts each sample from the weights the
        # previous one left, leaves the last shift in place, and has no ceiling for LDOS.
        fd = source("OptimizationProblem.calculate_fd_gradient")
        reread = "b0[:] = self.design_regions[design_variables_idx].design_parameters.weights"
        self.assertLess(fd.index("for k in fd_gradient_idx:"), fd.index(reread))
        self.assertIn("update_design_parameters(b0)", fd)
        self.assertNotIn("update_design(", fd)
        self.assertIn("stop_when_energy_decayed(dt=1, decay_by=1e-11)", fd)
        # A forward run has the ceiling with every objective, LDOS included.
        self.assertNotIn("stop_when_energy_decayed", source("OptimizationProblem.forward_run"))
        # Design weights are clipped to [0, 1].
        self.assertIn("update_weights(design_parameters)", source("DesignRegion.update_design_parameters"))
        self.assertIn("self.check_weights(x)", source("MaterialGrid.update_weights"))
        self.assertIn("return np.clip(w, 0.0, 1.0)", source("MaterialGrid.check_weights"))
        # Every run passes the problem's step functions and starts its clock at zero.
        for method in ("forward_run", "adjoint_run", "calculate_fd_gradient"):
            self.assertIn("*self.step_funcs", source(f"OptimizationProblem.{method}"), method)
        self.assertIn("self.sim.reset_meep()", source("OptimizationProblem.prepare_forward_run"))
        self.assertIn("self.sim.restart_fields()", source("OptimizationProblem.adjoint_run"))

    def test_names_described_as_missing_from_the_reference_page_are_missing(self):
        """`symbol` prints these from the sources; if upstream documents one, reword the sentence."""
        workflows = read_text(REFERENCES / "workflows.md")
        listed = re.search(r"read signatures with `symbol <name>` \(for example ([^)]*)\)", workflow_section(7))
        self.assertIsNotNone(listed, "Workflow 7 no longer lists the meep.adjoint names to look up")
        names = re.findall(r"`([^`]+)`", listed.group(1))
        self.assertGreaterEqual(len(names), 6)
        self.assertIn("it has no entry in the reference page, so read it with `symbol stop_when_flux_decayed`", workflows)
        self.assertIn("`stop_when_flux_decayed`", read_text(REFERENCES / "navigation.md"))
        for name in [*names, "stop_when_flux_decayed"]:
            with self.subTest(name=name):
                proc = run_cli(["symbol", name, "--max-lines", "3"])
                self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))
                self.assertIn("no API entry in the reference page", proc.stdout.decode("utf-8"))

    def test_reference_page_can_trail_the_sources(self):
        """The reason `symbol` prints a `source:` line: one documented signature misses a parameter."""
        out = run_cli(["symbol", "stop_when_fields_decayed"]).stdout.decode("utf-8")
        source_line = next(l for l in out.splitlines() if l.startswith("source:"))
        self.assertIn("sampling_interval", source_line)
        page_signature = out.split("```python", 1)[1].split("```", 1)[0]
        if "sampling_interval" in page_signature:
            self.skipTest("the reference page caught up on this function; the general statement is unaffected")

    def test_version_statements_agree_with_the_release_notes(self):
        """Each sentence that names a Meep version names something the notes of that release mention."""
        notes: dict[tuple[int, ...], str] = {}
        for chunk in re.split(r"(?m)^## Meep ", (DOC / "NEWS.md").read_text(encoding="utf-8"))[1:]:
            version = tuple(int(n) for n in chunk.split(None, 1)[0].split("."))
            notes[version] = chunk
        checked = 0
        for rel, text in self.guidance().items():
            for line in text.splitlines():
                for sentence in re.split(r"(?<=\.)\s+(?=[`A-Z])", line):
                    for stated in re.findall(r"\bMeep (\d+(?:\.\d+)+)\b", sentence):
                        with self.subTest(doc=rel, sentence=sentence.strip()[:90]):
                            want = tuple(int(n) for n in stated.split("."))
                            release = min((v for v in notes if v[:len(want)] == want), default=None)
                            self.assertIsNotNone(release, f"no release {stated} in the bundled notes")
                            named = set(re.findall(r"[A-Za-z_]\w{3,}", " ".join(re.findall(r"`([^`]+)`", sentence))))
                            self.assertTrue(named, "names nothing that could be checked")
                            self.assertTrue(
                                any(re.search(rf"\b{name}\b", notes[release]) for name in named),
                                f"the notes of {'.'.join(map(str, release))} mention none of {sorted(named)}",
                            )
                            checked += 1
        self.assertGreaterEqual(checked, 6)

    def test_stop_condition_lists_are_supported_by_the_bundled_sources(self):
        """Workflow 1 says lists work and stop at the first condition that fires."""
        defs = bundled_definitions()
        self.assertIn("stop at the first that fires", workflow_section(1))
        for method in ("Simulation._run_until", "Simulation._run_sources_until"):
            self.assertIn("isinstance(cond, list)", ast.unparse(defs[method][0]), method)


if __name__ == "__main__":
    unittest.main()
