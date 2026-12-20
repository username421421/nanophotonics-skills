# Parameter Sweeps, S-Parameter Sweeps, And Inverse Design

How to run many Lumerical FDTD solves and get a defensible number out of them: the built-in
sweep objects, an external Python driver, convergence studies, and adjoint optimization.
The command, property and class names below were read from an installation with
`scripts/lum_docs.py` and from its `lumapi.py` and `lumopt` source (2026 R1 where a
count or a default is quoted); the same commands confirm them on the release in use.

- [Choose the mechanism first](#choose-the-mechanism-first)
- [Built-in sweep objects](#built-in-sweep-objects)
- [S-parameter sweeps](#s-parameter-sweeps)
- [External Python sweep skeleton](#external-python-sweep-skeleton)
- [Convergence sweeps](#convergence-sweeps)
- [Inverse design](#inverse-design)
- [Troubleshooting](#troubleshooting)

## Choose the mechanism first

| | Built-in sweep object | External Python loop |
| --- | --- | --- |
| Where the state of the study lives | Inside the `.fsp` | A CSV manifest you own |
| Resume after a crash | Re-runs everything unless you `loadsweep` | Skip rows where `run_complete == "True"` |
| Analysis | Whatever `addsweepresult` can name | Any Python you want |
| Per-point logs | One engine log per point, inside the sweep folder | One log per job, path recorded in the manifest |
| GPU / engine flags | Resource Manager settings only | You build the `fdtd-engine.exe` argv |
| Nested, conditional or adaptive points | Awkward | Trivial |
| S parameters | Integrated: `addsweep(3)` plus `exportsweep` | You form S parameters yourself |

**Default to the external Python loop for research work.** It is the only form that gives you
a manifest, a resume, arbitrary post-processing, and a killed run that costs one job instead
of the whole study. **Use the built-in sweep for S parameters**, where the port
bookkeeping, the `"S parameters"` dataset and the INTERCONNECT `.dat` export are already
wired together and re-implementing them buys nothing.

Third option, for pure fan-out on one machine: the job manager - `addjob`, `runjobs("FDTD", option)`
(`option=0` single process local, `option=1` Resource Manager settings, the default),
`listjobs`, `clearjobs`. Its own reference text says the script pauses until all jobs complete
and "If errors occur, the script will not proceed" - one bad project stalls the batch, and
there is no resume.

## Built-in sweep objects

`addsweep(type)` takes an integer, and that integer is the only place the sweep kind is chosen:

| `type` | Item created |
| --- | --- |
| `0` | Parameter sweep |
| `1` | Optimization |
| `2` | Yield (Monte Carlo) |
| `3` | S-parameter matrix sweep (FDTD only) |

Full flow for a parameter sweep. `lumapi` converts a Python `dict` into a Lumerical `struct`
on the way in (`putStruct` in `lumapi.py`), so the sweep parameter is just a dict:

```python
fdtd.addsweep(0)
fdtd.setsweep("sweep", "name", "gap_sweep")          # "sweep" is the default item name
fdtd.setsweep("gap_sweep", "type", "Ranges")         # "Ranges" or "Values"
fdtd.setsweep("gap_sweep", "number of points", 11)   # the documented default is 10

fdtd.addsweepparameter("gap_sweep", {                # fresh mapping per parameter
    "Name": "gap",
    "Parameter": "::model::coupler::gap",            # ::model::<object>::<property>
    "Type": "Length",
    "Start": 50e-9,
    "Stop": 250e-9,
})

fdtd.addsweepresult("gap_sweep", "::model::T_out::T")
fdtd.runsweep("gap_sweep")
data = fdtd.getsweepresult("gap_sweep", "T")
```

`setsweep` property names, read from the installed reference (`lum_docs.py show setsweep`):

- **Parameter sweep**: `"name"`, `"type"` (`"Ranges"` / `"Values"`), `"number of points"`,
  `"resave files after analysis"`.
- **Optimization**: `"name"`, `"Type"` (`"Maximum"` / `"Minimum"`), `"algorithm"`
  (`"Particle Swarm"` / `"User Defined"`), `"maximum generations"`,
  `"reset random generator"`, `"tolerance"`, `"first generation script"`,
  `"next generation script"`, `"use figure of merit script"`, `"figure of merit script"`.
- **Monte Carlo**: `"name"`, `"number of trials"` (default 10), `"variation"`
  (`"Process"` / `"Mismatch"` / `"Both"`, default `"Both"`), `"seed"`, `"enable seed"`,
  `"individual trial"`, `"enable individual trail"` - note the second one says **trail**, not
  "trial". That misspelling is what the installed `setsweep` reference actually prints, so type
  it that way.
- **S-parameter sweep**: only `"name"` is listed *in the reference text*.

Those lists come from the `setsweep` documentation. The live application reports
more than the documentation does - the S-parameter sweep actually has eleven
properties, not one. Where the two disagree, the application wins; see the
introspected table under [S-parameter sweeps](#s-parameter-sweeps) below, and
regenerate it with `python scripts/lum_introspect.py`.

The reference also notes that any *added sweep parameter* can be edited afterwards by passing
its parameter name as `property_name` to `setsweep`.

Introspect instead of guessing, exactly as you would with objects:

```python
print(fdtd.getsweep("gap_sweep"))          # lists every property on the sweep item
print(fdtd.getsweepresult())               # every sweep/optimization with results
print(fdtd.getsweepresult("gap_sweep"))    # every result name inside that sweep
print(fdtd.getsweepdata("gap_sweep"))      # every raw data name inside that sweep
```

`getsweepdata` on an **optimization** exposes `fomTrend` (FOM vs generation), `fomHistory`,
`bestFom`, `bestParameter` and `paramHistory`. On a parameter sweep or Monte Carlo it returns
both the parameters and the results. For anything shaped like a dataset prefer
`getsweepresult`, which the reference explicitly recommends over picking individual elements
out of `getsweepdata`.

Three mechanics that are not in the reference text and will cost you an afternoon:

- **Each sweep entry needs its own fresh struct.** In the Lumerical script language `clear()`
  on an undefined variable is an error, so the safe `.lsf` idiom is to re-declare
  `entry = struct;` before filling each entry rather than clearing the previous one. Reusing
  one struct leaks the previous entry's fields into the next parameter. From Python, build a
  new dict literal per call and the problem cannot arise. Observed in SiEPIC/gds_fdtd.
- **`removesweepparameter` signals "no entries left" by raising**, not by returning 0. Draining
  a sweep before rebuilding it is a `while True` with `try/except`:

  ```python
  while True:
      try:
          fdtd.removesweepparameter("sparams", 1)
      except Exception:
          break
  ```

- **`addsweepparameter` also accepts a plain string** to create a parameter with default
  values; the reference gives the path form `::model::rectangle::index`. It returns the
  parameter name. Get the path wrong and you get a parameter that sweeps nothing rather than
  an error.

The exact struct field spelling is the one thing here that the installed reference does not
pin down: `addsweepparameter` says the struct "counld contain parameter, type, start, stop,
unit, etc." (lowercase), while production code in SiEPIC/gds_fdtd uses capitalized `Name`,
`Parameter`, `Type`, `Start`, `Stop`. Add one parameter through the GUI once, then
`print(fdtd.getsweep("gap_sweep"))` and copy the spelling the application reports.

`savesweep("name")` writes the per-point `.fsp` files to a folder in the working directory
(the GUI's "Save to files"), and `loadsweep("name")` re-attaches previously generated results
to the sweep object - the closest the built-in path gets to a resume.
`havesweepresult("name", "data")` returns 1/0 and is the guard to call before pulling results.
`issweep()` tells you whether the session is currently in sweep mode.

## S-parameter sweeps

```python
fdtd.addsweep(3)
fdtd.setsweep("s-parameter sweep", "name", "sparams")

fdtd.addsweepparameter("sparams", {"Port": "opt1", "Mode": "fundamental TE mode", "Active": 1.0})

fdtd.runsweep("sparams")
S = fdtd.getsweepresult("sparams", "S parameters")   # keys: "lambda", "S11", "S21", ...
fdtd.exportsweep("sparams", "coupler.dat")
```

The `.Port` / `.Mode` / `.Active` fields and the `"S parameters"` result name are observed in
SiEPIC/gds_fdtd, not in the installed `docs.json` - confirm with
`print(fdtd.getsweepresult("sparams"))` after the first run.

The sweep *items* themselves can be introspected: `getsweep(name)`
with a single argument lists their properties, exactly as `getnamed` does for
tree objects. The spelling is **lowercase**, unlike the capitalized struct
fields above - these are two different namespaces and both are real.

| Sweep item | `addsweep` type | Properties reported by `getsweep` |
| --- | --- | --- |
| `sweep` | 0 | `name`, `type`, `solver`, `number of points`, `resave files after analysis` |
| `optimization` | 1 | `name`, `algorithm`, `maximum generations`, `reset random generator`, `type`, `generation size`, `tolerance`, `first generation script`, `next generation script`, `use figure of merit script`, `figure of merit script` |
| `s-parameter sweep` | 3 | `name`, `excite all ports`, `calculate group delay`, `invert sign`, `map from`, `active`, `port`, `mode`, `map vector`, `auto symmetry`, `export setup` |

So the GUI's "Excite all ports" checkbox is the property `"excite all ports"`.
`addsweep(2)` (yield / Monte Carlo) creates an item that none of the obvious
default names resolved to through `getsweep`; read its name off the GUI before
scripting it. Regenerate this table with `python scripts/lum_introspect.py`.

`exportsweep` writes a `.dat` loadable by the INTERCONNECT Optical N-Port S-parameter element;
its columns are frequency in Hz, `|S|`, and unwrapped phase in radians (column meaning observed
in SiEPIC/gds_fdtd). Two facts straight from the installed reference: an existing file of the
same name **is overwritten silently**, and the export **prints a warning in the script prompt
when maximum passivity over the frequency range exceeds 1.03 or maximum reciprocity error
exceeds 0.03**. Treat either warning as a physics failure, not cosmetics - passivity above 1
means the device appears to create energy, and the usual causes are PML too close to a port, a
port plane inside the near field of the junction, or a run that never decayed.

Port facts, from `lum_docs.py props addport`:

- The `Port` object type's properties include `injection axis`, `direction`,
  `mode selection`, `selected mode numbers`, `source port`, `source selected mode`,
  `frequency dependent profile`, `bent waveguide`, `bend radius`,
  `calculate characteristic impedance`, `number of field profile samples` and
  `set maximum convolution time window`.
- Its result names **before** running are exactly: `neff`, `mode profiles`, `loss`,
  `TE polarization fraction`, `source neff`, `source mode`, `source loss`,
  `source TE polarization fraction`.
- `getresult("FDTD::ports::<name>", "mode profiles")` returns `.E1` / `.E2` (the mode index is
  appended to the field name) plus `.x`, `.y`, `.z`, laid out `[x, y, z, f, component]`.
- `getresult("FDTD::ports::<name>", "expansion for port monitor")` returns `.f`, `.a`, `.b`.
  Use `.b` for a port whose `direction` is `Forward` and `.a` for one set to `Backward` when
  forming S parameters by hand. Both of these last two are observed in SiEPIC/gds_fdtd; the
  expansion result appears only after a run, which is why it is absent from the pre-run list.

Ordering rules that produce silently wrong answers instead of errors: set `injection axis`
**before** the transverse spans it gates, and call `updateportmodes` **after** `mode selection`.
Which port injects is selected on the group - `setnamed("FDTD::ports", "source port", "opt1")`
(group-level `"source port"` / `"source mode"` observed in SiEPIC/gds_fdtd; the per-port
properties `source port` and `source selected mode` are the ones the install reports).
Individual ports are addressed as `"FDTD::ports::<name>"`.

## External Python sweep skeleton

A pattern to copy and cut down, not a framework. Everything it relies on -
the engine command line, the `<stem>_p0.log` name, and the literal status strings
it greps for - is documented in `references/running.md` and traceable to the
shipped engine binary.

```python
"""Resumable external sweep: prepare -> run -> record. One CSV row per job."""
import csv, importlib.util, os, re, subprocess, sys, time
from pathlib import Path

UM, NM, FS = 1e-6, 1e-9, 1e-15
LUMAPI = Path("<install>/api/python/lumapi.py")
ENGINE = Path("<install>/bin/fdtd-engine.exe")
ROOT = Path(__file__).resolve().parent
SIM, LOGS = ROOT / "simulations", ROOT / "logs"
MANIFEST = ROOT / "manifest.csv"
FIELDS = ["job_id", "gap_nm", "project", "run_log", "run_complete",
          "termination", "simulated_s", "last_error"]

def load_lumapi():            # exact path, never `import lumapi` off a stale sys.path
    spec = importlib.util.spec_from_file_location("lumapi", str(LUMAPI))
    module = importlib.util.module_from_spec(spec)
    sys.modules["lumapi"] = module
    spec.loader.exec_module(module)
    return module

def read_manifest():
    with MANIFEST.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))

def write_manifest(rows):     # atomic: Ctrl-C mid-write must not shred the state file
    tmp = MANIFEST.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(MANIFEST)

def prepare(gaps_nm):
    for folder in (SIM, LOGS):
        folder.mkdir(parents=True, exist_ok=True)
    rows = [{"job_id": f"gap{g:03d}", "gap_nm": str(g),
             "project": str(SIM / f"gap{g:03d}.fsp"),
             "run_log": str(LOGS / f"gap{g:03d}.log"),
             "run_complete": "False", "termination": "", "simulated_s": "",
             "last_error": ""} for g in gaps_nm]
    lumapi = load_lumapi()
    with lumapi.FDTD(hide=True) as fdtd:          # one session builds every project
        for row in rows:
            fdtd.newproject()
            fdtd.switchtolayout()
            build(fdtd, float(row["gap_nm"]) * NM)     # your deterministic builder
            fdtd.save(row["project"])
    write_manifest(rows)

def run_one(row):
    project = Path(row["project"])
    engine_log = project.with_name(f"{project.stem}_p0.log")   # the engine writes this
    if engine_log.exists():       # a stale log reads as success: move it aside, keep it
        engine_log.rename(engine_log.with_name(f"{engine_log.stem}.previous-{time.time_ns()}.log"))
    env = os.environ.copy()       # licensing is inherited from the calling environment
    appdata = LOGS / "ansys_appdata"; appdata.mkdir(parents=True, exist_ok=True)
    env["APPDATA"] = str(appdata)     # private settings dir; concurrent engines collide
    with Path(row["run_log"]).open("w", encoding="utf-8") as log:
        subprocess.run([str(ENGINE), "-gpu", "-t", "1", "-remote", str(project)],
                       cwd=str(project.parent), env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    if not engine_log.is_file():  # the old one was moved, so this run wrote nothing
        raise RuntimeError(f"engine wrote no {engine_log.name}; see {row['run_log']}")
    text = engine_log.read_text(encoding="utf-8", errors="replace")
    if "Simulation completed successfully" not in text:
        raise RuntimeError(f"engine did not report success: {engine_log}")
    hits = re.findall(r"Completed\s+\d+\s+iterations,\s+or\s+([0-9.eE+\-]+)s\s+of\s+Simulation Time", text)
    if not hits:
        raise RuntimeError(f"no simulated duration in {engine_log}")
    row["simulated_s"] = hits[-1]
    # How the run ended, from the engine's own literal. "time_limit" is not a failed
    # job: it is a job whose temporal decay still has to be shown.
    row["termination"] = ("autoshutoff" if "the autoshutoff criteria are satisfied" in text
                          else "time_limit")

def run_all(force=False):
    rows = read_manifest()
    for row in rows:
        if row["run_complete"] == "True" and not force:
            continue
        try:
            run_one(row)
            row["run_complete"], row["last_error"] = "True", ""
        except Exception as exc:
            row["last_error"] = repr(exc)
            write_manifest(rows)
            raise
        write_manifest(rows)      # checkpoint after every job, not at the end
```

Why each piece is there:

- **Build and run are separate phases.** `prepare()` commits no compute, so you can open one
  `.fsp` and check the geometry before spending GPU hours on sixty of them.
- **The engine runs as a subprocess, not `session.run()`.** You get the `-gpu` flag, a real
  exit code, a per-job log file, and no session holding a license seat for hours.
- **`APPDATA` is redirected per run.** Concurrent engine processes otherwise fight over the
  same Ansys settings directory. Set `ANSYSLMD_LICENSE_FILE` and `CUDA_VISIBLE_DEVICES` in the
  same `env` dict when the license server or GPU has to be chosen per job; otherwise the
  child inherits the caller's licensing unchanged.
- **A previous engine log is moved aside, not deleted.** A stale `_p0.log` would read as
  success, so it must not be at that path when the engine starts; renaming it keeps the
  record of how the earlier run ended, and a missing log afterwards means this run wrote none.
- **Finishing and decaying are recorded separately.** A zero exit code plus
  `"Simulation completed successfully"` only means the engine finished. How it ended goes in
  the `termination` column: `autoshutoff` when the log carries the autoshutoff line,
  `time_limit` when the run reached the `"simulation time"` ceiling. A `time_limit` row is
  not a failed row; its temporal decay is unproven, and it needs that evidence (a longer run,
  a time monitor) before its number is used. Neither value says the metric is converged.
  `references/running.md` separates the three questions.
- **The manifest is written after every job.** Resume is then just the `run_complete` check,
  and `last_error` tells you which point died and why without re-reading sixty logs. Useful
  extensions are `run_started_at` / `run_finished_at` stamps and a separate
  `export_complete` flag, so post-processing resumes independently of solving.

If the sweep is CPU-bound rather than GPU-bound, pin process affinity to performance cores;
on hybrid CPUs, efficiency cores stall MPI barriers and drag the whole run down
(`references/running.md`, section 4).

## Convergence sweeps

Fix one cheap scalar metric before you start - transmission at a wavelength, resonance
wavelength or Q, peak directivity, integrated flux, one S parameter. Changing the metric
mid-study can require reassessing earlier evidence. Once the study has been agreed,
choose the relevant controls below based on the unresolved error sources. The
order is a useful starting point, not a requirement to repeat validated checks:

| Order | Knob | Property (object) | Why here |
| --- | --- | --- | --- |
| 1 | Domain size / PML distance | `"x span"`, `"y span"`, `"z span"` (`FDTD`) | A too-close PML corrupts near fields, and every later study then converges to the wrong number |
| 2 | PML layers, then profile | `"pml layers"`, `"pml profile"`, `"pml type"` (`FDTD`) | Only if you see spectral ripple, grazing incidence, or a structure crossing the boundary |
| 3 | Global mesh accuracy | `"mesh accuracy"` (`FDTD`) | Cheapest global lever once the domain is honest |
| 4 | Local override step | `"dx"` / `"dy"` / `"dz"` on a `Mesh` object, with `"override x mesh"` set first | Refine only the critical gap or interface |
| 5 | Source and monitor placement | source position, monitor plane position, monitor `"frequency points"` | Usually smaller than 1-4, and it moves if 1-4 moved |
| 6 | Material fit | fit tolerance / max coefficients on the material | If model-vs-data disagreement exceeds the numerical spread, stop refining mesh |

Related `FDTD` properties you will want in the same study, all confirmed present on the
installed object: `"pml min layers"`, `"pml max layers"`, `"auto scale pml parameters"`,
`"extend structure through pml"`, `"mesh cells per wavelength"`, `"mesh cells x/y/z"`,
`"min mesh step"`, `"mesh type"`, `"simulation time"`, `"auto shutoff min"`,
`"auto shutoff max"`, `"use early shutoff"`.

**Space mesh studies geometrically, not linearly.** `[80, 60, 40, 30, 20, 15, 10]` nm covers
the same range as `[80, 70, 60, 50, 40, 30, 20]` nm for a similar cost but actually resolves
the decade where the error is changing; linear spacing produces a fake plateau at the coarse
end and then a jump at the fine end. Same argument for `"mesh accuracy"`: 1, 2, 3, 5, 8 tells
you more than 1, 2, 3, 4, 5.

`"mesh accuracy"` is an integer 1-8 mapping to cells per wavelength
`{1: 6, 2: 10, 3: 14, 4: 18, 5: 22, 6: 26, 7: 30, 8: 34}`. Setting each accuracy and reading
back `"mesh cells per wavelength"` reproduces all eight values on 2026 R1. Read it back
rather than trusting the table - the FDTD object carries that property and will tell you:

```python
fdtd.setnamed("FDTD", "mesh accuracy", 4)
print(fdtd.getnamed("FDTD", "mesh cells per wavelength"))
print(fdtd.getnamed("FDTD", "mesh cells x"))     # actual cell count after the change
```

If that read raises `'mesh cells per wavelength' property is inactive`, it is gated by
`"mesh type"` - set that first.

Cost scales brutally, so never refine globally what you can refine locally: in 3D, memory
grows roughly as volume times `(lambda/dx)^3` and runtime as volume times `(lambda/dx)^4`,
because halving `dx` also halves the timestep.

**Tie the acceptance tolerance to a physical or fabrication uncertainty, not to a round
number.** If the fabricated gap has a 5 nm standard deviation, evaluate the metric at nominal
and nominal +/- 5 nm and require the mesh-induced spread to be small compared with that
geometric spread. If the measured spectrum is known to 1 percent, converging transmission to
1e-4 is compute spent on an argument nobody will have. "Converged to 0.1 percent" means
nothing until you say what the 0.1 percent is being compared against.

Two things that look like convergence and are not:

- A metric that stops moving because every point silently hit the `"simulation time"` ceiling.
  Parse `Completed N iterations, or <X>s of Simulation Time` from `<stem>_p0.log` at every
  point. `"auto shutoff min"` is `1e-05` as created on 2026 R1, while some documentation
  quotes `1e-4`: read it with `getnamed("FDTD", "auto shutoff min")`. Tighten it
  further for resonators and long-lived modes and confirm the metric stops moving.
- A metric that stops moving because the mesh stopped changing, which happens when a local
  override - not `"mesh accuracy"` - is setting the step in the region that matters. Read
  `getnamed("FDTD", "mesh cells x")` at every point of a mesh study and check it actually
  changed.

## Inverse design

### Which optimizer an installation ships

Two inverse-design packages exist, and an installation may have one or both:

- `lumopt`, in `<install>/api/python/lumopt/`. It is driven through the bundled
  `lumapi.py` and is described below.
- `lumopt2`, which is reached through PyLumerical; see [lumopt2](#lumopt2).

List `<install>/api/python` to see which are present. `lumopt` consists of
`optimization.py` plus the subpackages `figures_of_merit/`, `geometries/`, `optimizers/`,
`utilities/`, `lumerical_methods/` and `fabrication/`. Class inventory, read from the
2026 R1 source:

| Module | Classes |
| --- | --- |
| `lumopt.optimization` | `SuperOptimization`, `Optimization`, `FAIDOptimization` |
| `lumopt.optimizers` | `Optimizer`, `Minimizer`, `Maximizer`, `ScipyOptimizers`, `ScipyBasinHopping`, `FixedStepGradientDescent`, `AdaptiveGradientDescent` |
| `lumopt.figures_of_merit` | `ModeMatch` (`modematch.py`), `IntensityVolume` (`intensity_volume.py`), `porttransmission` (`PortTransmission.py`; the class name really is lowercase) |
| `lumopt.geometries` | `Geometry`, `Polygon`, `FunctionDefinedPolygon`, `FAIDPolygon`, `FAIDFunctionDefinedPolygon`, `ParameterizedGeometry`, `TopologyOptimization2DParameters`, `TopologyOptimization2D`, `TopologyOptimization3DLayered` |
| `lumopt.utilities` | `Wavelengths`, `BaseScript`, `Simulation`, `Fields`, `FieldsNoInterp`, `GradientFields`, `Material`, `Plotter`, `SnapShots`, `Edge` |
| `lumopt.fabrication` | `FabricationModel`, `GaussianModel` |

**`import lumopt` exports none of these.** Its `__init__.py` only hunts `sys.path` for
`lumapi.py`, prints `CONFIGURATION FILE {...}` and defines `CONFIG`; `sorted(dir(lumopt))`
shows `CONFIG`, a few path variables and nothing else. Import the classes from their
modules. If `lumapi.py` is not already on `sys.path`, its fallback is a fixed 2019b path
(`/Program Files/Lumerical/2019b/api/python`), so put the real API directory on `sys.path`
yourself before importing.

### Minimum viable adjoint loop

Signatures below are read from the installed source; print them on yours with
`inspect.signature` before relying on a keyword:

```python
import sys
sys.path.insert(0, "<install>/api/python")

from lumopt.optimization import Optimization
from lumopt.utilities.wavelengths import Wavelengths
from lumopt.figures_of_merit.modematch import ModeMatch
from lumopt.geometries.polygon import FunctionDefinedPolygon
from lumopt.optimizers.generic_optimizers import ScipyOptimizers

opt = Optimization(base_script=build_base_sim,        # callable(fdtd), file name, or script text
                   wavelengths=Wavelengths(1500e-9, 1600e-9, 11),
                   fom=ModeMatch(monitor_name="fom", mode_number=1, direction="Forward",
                                 multi_freq_src=True, target_T_fwd=lambda wl: np.ones(wl.size),
                                 norm_p=1),
                   geometry=FunctionDefinedPolygon(func=taper_points, initial_params=p0,
                                                   bounds=bounds, z=0.0, depth=220e-9,
                                                   eps_out=1.44**2, eps_in=3.48**2,
                                                   edge_precision=5, dx=1.0e-10),
                   optimizer=ScipyOptimizers(max_iter=40, method="L-BFGS-B",
                                             scaling_factor=1e6, pgtol=1e-5, ftol=1e-12),
                   use_deps=True, hide_fdtd_cad=True, plot_history=False,
                   store_all_simulations=True, source_name="source")
final_fom, final_params = opt.run(working_dir="opt_run")
```

The class docstring names the four required pieces: a script that generates the base
simulation, an object that defines and collects the figure of merit, a geometry that maps
parameters to a shape, and a gradient-based optimizer.

Exact signatures, from the installed files:

- `Optimization(base_script, wavelengths, fom, geometry, optimizer, use_var_fdtd=False,
  hide_fdtd_cad=False, use_deps=True, plot_history=True, store_all_simulations=True,
  save_global_index=False, label=None, source_name=None, fields_on_cad_only=False)`.
  `run(working_dir=None)` returns `(final_fom, final_params)`.
- `Wavelengths(start, stop=None, points=1)`.
- `ModeMatch(monitor_name, mode_number, direction, multi_freq_src=False,
  target_T_fwd=lambda wl: np.ones(wl.size), norm_p=1, target_fom=0,
  target_T_fwd_weights=lambda wl: np.ones(wl.size), rotation_angle_theta=0,
  rotation_angle_phi=0, rotation_offset=0)`.
- `FunctionDefinedPolygon(func, initial_params, bounds, z, depth, eps_out, eps_in,
  edge_precision=5, dx=1.0e-10, threads_per_job=1, num_jobs=1)`.
- `ScipyOptimizers(max_iter, method='L-BFGS-B', scaling_factor=None, pgtol=1.0e-5,
  ftol=1.0e-12, scale_initial_gradient_to=0, penalty_fun=None, penalty_jac=None)`.
- `TopologyOptimization2D(params, eps_min, eps_max, x, y, z=0, filter_R=200e-9, eta=0.5,
  beta=1, eps=None, min_feature_size=0)` and
  `TopologyOptimization3DLayered(params, eps_min, eps_max, x, y, z, filter_R=200e-9, eta=0.5,
  beta=1, min_feature_size=0)` replace the polygon geometry for topology optimization. When
  the geometry has `progress_continuation`, `Optimization.run` automatically enters a
  binarization phase capped by `self.continuation_max_iter` (20 on `SuperOptimization`).

Operational points, all from the source:

- **Validate the gradient before spending the compute.**
  `opt.check_gradient(test_params, dx, working_dir=None)` computes the adjoint gradient and a
  central finite-difference gradient (`+/- dx/2`), prints a per-parameter relative difference,
  and returns `(fd_grad, adj_grad, vec_error)` where `vec_error` is
  `norm(fd - adj) / norm(fd)`. A gradient that does not match finite differences will optimize
  confidently in the wrong direction and hand you a plausible-looking device.
- `scaling_factor` exists because the optimizer wants parameters of order 1 while your
  geometry is in meters. A structure parameterized in meters with no scaling appears to
  "converge" in one step.
- `use_deps=True` prints `Accurate interface detection enabled`. If you pass a *callable*, it
  sets `use_deps=True` and stores your function as `self.custom_deps`.
- `fields_on_cad_only=True` keeps field arrays on the CAD side - lower memory for 3D, but it
  disables field and gradient plotting.
- `SuperOptimization` aggregates co-optimizations with `+` (`opt1 + opt2`), summing the figures
  of merit with optional `weights`.
- Optimization progress is appended to `convergence_report.txt` and, for topology, geometry is
  written as `parameters_<iteration>.npz`, both inside the working directory.

### lumopt2

`lumopt2` is imported through PyLumerical (`import ansys.lumerical.core.lumopt2 as lmpt`)
and is supplied by the Lumerical installation, not by the pip package, so it exists only
on releases that ship it: a 2026 R1 installation has no `lumopt2` anywhere in its tree,
and the PyLumerical documentation names the first release that does.
[pylumerical.md](pylumerical.md) has the import rules and the official pages. This skill
has no `lumopt2` class or signature that was checked against a runtime, so establish
what the installation in use provides before writing code against it:

```text
python -m pip show ansys-lumerical-core
python -c "import ansys.lumerical.core.lumopt2 as lmpt; print(sorted(dir(lmpt)))"
python -c "import lumopt; print(sorted(dir(lumopt)))"
python -c "from lumopt.optimization import Optimization; import inspect; print(inspect.signature(Optimization.__init__))"
```

The last two need `<install>/api/python` on `sys.path`. Unlike the bundled `lumopt`, which
*requires* that manual `sys.path` entry, do not try to reach `lumopt2` by adding Lumerical
install folders to `sys.path`.

### Hand-rolled adjoint, when the FOM is not a mode overlap

When the objective is a plane-wave channel decomposition, a color coordinate, or anything
else `ModeMatch` cannot express, the adjoint loop has to be driven through `lumapi` directly.
The pieces below are all documented script commands - check each with
`python scripts/lum_docs.py show <command>` - but assembling them is your job, not lumopt's:

- **The adjoint source is an imported dataset.** `putv` the `Ex/Ey/Ez` and `Hx/Hy/Hz` arrays
  (NumPy arrays, so they arrive as matrices), build a `rectilineardataset` with
  `addparameter("lambda", ...)` and `addattribute("E", ...)` / `addattribute("H", ...)` inside
  a single `fdtd.eval`, then `addimportedsource` + `importdataset`. Re-apply
  `injection axis`, `direction`, `x`, `y`, `z` **after** `importdataset`, because the dataset
  metadata can otherwise move the plane.
- **Gradient assembly, in the bundled lumopt convention.** The installed `ModeMatch` scales
  the adjoint field by `1j*omega/4` (that is, `1j*2*pi*f/4`) times the conjugate of the
  forward mode amplitude over the forward source power, divided by the square root of the
  adjoint source power (`get_adjoint_field_scaling` in `modematch.py`), and the gradient is
  `2*eps0 * real(E_forward . E_adjoint)` per cell, **without a conjugate**, times the cell
  volume and the permittivity change per unit parameter (`delta_eps` for a linearly
  interpolated density).
- **Those two factors are a convention, not constants.** They hold together only when all of
  the following do, and a different objective needs its own derivation:
  - the fields use Lumerical's `exp(-i*omega*t)` phasor convention and are CW-normalized,
    with the adjoint field divided by its own source amplitude so it corresponds to a unit
    source;
  - the figure of merit is a power built from a mode-overlap amplitude that carries the
    `1/4` of the overlap integral, as `ModeMatch` does. A plane-wave channel amplitude, a
    point intensity or a color coordinate has a different derivative with respect to the
    field, and that derivative is what sets the adjoint source amplitude and phase;
  - the materials are reciprocal (symmetric permittivity tensor, no magneto-optic
    response). Reciprocity is what makes the unconjugated product `E_forward . E_adjoint`
    the right contraction;
  - the perturbed permittivity is real and isotropic in the design region, and forward and
    adjoint fields are recorded on the same grid.
- **Do not interpolate between grids.** Compare the monitor grid with the design grid and
  raise when they differ, rather than resampling: interpolation changes the discrete
  gradient and quietly breaks the finite-difference check.

  ```python
  def require_same_grid(monitor_axes, design_axes, tol_m=0.2e-9):
      """Raise unless every monitor axis matches the design axis point for point."""
      for name, mon, des in zip("xyz", monitor_axes, design_axes):
          mon, des = np.ravel(mon), np.ravel(des)
          if mon.shape != des.shape or np.max(np.abs(mon - des)) > tol_m:
              raise ValueError(f"{name}: monitor grid differs from the design grid")
  ```

- **Run a directional gradient test before believing a trajectory.** Pick a random unit
  direction `d` in parameter space and a step `h`, and compare the central difference
  `(F(p + h*d) - F(p - h*d)) / (2*h)` with `dot(gradient, d)`. It costs two extra forward
  solves, checks the scaling, the sign and the conjugation at once, and catches every
  mistake in the list above. Record the relative error with the result.
- GPU selection for the solves is a resource setting; see section 5 of
  `references/running.md`. `setresource` and `setdevice` are **not** in the installed
  `docs.json`, so confirm either in your own session before depending on it.

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| Script aborts while clearing an old sweep, `LumApiError` from `removesweepparameter` | It signals "no entries left" by raising, not by returning 0 | Drain with `while True: try: fdtd.removesweepparameter(name, 1) except: break` |
| Second and later sweep entries carry fields from the first | One script-language `struct` variable reused; `clear()` on an undefined variable errors so people skip it | Re-declare `entry = struct;` per entry in `.lsf`; from Python pass a fresh dict literal per `addsweepparameter` call |
| `getsweepresult("name", "X")` fails although the sweep ran | The result was never registered with `addsweepresult`, or the name differs | `print(fdtd.getsweepresult("name"))` first; guard with `havesweepresult("name", "X")` |
| Every sweep point returns an identical number | The project was edited while still in analysis mode, or the sweep parameter path does not resolve to a real property | `switchtolayout()` before every edit; verify the `::model::object::property` path with `getsweep("name")` |
| Every job logs `Simulation completed successfully` but the spectrum is nonsense at large parameter values | Those points reached the `"simulation time"` ceiling with energy still in the domain | Read the termination from `<stem>_p0.log` (the autoshutoff line, or `X` in `Completed N iterations, or <X>s of Simulation Time` against `"simulation time"`); raise `"simulation time"` for the affected points and confirm the decay with a time monitor |
| `exportsweep` warns about passivity or reciprocity | Maximum passivity over the band exceeded 1.03, or reciprocity error exceeded 0.03 | Move PML further from the ports, refine the mesh at the port planes, re-check convergence; do not ship the `.dat` |
| An old `.dat` silently contains new results, or vice versa | `exportsweep` overwrites an existing file of the same name without asking | Version the output filename per run and record it in the manifest |
| Metric looks flat over a mesh sweep, then jumps at the finest point | Linear `dx` spacing produced a fake plateau at the coarse end | Re-run with geometric spacing and confirm `getnamed("FDTD", "mesh cells x")` actually changed at every point |
| Convergence study settles on a number that moves when the domain grows | Mesh was refined before the PML distance was validated | Restart at step 1 of the order table; everything after a bad domain is wasted |
| `runjobs` stalls the whole batch | Its reference text: "If errors occur, the script will not proceed" - no resume, no skip | Use the external Python loop with per-job `try/except` and a manifest |
| `ModuleNotFoundError: No module named 'lumapi'` raised from inside `lumopt` | `lumopt/__init__.py` searches `sys.path` for `lumapi.py` and otherwise falls back to a fixed 2019b path | `sys.path.insert(0, "<install>/api/python")` before importing anything from `lumopt` |
| `AttributeError: module 'lumopt' has no attribute 'Optimization'` | `lumopt/__init__.py` exports only `CONFIG` | Import from the module: `from lumopt.optimization import Optimization` |
| lumopt optimizes smoothly to a device that does not work | The gradient was never validated against finite differences | Run `opt.check_gradient(test_params, dx)` first and look at the returned `vec_error`; in a custom adjoint, add a directional gradient test |
| Optimization "converges" in one iteration | Parameters are in meters while the optimizer's step is order 1 | Set `scaling_factor` on `ScipyOptimizers` so scaled parameters are order 1 |
| `import ansys.lumerical.core.lumopt2` fails | The installation does not ship `lumopt2` (2026 R1 does not), or PyLumerical resolved a different installation | Check which installation was resolved; use the bundled `lumopt` where `lumopt2` is absent; do not work around it with `sys.path` |
