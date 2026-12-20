# Running a Lumerical FDTD Solve

How to import `lumapi`, open and close a session, launch the solver in-process or
as a standalone engine, select CPU or GPU resources, and establish from the solver
status and the log how the run ended. The literal strings, property names and
defaults below were read from an installation's own files or printed by a live
session. Where a count, a default or a message is quoted, the release it was
seen on is named (2026 R1 unless stated) and the command that reads it is given,
so check it on the release in use.

- [0. What an installation contains](#0-what-an-installation-contains)
- [1. Choosing and importing the Python API](#1-choosing-and-importing-the-python-api)
- [2. Session lifecycle](#2-session-lifecycle)
- [3. In-process `run()`](#3-in-process-run)
- [4. Out-of-process engine runs](#4-out-of-process-engine-runs)
- [5. Resources and GPU](#5-resources-and-gpu)
- [6. Error handling](#6-error-handling)
- [7. Troubleshooting](#7-troubleshooting)

---

## 0. What an installation contains

`<install>` below is the install root, the directory that holds `api/python`
(for example `.../ANSYS Inc/v<NNN>/Lumerical`).

```text
VERSION        <install>/VERSION                    plain text: MAJORRELEASE, MINORRELEASE, BUILDNUMBER
lumapi.py      <install>/api/python/lumapi.py       plain Python; read it when wrapper behavior matters
docs.json      <install>/api/python/docs.json       reference text of the documented script commands
engines        <install>/bin/fdtd-engine.exe, fdtd-engine-msmpi.exe, fdtd-engine-impi.exe
```

`python scripts/_lumerical_install.py` prints the installations it can find,
with release and build, and which one the helpers would use. In a session,
`session.version()` returns the solver version. On 2026 R1 that is
`'8.35.4413'` and `VERSION` says `BUILDNUMBER=4413`: the last component is the
build number. Never hardcode an install root in shared code; read it from
`LUMERICAL_HOME`, a command-line option or a config file.

**`docs.json` and the live command table disagree.** On 2026 R1 `getcommands`
returns 628 names and `docs.json` documents 665. Neither is a superset:

- In `getcommands`, absent from `docs.json`: `setresource`, `getresource`,
  `addresource`, `deleteresource`, `runsystemcheck`. `lum_docs.py show
  setresource` reporting nothing is **not** evidence the command is missing.
- In `docs.json`, absent from `getcommands`: `runparallel`. It is documented but
  not a command - `fdtd.runparallel()` raises
  `AttributeError: 'FDTD' object has no attribute 'runparallel'`.

The authority for "does this command exist" is `getcommands`:

```python
fdtd.eval('probe_cmds = getcommands;')
commands = {c for c in fdtd.getv('probe_cmds').split("\n") if c.strip()}
fdtd.eval('clear(probe_cmds);')
print("setresource" in commands)
```

---

## 1. Choosing and importing the Python API

There are two entry points to the same automation API:

| | Bundled `lumapi.py` | PyLumerical |
| --- | --- | --- |
| Where it lives | Inside the application, `<install>/api/python/lumapi.py`. Not on `sys.path`, not pip-installable. | The pip package `ansys-lumerical-core`, in the Python environment. |
| Import | Load the file by path (1a) or put its directory on `sys.path` (1b). | `import ansys.lumerical.core as lumapi` (1c). |
| Which Lumerical it drives | The installation the file came from. | The installation its autodiscovery or `LUMERICAL_HOME` selects. |
| Adds | Nothing; it is the interface the application ships. | Install autodiscovery, package-managed environments, and `lumopt2` ([pylumerical.md](pylumerical.md)). |

Session classes, script commands as methods, `putv`/`getv`, `getresult` and the
error types behave the same through both, so the rest of this skill applies to
either. A project that already works keeps its entry point, interpreter and
installation: changing any of them is a change to the run, not a tidy-up, and
is made only when asked for. For new code either is correct. Loading
`lumapi.py` by path makes the installation explicit in the script; PyLumerical
suits notebooks and environments managed with pip. Use one per process (1c).

### 1a. Load `lumapi.py` by explicit path

Loading by explicit path binds the process to one exact Lumerical build, so a
second install on the machine cannot silently change the results. Use it
whenever a result has to be reproducible.

```python
import importlib.util
import sys
from pathlib import Path

LUMAPI_PATH = Path("<install>/api/python/lumapi.py")


def load_lumapi():
    if not LUMAPI_PATH.exists():
        raise FileNotFoundError(LUMAPI_PATH)
    spec = importlib.util.spec_from_file_location("lumapi", str(LUMAPI_PATH))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load lumapi from {LUMAPI_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module      # register BEFORE exec_module
    spec.loader.exec_module(module)
    return module


lumapi = load_lumapi()
```

Registering in `sys.modules` before `exec_module` matters: pickling, `lumopt`,
and anything that later does `import lumapi` must resolve to this same module
object rather than loading a second copy against the same DLL.

When the path is not fixed in advance, resolve it with this skill's
`scripts/_lumerical_install.py` rather than writing another search. Its order is:

1. an explicit path the caller passes;
2. `LUMERICAL_HOME`;
3. `AWP_ROOT<ver>`, which Ansys installers set, newest release first;
4. a search of the usual install locations on every drive, newest version first.

Steps 1 and 2 are selections: one that does not point at an installation is an
error and never falls through to a different install. Versions are compared
numerically; sorting the paths as text would let the drive letter outrank the
release.

```python
import sys
from pathlib import Path

SKILL_SCRIPTS = Path("<this skill>/scripts")      # the directory holding _lumerical_install.py


def find_lumapi(explicit=None):
    """Path to lumapi.py in the one installation the resolver selects."""
    if str(SKILL_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SKILL_SCRIPTS))
    from _lumerical_install import resolve_install

    return resolve_install(lumapi=explicit).lumapi
```

Record the resolved path and `session.version()` with every result, so a number
can be traced to the build that produced it.

### 1b. `sys.path` append

```python
import sys
sys.path.append("<install>/api/python")
import lumapi
```

Shorter, but whichever `api/python` comes first on `sys.path` wins, so two
installs on one machine make this non-deterministic. Use 1a when the version
matters, which for FDTD results it always does.

### 1c. `ansys.lumerical.core` (PyLumerical) and `LUMERICAL_HOME`

```python
import ansys.lumerical.core as lumapi   # re-exports FDTD, MODE, DEVICE, INTERCONNECT, InteropPaths
```

Installed as `ansys-lumerical-core`, into
`<venv>/Lib/site-packages/ansys/lumerical/core/`. It wraps the same code
(`ansys.api.lumerical.lumapi`) and adds install autodiscovery. The package is
versioned separately from Lumerical: print `ansys.lumerical.core.__version__`
and read the installed `autodiscovery.py` when the details matter. In package
version `0.3.0`, `locate_lumerical_install()` resolves in this order:

1. `LUMERICAL_HOME` if set **and the path exists**. Returned immediately, with no
   deeper validation - a wrong-but-existing path is accepted and fails later at
   DLL load.
2. Windows registry `HKLM\SOFTWARE\ANSYS, Inc.\Lumerical`, value `installFolder`.
3. Directory scan of `C:\Program Files\Lumerical\` and
   `C:\Program Files\Ansys Inc\` on Windows, `/opt/lumerical/` and
   `~/Ansys/ansys_inc/Lumerical` on Linux. Picks the newest `v<YY><R>` that is
   at least `v221` (2022 R1) and contains `api/python/`.

Step 3 only ever looks at `C:`. **An install on another drive is found by the
registry key or not at all**, and the failure is a `UserWarning`, not an
exception:

```text
Lumerical installation not found. Set the LUMERICAL_HOME environment variable
or call InteropPaths.setLumericalInstallPath() to configure the path manually.
```

Set the path explicitly before first use:

```python
import os
os.environ["LUMERICAL_HOME"] = "<install>"
import ansys.lumerical.core as lumapi
```

or programmatically:

```python
import ansys.api.lumerical.lumapi as _lumapi
_lumapi.InteropPaths.setLumericalInstallPath("<install>")
import ansys.lumerical.core as lumapi
```

`setLumericalInstallPath` only assigns `LUMERICALINSTALLDIR` and
`INTEROPLIBDIR = <path>/api/python/`. It verifies neither exists.

**Do not mix 1a and 1c in one process.** PyLumerical's `_bind_lumapi_alias()`
inspects `sys.modules["lumapi"]` at import time and raises if it is not its own
module:

```text
RuntimeError: A different 'lumapi' module is already loaded (<path>).
PyLumerical requires <path>. Import ansys.lumerical.core before importing
lumapi or lumopt2.
```

The same guard exists for `lumopt2`. Pick one loader per process.

### 1d. The chdir trick, and why it works

SiEPIC-Tools appends `<install>/api/python` to `sys.path`, `os.chdir()`s into
that same directory, imports `lumapi`, then restores the previous cwd. That looks
superstitious. It is not, and the reason is visible in the installed source.

`InteropPaths.initLibraryEnv()` builds the PATH used while opening the session:

```python
modern_lumdir = os.path.join(cls.LUMERICALINSTALLDIR, "/bin")
```

`os.path.join` treats `/bin` as rooted and discards everything after the drive,
so this evaluates to `<drive>:/bin` on Windows and `/bin` on Linux - never
`<install>/bin`. Check it yourself:

```text
python -c "import os; print(os.path.join(r'C:\Program Files\ANSYS Inc\v999\Lumerical', '/bin'))"
C:/bin
```

`__open__` then calls `iapi.appOpen` inside
`with environ({"PATH": InteropPaths.ENVIRONPATH})`, so the install's `bin`
directory is **not** on PATH during the load, contrary to the code's evident
intent. Meanwhile `initLib` does `CDLL(InteropPaths.INTEROPLIB)` with
`INTEROPLIB = <install>/api/python/interopapi.dll`. That absolute path resolves,
but the DLL's own dependencies do not: `api/python/` contains exactly
`interopapi.dll`, `interopapi-remote.dll`, `Qt5Core.dll` and `Qt5Network.dll`,
and the OS loader has no reason to look there. Making `api/python` the current
directory puts the siblings in the search path.

The tidier modern equivalent on Windows:

```python
import os
API_PY = "<install>/api/python"
if hasattr(os, "add_dll_directory"):
    _dll_cookie = os.add_dll_directory(API_PY)   # keep the handle alive
```

Try the plain loader in 1a first; it usually needs neither workaround. Reach
for this only when the import itself dies at `CDLL`.

---

## 2. Session lifecycle

Constructor signature, straight from the class definitions in `lumapi.py`:

```python
FDTD(filename=None, key=None, hide=False, serverArgs={}, remoteArgs={}, **kwargs)
# identical for MODE, DEVICE, INTERCONNECT
```

| Argument | Effect |
| --- | --- |
| `filename` | One string. `.lsf`/`.lsfx` is run with `feval`; anything else is passed to `load`. |
| `key` | Deprecated. Leave it alone. |
| `hide=True` | Appends `&hide` to the open URL. Suppresses the CAD window **and every modal pop-up**. Mandatory for automation - a hidden modal dialog is an invisible hang. |
| `serverArgs` | Dict appended to the open URL as `&k=v`. Equivalent to command-line options on `fdtd-solutions`, e.g. `{"platform": "offscreen", "threads": "4"}`. Values are stringified. **Unknown keys are silently ignored** - no error, no warning. |
| `remoteArgs` | `{"hostname": ..., "port": ...}` (default port 8989), only for a Linux Interop Server. Switches the loaded library to `interopapi-remote.dll` / `libinteropapi-remote.so.1`. |
| `project=` kwarg | A project filename loaded before any `script=`. Prefer this over `filename`. |
| `script=` kwarg | One filename, or a list/tuple of them, `feval`'d after the project loads. A dict is not supported. |
| `serverArgs={"keepCADOpened": True}` | Consumed and removed by lumapi; makes `__del__` skip closing so the CAD survives until the interpreter exits. `lumapi.open(product, ...)` sets it for you. Do not use it in batch code. |

Startup does real work. It calls `getcommands`, splits the result, and binds one
Python method per script command onto the `Lumerical` class, attaching docstrings
from `api/python/docs.json`. Then, unless `remoteArgs` is in use, it calls
`self.cd(os.getcwd())`: **the session's working directory follows Python's at
construction time**, so relative paths passed to `save`/`load` resolve against
that, not against the `.fsp`. Pass absolute paths.

### Closing

```python
with lumapi.FDTD(hide=True) as fdtd:
    ...
# __exit__ calls close(self.handle) unconditionally
```

Or explicitly:

```python
fdtd = lumapi.FDTD(hide=True)
try:
    ...
finally:
    fdtd.close()     # sets self.handle = None; safe to call twice
```

`fdtd.exit()` does **not** exist. `exit` is in lumapi's `keywordsLumerical`
exclusion list and is never bound, so you get
`AttributeError: 'FDTD' object has no attribute 'exit'`. Same for every entry in
its `deprecatedScriptCommands` list, including `setparallel`, `setglobal`,
`getglobal`, `setsolver`, `showdata`, `monitors`, `sources`, `structures` - all
of which `getcommands` still reports as existing in the script language.

**Cost of a leak.** An open session holds a Lumerical license feature checked out
for the life of the process; `checkout("feature")` is documented as holding it
until the application closes, with closing the only way to release it. The engine
binary carries the strings `"Force quit may not check in your licenses
correctly."` and `"You may have to wait before running a new simulation, or reset
your licenses by hand if the quota limit has been exceeded."` - a killed or
leaked session can block the next run until the seat times out on the server.
Relying on `__del__` is not enough: it is skipped entirely when `keepCADOpened`
is set, and CPython gives no guarantee it runs at interpreter shutdown.

### Reusing a possibly dead handle

`lumapi.verifyConnection(handle)` raises `LumApiError("Session is already
closed")` when the app has gone away and `LumApiError("Could not verify
connection")` when `close()` already nulled the handle. Every `appCall` calls it
first, so a dead session surfaces as an exception, not as a hang. Probe with a
command that touches no project state:

```python
def live_session(session):
    """True if `session` can still take a command."""
    if session is None:
        return False
    try:
        session.version()          # cheapest round trip; returns the version string
        return True
    except Exception:              # LumApiError, AttributeError, OSError
        return False


def get_session(session, lumapi):
    if live_session(session):
        return session
    try:
        if session is not None:
            session.close()
    except Exception:
        pass
    return lumapi.FDTD(hide=True)
```

Catch broadly here. A session killed from outside can surface as `LumApiError`,
as `AttributeError` from the nulled handle, or as an `OSError` from the DLL.

One session per process. Parallelize with separate processes, each with its own
`APPDATA` (section 4).

---

## 3. In-process `run()`

`fdtd.run()` blocks until the solve finishes and reloads the solved project into
the same session, so results are immediately available through `getresult`.

Use it when the project is small, you want results in the same process, you are
inside a `lumopt` optimization, or you are driving `addjob`/`runjobs`. Avoid it
for long production solves: a crash in the CAD loses the run, and the Python
process sits holding a GUI seat for hours. Section 4 is the production path.

`run()` takes one optional integer, per the installed `docs.json`:

| Call | Meaning |
| --- | --- |
| `fdtd.run()` or `fdtd.run(3)` | Parallel, using the resource-manager configuration. Default. |
| `fdtd.run(2)` | Single-processor legacy mode; pop-ups do not take focus. |
| `fdtd.run(1)` | Single-processor legacy mode, avoiding MPI entirely. |

To queue several files instead: `addjob(filename, "FDTD")`, then `runjobs()`
(or `runjobs("FDTD", 0)` for single-process local execution), then `clearjobs()`.
`runjobs` blocks and, per `docs.json`, "If errors occur, the script will not
proceed."

### After a run, the project is locked

Once a solve completes the solver is in ANALYSIS mode. The two error texts
differ depending on what you tried:

```python
fdtd.run()
fdtd.setnamed("FDTD", "simulation time", 300e-15)
# LumApiError: 'you cannot modify most simulation objects while in analysis mode,
#  use switchtolayout first or modify only the analysis parameters of analysis groups'

fdtd.addrect(name="late")
# LumApiError: 'you cannot modify simulation objects while in analysis mode,
#  use switchtolayout first'
```

So the loop is always:

```python
print(fdtd.layoutmode())      # 1.0 = LAYOUT, 0.0 = ANALYSIS
fdtd.switchtolayout()         # required before ANY setnamed / add* / delete
fdtd.setnamed("src", "x", 1e-6)
fdtd.save(project)
fdtd.run()
data = fdtd.getresult("T", "T")   # extract EVERYTHING you need now
fdtd.switchtolayout()             # this discards all results
```

`switchtolayout()` **discards all results** - `docs.json` says so and the live
session confirms it (`getresult("FDTD","status")` drops from `2.0` to `0.0`).
Extract first, switch second.

### Turn drawing off while building

```python
fdtd.redrawoff()
...                   # hundreds of add*/set calls
fdtd.redrawon()
```

Per `docs.json` this "can greatly increase the speed of scripts that add large
numbers of objects". It is unnecessary inside a group setup script, where
redrawing is already off. With `hide=True` there is no viewport to update, but
`redrawoff()` costs nothing and keeps the same builder fast when someone runs it
with `hide=False`.

### Finished, decayed, converged

`run()` returns `None` either way. **Do not treat "it returned" as "it worked".**
"Did it work" is three separate questions, each with its own evidence:

| Question | Evidence | What it does not tell you |
| --- | --- | --- |
| 1. Did the engine finish? | `getresult("FDTD", "status")` is `1` or `2`; `simulationdiverged()` is `0`; the log has `Simulation completed successfully` and no diverging or user-request line | Whether the fields had decayed |
| 2. Was temporal decay adequate for this measurement? | Status `2` or the autoshutoff line in the log; the final `Auto Shutoff:` value; a time monitor where the measurement is taken | Whether the number is right |
| 3. Is the reported metric converged within tolerance? | The metric stops moving when simulation time, mesh, PML distance and the other controls are tightened | Nothing further; this is the claim itself |

`getresult("FDTD", "status")` reports how the last run ended. It is not a
convergence flag. The installed `lumopt/optimization.py` reads it in
`check_simulation_was_successful`: `1` is "run to full simulation time", `2` is
"autoshutoff triggered", and any other value raises
`FDTD simulation did not complete successfully: status <n>`. Measured with a
small project that ended on auto shutoff:

| Situation | `getresult("FDTD","status")` | `layoutmode()` |
| --- | --- | --- |
| Fresh project, never run | `0.0` | `1.0` |
| Project loaded from a `.fsp` that already holds those results | `2.0` | `0.0` |
| Immediately after that `run()` | `2.0` | `0.0` |
| After `switchtolayout()` | `0.0` | `1.0` |

Status `1` is not in that table: it is lumopt's reading of the same solver, so
confirm it on a deliberately time-limited run before branching on the 1-versus-2
distinction.

`fdtd.getresult("FDTD")` with one argument returns `'x\ny\nz\nstatus'` - `status`
is the only run-level result, and the FDTD object has no convergence result to
read. `fdtd.haveresult("T", "T")` returns `1.0`/`0.0` for "does monitor `T` carry a
result named `T`", which tells you data exists, not that it is trustworthy.

Use status and the engine log together. The log beside the `.fsp` carries the same
termination evidence plus the simulated duration and the final shutoff level - the
same file and the same strings as section 4 - so parse it after an in-process
`run()` too. If status and log disagree, treat the run as unverified.

---

## 4. Out-of-process engine runs

**This is the right default for production.** Build and save the `.fsp` from a
short-lived hidden session, close it, then hand the file to the standalone
engine. The Python process holds no license while the solve runs, a crash costs
one job instead of the whole batch, and the run is restartable.

### Binaries

All in `<install>/bin/`:

| Binary | Use |
| --- | --- |
| `fdtd-engine.exe` | Single process. The GPU solver lives here (`-gpu`). |
| `fdtd-engine-msmpi.exe` | Multi-process CPU via Microsoft MPI. |
| `fdtd-engine-impi.exe` | Multi-process CPU via Intel MPI. |

### Command lines

GPU, one process. The `-gpu ... -remote` form appears as a literal invocation
template inside `<install>/bin/fdtd-engine.exe` itself:

```text
fdtd-engine.exe -gpu -t 1 -remote <project.fsp>
```

CPU with MSMPI. This is exactly what the vendor's own
`<install>/bin/fdtd-run-local.bat` does, defaulting `-n` to
`%NUMBER_OF_PROCESSORS%`:

```text
"C:/Program Files/Microsoft MPI/Bin/mpiexec.exe" -n 8 "<install>/bin/fdtd-engine-msmpi.exe" -t 1 "<project.fsp>"
```

Flags confirmed present in the `fdtd-engine.exe` string table:

```text
-t  -n  -c  -ppn  -host  -hosts       process / thread layout
-remote  -vremote  -hide  -nw          no-GUI operation
-logall  -log-stdout  -fullinfo        logging
-gpu  -gpu-test  -gpu-export           GPU solver
-checkpoint  -checkpoint-period  -checkpoint-shutoff  -resume
-mesh-only  -setinitialconditions  -inmaterialfile  -outmaterialfile
-impi  -msmpi  -ompi  -mpich2nem  -nodaemon
-affinity  -optLevel  -shared-solve-license  -legacy-broadband  -benchmarksim
```

The engine prints no usage text and has no `-h`/`--help`. The `-remote` shape
comes from Lumerical's own launch template, which is embedded in the binaries as
`<root>/bin/<engine> -logall -remote -hide <fsp>`.

Total threads are processes x `-t`. Oversubscribing is slower, not faster.

### The log file

The engine writes `<project stem>_p0.log` **next to the project**, where `p0` is
MPI rank 0. Ranks above 0 stay silent unless you pass `-logall` or set the
resource property `"solver create log for all"`. Rank 0 carries the summary, so
`_p0.log` is the file to parse.

**Move a stale `_p0.log` aside before launching.** If the engine dies before it
opens the log it will not overwrite the old one, and your success check happily
reads last week's run. Rename it under a unique name rather than deleting it: it
is the only record of how the previous run ended, and a launch that then fails
should not have destroyed it. Fresh completion evidence is a `_p0.log` that
exists at the expected path after the engine exits - with the old one moved
away, any file there was written by this run.

### What the log actually says

This is the complete tail of a real run
(`fdtd-engine.exe -t 1 -remote tiny.fsp`, a 3x2 um 2D waveguide, 200 fs ceiling):

```text
Peak CPU memory used by end of meshing: 0.083192 GiB
All processes are communicating and ready to proceed to simulation...
Starting 2027 total iterations
2.36772% complete. Elapsed simulation time: 4.73544e-15 secs. Max time remaining: 0 secs. Auto Shutoff: 1
...
47.9464% complete. Elapsed simulation time: 9.58927e-14 secs. Max time remaining: 0 secs. Auto Shutoff: 7.81657e-06
100% complete. Max time remaining: 0 mins, 0 secs. Auto Shutoff: 7.81657e-06
Early termination of simulation, the autoshutoff criteria are satisfied.
Completed 972 iterations, or 9.589271e-14s of Simulation Time
Process 0 starting to collect data
Finished collecting data
Simulation completed successfully at: Fri Sep 11 04:55:52 2026
Peak CPU memory used in the simulation (GiB): 0.083203
Overall wall time measurements in seconds: 1.487491
  time to mesh and initialize: 0.004323
  time to run FDTD simulation: 0.025733
```

The header carries the license and memory facts you will want when triaging:

```text
CPU threads per process: 1
Ansys Lumerical 2026 R1 FDTD Solver Version 8.35.4413 (Windows 64bit)
using config file: Ansys Licensing set with ANSYSLMD_LICENSE_FILE
license host: <port>@<host>
host available memory (GiB) 25.823
Estimate of memory required: 0.072 GiB
Simulation size in gridpoints: 86 x 44 x 1
```

A GPU run adds `GPU streaming multiprocessors(SMs): <n>`, a
`Configured with CUDA_VISIBLE_DEVICES=<n>` line, and
`GPU device <name> has <n>Mb memory capacity; and <n>Mb is free.`

### The four terminations

All four literals were confirmed inside `fdtd-engine.exe`. They are mutually
exclusive; exactly one applies.

| Literal in `_p0.log` | Meaning |
| --- | --- |
| `Early termination of simulation, the autoshutoff criteria are satisfied.` | The fields decayed to `auto shutoff min` and the run stopped early (status `2`). Evidence of temporal decay, not of metric convergence. |
| `ERROR: Early termination of simulation, the electromagnetic fields are diverging.` | Diverged. Followed by a `fdtd-fix-divergence` link. A `WARNING:` variant of the same sentence also exists. |
| `Early termination of simulation by user request` | Killed. Partial data. |
| *(none of the above; the run reaches 100%)* | Ran to the `simulation time` ceiling (status `1`). The engine finished; temporal decay is **unproven**, not disproven. |

All four are followed by the same two lines:

```text
Completed %1 iterations, or %2s of Simulation Time
Simulation completed successfully at: <timestamp>
```

**`Simulation completed successfully` is written for every one of them**,
including a run that was still full of energy when the clock ran out. It answers
question 1 of section 3 only. Checking only for that string is a common way to
publish wrong numbers from a batch of FDTD runs: if the fields had not left the
domain, DFT monitors without apodization integrated a truncated signal, and a
broadband transmission spectrum from that file is rippled and wrong.

A run that reached the ceiling is not automatically wrong. A high-Q ringdown
analysed by its decay slope, or a measurement whose monitors are apodized or
time-gated, is designed to end that way. It does need its own decay evidence.
The reverse also holds: the autoshutoff line says the total-energy criterion was
met, and a weakly excited long-lived mode can still be ringing at a level that
matters to a narrowband metric, which is why `auto shutoff min` is tightened for
resonators.

Evidence for question 2, most direct first:

1. The `autoshutoff criteria are satisfied` literal is present (status `2`).
2. The final `Auto Shutoff:` value on the last progress line: the remaining
   energy as a fraction of the peak, to compare with `auto shutoff min`.
3. `simulated_s` from `Completed N iterations, or Xs of Simulation Time` against
   the configured `simulation time`. This survives log-format variation and is
   useful when the literal is unavailable, but a threshold on the ratio is a
   project policy, not a physical test: the shutoff criterion is only evaluated
   at intervals, so a genuine auto shutoff can land in the last percent of the
   ceiling.
4. A time monitor at the place the measurement is taken, for anything narrowband
   or resonant.

### Relevant solver properties and their defaults

Read back with `fdtd.getnamed("FDTD", "<property>")` after a bare `addfdtd()`.
Defaults have changed between releases, so read them on yours:

| Property | Default on 2026 R1 | Note |
| --- | --- | --- |
| `auto shutoff min` | `1e-05` | Some Lumerical documentation quotes `1e-4`. **Read it, do not assume it.** Tighten to `1e-6` for high-Q resonators and confirm the metric you care about stops moving. |
| `auto shutoff max` | `100000.0` | Abort threshold for runaway energy. |
| `use early shutoff` | `1.0` | Turn this off and the run always burns the full `simulation time`. |
| `use divergence checking` | `1.0` | What emits the diverging-fields line. |
| `simulation time` | `1e-12` (1000 fs) | A **safety ceiling**, not a target. Set it generously and let auto shutoff end the run. |
| `mesh accuracy` | `2.0` | Integer 1-8; cells per wavelength `{1:6, 2:10, 3:14, 4:18, 5:22, 6:26, 7:30, 8:34}`, all eight read back from `mesh cells per wavelength`. |
| `dt` | `7.5376e-17` on a 3x2 um 2D test | Derived from the mesh; do not set it directly, change `dt stability factor`. |
| `checkpoint during simulation` / `checkpoint at shutoff` | `0.0` / `0.0` | With `checkpoint period` = `10.0`. Enables `-resume`. |

### A runnable, failing-loud runner

```python
import os
import re
import subprocess
import time
import uuid
from pathlib import Path

LUMERICAL_HOME = Path("<install>")
FDTD_ENGINE = LUMERICAL_HOME / "bin" / "fdtd-engine.exe"

_COMPLETED = "Simulation completed successfully"
_SHUTOFF_FIRED = "Early termination of simulation, the autoshutoff criteria are satisfied."
_DIVERGED = "Early termination of simulation, the electromagnetic fields are diverging."
_USER_QUIT = "Early termination of simulation by user request"
_LICENSE = "License error:"
_ITER_RE = re.compile(
    r"Completed\s+(\d+)\s+iterations,\s+or\s+([0-9.eE+\-]+)s\s+of\s+Simulation Time"
)
_SHUTOFF_RE = re.compile(r"Auto Shutoff:\s*([0-9.eE+\-]+)")
_GPU_WARN_RE = re.compile(r"^Warning: GPU simulation .*$", re.MULTILINE)


class SolveError(RuntimeError):
    """The engine did not produce a trustworthy result."""


def run_fsp(
    project,
    *,
    gpu=True,
    threads=1,
    gpu_device="0",
    appdata_root=None,
    license_server=None,
    simulation_time_s=None,
    require_shutoff=True,
    ceiling_fraction=0.99,
    timeout_s=None,
):
    """Solve one .fsp with the standalone engine; raise unless the engine finished.

    require_shutoff is a policy, not a physics test: True also raises when the run
    ended at the 'simulation time' ceiling instead of on auto shutoff. Pass False
    for measurements designed to end at the ceiling and supply decay evidence
    yourself. Nothing here establishes that the reported metric is converged.

    license_server=None leaves licensing exactly as the calling environment has
    it (ANSYSLMD_LICENSE_FILE, ANSYS_ELASTIC_CLS, the Ansys client settings).
    Pass "port@host" only to override ANSYSLMD_LICENSE_FILE for this one child.

    An engine log left by an earlier run is moved aside, never deleted; its new
    path is returned as "previous_log" (None when there was none).

    Returns {"termination", "near_ceiling", "iterations", "simulated_s",
    "final_shutoff", "gpu_warnings", "log", "previous_log"}.
    """
    project = Path(project).resolve()
    if not project.is_file():
        raise FileNotFoundError(project)
    if not FDTD_ENGINE.is_file():
        raise FileNotFoundError(FDTD_ENGINE)

    engine_log = project.with_name(project.stem + "_p0.log")
    previous_log = None
    if engine_log.exists():
        # A stale log reads as success, so it must not sit at this path when the
        # engine starts. It is moved, not deleted: it is the only record of how
        # the previous run ended. rename() refuses to overwrite on Windows and
        # the name is unique, so no earlier log is lost either.
        stamp = time.strftime("%Y%m%dT%H%M%S", time.localtime(engine_log.stat().st_mtime))
        previous_log = engine_log.with_name(
            f"{engine_log.stem}.previous-{stamp}-{uuid.uuid4().hex[:8]}.log"
        )
        engine_log.rename(previous_log)

    # Private APPDATA so concurrent engines do not fight over Ansys settings.
    appdata = Path(appdata_root or project.parent / "_ansys_appdata") / project.stem
    appdata.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()           # licensing is inherited from the caller
    env["APPDATA"] = str(appdata)
    if license_server is not None:    # an explicit override for this child only
        env["ANSYSLMD_LICENSE_FILE"] = license_server
    if gpu:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_device)

    command = [str(FDTD_ENGINE)]
    if gpu:
        command.append("-gpu")
    command += ["-t", str(threads), "-remote", str(project)]

    stdout_log = project.with_name(project.stem + "_stdout.log")
    with stdout_log.open("w", encoding="utf-8") as handle:
        handle.write(subprocess.list2cmdline(command) + "\n\n")
        handle.flush()
        result = subprocess.run(
            command,
            cwd=str(project.parent),
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            timeout=timeout_s,
        )
    kept = f"; the previous run's log is kept at {previous_log}" if previous_log else ""
    if result.returncode != 0:
        raise SolveError(f"engine exit code {result.returncode}; see {stdout_log}{kept}")
    # The old log was moved away, so a file here is this run's and nothing else's.
    if not engine_log.is_file():
        raise SolveError(f"engine wrote no {engine_log.name}; see {stdout_log}{kept}")

    text = engine_log.read_text(encoding="utf-8", errors="replace")
    if _LICENSE in text:
        line = next(l for l in text.splitlines() if _LICENSE in l)
        raise SolveError(f"{line.strip()}  ({engine_log})")
    if _DIVERGED in text:
        raise SolveError(f"fields diverged: {engine_log}")
    if _USER_QUIT in text:
        raise SolveError(f"engine terminated by user request: {engine_log}")
    if _COMPLETED not in text:
        raise SolveError(f"no completion line in {engine_log}")

    match = None
    for match in _ITER_RE.finditer(text):
        pass
    if match is None:
        raise SolveError(f"no iteration summary in {engine_log}")
    iterations, simulated_s = int(match.group(1)), float(match.group(2))

    shutoffs = _SHUTOFF_RE.findall(text)
    final_shutoff = float(shutoffs[-1]) if shutoffs else None

    # How the run ended is read from the engine's own literal. The duration ratio
    # is reported, never used to overrule a genuine auto shutoff.
    termination = "autoshutoff" if _SHUTOFF_FIRED in text else "time_limit"
    near_ceiling = (
        simulation_time_s is not None
        and simulated_s >= ceiling_fraction * simulation_time_s
    )
    if require_shutoff and termination != "autoshutoff":
        raise SolveError(
            f"{project.name} ended at the 'simulation time' ceiling "
            f"({simulated_s:.4e} s, {iterations} iterations) with auto shutoff at "
            f"{final_shutoff}: temporal decay is unproven for this run"
        )

    return {
        "termination": termination,
        "near_ceiling": near_ceiling,
        "iterations": iterations,
        "simulated_s": simulated_s,
        "final_shutoff": final_shutoff,
        "gpu_warnings": _GPU_WARN_RE.findall(text),
        "log": engine_log,
        "previous_log": previous_log,
    }
```

The runner answers question 1 and, through `termination`, records the evidence
for question 2. `require_shutoff=True` suits broadband transmission-type
measurements, where a run that reached the ceiling is suspect; turn it off for a
ringdown or a gated measurement and keep the returned `termination`,
`final_shutoff` and `simulated_s` with the result. Pass `simulation_time_s` to
get `near_ceiling`, a flag for runs that shut off within `ceiling_fraction` of
the limit and deserve a second look; the fraction is yours to choose. Question 3
needs a convergence study, not a log parser. Always look at the returned
`gpu_warnings` - see section 5 for why a warning there changes your physics.

Two things the runner deliberately leaves alone. Licensing: with
`license_server=None` the child inherits the caller's licensing environment
unchanged, so a machine that reaches its server through `ANSYSLMD_LICENSE_FILE`,
`ANSYS_ELASTIC_CLS` or the Ansys client settings keeps doing so; a hard-coded
`port@host` default would silently point every run at one particular server. And
the previous run's log: it is renamed to
`<stem>_p0.previous-<its timestamp>-<random>.log` beside the project and its path
is returned as `previous_log`, so deleting or archiving it is the caller's
decision, made after this run has produced its own evidence.

### `APPDATA` isolation

Ansys writes per-user settings under `%APPDATA%`. Two engine processes sharing it
can corrupt each other's settings, race on the license configuration, or raise a
pop-up nobody sees. Give each run its own:

```python
def configure_ansys_environment(tag, log_dir, license_server=None):
    appdata = Path(log_dir) / f"ansys_appdata_{tag}"
    appdata.mkdir(parents=True, exist_ok=True)
    os.environ["APPDATA"] = str(appdata)
    if license_server is not None:        # None: keep whatever is already configured
        os.environ["ANSYSLMD_LICENSE_FILE"] = license_server
    return appdata
```

Mutating `os.environ` affects the whole process; mutating a copied `env=` dict
affects only that child. Prefer the copy for engine launches, and set the
process-wide one only in a worker process that does nothing else.

### `ANSYSLMD_LICENSE_FILE`

Format `port@host`. When set, the log prints
`using config file: Ansys Licensing set with ANSYSLMD_LICENSE_FILE` and
`license host: <value>`. The engine's own license failure strings:

```text
License error: No license server configured. Please set either ANSYSLMD_LICENSE_FILE or ANSYS_ELASTIC_CLS environment variable.
License error: Failed to connect to license server. Please verify the server is running and accessible.
Could not connect to Ansys license server specified at
```

They all start with `License error:`, so grep for that prefix when triaging.
Note the binary also carries `"If FlexNet Publisher License Servers are enabled
in the Ansys Client Settings Utility, they will take precedence over these
settings."` - a GUI-configured server silently overrides your environment
variable.

### CPU affinity on hybrid P/E-core CPUs

On a CPU that mixes performance and efficiency cores, the efficiency cores
stall MPI barriers and the whole run drops to their pace, so CPU solves and
CPU-heavy exports are pinned to the performance cores. Which logical CPU
numbers those are depends on the processor: look them up for the machine
(Task Manager, `lscpu --extended`, or the vendor's topology tool) and pass them
in; there is no portable default.

```python
def set_cpu_affinity(logical_cpus):
    """Pin this process, and the children it spawns, to the given logical CPUs."""
    import psutil
    cpus = sorted(int(cpu) for cpu in logical_cpus)
    psutil.Process().cpu_affinity(cpus)
    if psutil.Process().cpu_affinity() != cpus:
        raise RuntimeError("CPU affinity could not be enforced")
```

Children inherit the mask, so call it in the parent before `subprocess.run`.
Pinning the Python coordinator alone does nothing if the engine is launched by
something that resets affinity - check the real `fdtd-engine*.exe` process, not
the wrapper. Low total CPU usage is normal while the GPU solver runs; judge
progress from log growth, never from process existence.

---

## 5. Resources and GPU

Resource settings live in the resource manager, are stored per product, and are
read by `run()` and by the job manager. They are **not** properties of the FDTD
object, and they do not travel with the `.fsp`.

### Reading the resource table

`setresource("solver")` with one argument returns the number of configured
resources; `getresource("solver", index, "property")` reads one field. Indices
are 1-based. On a machine with one CPU row and one GPU row:

```python
fdtd.setresource("FDTD")                            # -> 2.0   (two resource rows)
fdtd.getresource("FDTD", 1, "name")                 # -> 'Local Host'
fdtd.getresource("FDTD", 1, "device type")          # -> 'CPU'
fdtd.getresource("FDTD", 1, "threads")              # -> '12'
fdtd.getresource("FDTD", 1, "processes")            # -> '1'
fdtd.getresource("FDTD", 1, "capacity")             # -> '1'
fdtd.getresource("FDTD", 1, "job launching preset") # -> 'Local Computer'
fdtd.getresource("FDTD", 2, "device type")          # -> 'GPU 0'
```

**Values come back as strings**, including numeric ones. Writing accepts a
number and reads back as a string: `setresource("FDTD", 1, "threads", 8)` then
`getresource("FDTD", 1, "threads")` returns `'8'`.

### The indexed `setresource` signature

```python
fdtd.setresource("FDTD", 1, "device type", "GPU")     # or "CPU"; returns None
print(fdtd.getresource("FDTD", 1, "device type"))     # 'GPU'
```

The 4-argument form `setresource("solver", resource_num, "property", "value")` is
what the official reference documents, and is the form from 2025 R2 (v252) on.
The 3-argument form exists for non-indexed settings and validates its
arguments, so a device-type call written for a 2024 release is rejected with an
exact message:

```python
fdtd.setresource("FDTD", 1, 1)
# LumApiError: 'Using setresource with 3 arguments, 2nd argument must be a string'
```

The binaries also carry the messages emitted for the 2024 device-type form:

```text
The syntax for this command has changed. To set the resource device type to GPU for a specific resource, use setresource("FDTD", resource index, "device type", "GPU")
The syntax for this command has changed. To see the device type for a specific resource, use getresource("FDTD", resource index, "device type")
Using setresource with 3 arguments, 3rd argument must be a scalar number
: multiple arguments are deprecated.  Use addresource, getresource and setresource instead.
```

Because the wrong form raises rather than being ignored, code that must run on
releases from both sides of that change (the pattern is used in SiEPIC/gds_fdtd)
tries the indexed form first:

```python
def select_device(fdtd, device="GPU", index=1):
    try:
        fdtd.setresource("FDTD", index, "device type", device)   # 2025 R2 (v252) and later
    except Exception:
        fdtd.setresource("FDTD", device, index)                  # 2024 releases
```

An invalid device string is rejected with `"the device type is not valid.
Expected one of the following options: "`, so only `"CPU"` and `"GPU"` are safe
to write.

### Resource property names

From the string table of `fdtd-solutions.exe` (2026 R1):

```text
hostname            processes           threads             capacity
job launching preset                    device type
mpi executable      mpi extra command line options
override mpi library path               mpi library path
mpi no default options                  mpi use processor binding when available
mpi bypass on localhost
solver executable   solver extra command line options
solver checkpoint directory             solver gpu devices
solver no default options               solver create log for all
scheduler command   submission script
additional environment variables        additional environment variables input
sm estimate         total cores
```

So threads and processes are:

```python
fdtd.setresource("FDTD", 1, "processes", 1)
fdtd.setresource("FDTD", 1, "threads", 8)
```

A name not in the table raises, e.g.
`LumApiError: "the requested property 'Extra mpi command line arguments' was not
found"`.

### `express mode` is obsolete

`express mode` selected the GPU solver in 2024 releases. Since the resource
manager took that over it is neither a property nor silently ignored - on
2026 R1 it raises:

```python
fdtd.setnamed("FDTD", "express mode", 1)
# LumApiError: "The property 'express mode' is now obsolete and should no longer be used.
#  Use the resource manager or the dedicated UI buttons to choose either CPU or GPU simulation."
```

It is also absent from the property list `getnamed("FDTD")` reports. Use
`device type`.

### `runsystemcheck`

`runsystemcheck()` is in `getcommands` but not in `docs.json`. It returns a
populated dict **when a solver region exists**, and `{}` when there is nothing
to check. Measured on a loaded 2D project:

```python
check = fdtd.runsystemcheck() or {}
check["Memory_Recommended_Bytes"]    # 77436744.0        (float, bytes)
check["Total_FDTD_Yee_Nodes"]        # '0.003784'        (STRING, millions of nodes)
check["Approximate_Memory_Requirements"]["Running_Simulation_Bytes"]    # 77240753.0
check["Approximate_Memory_Requirements"]["Initialization_and_Mesh_Bytes"]
check["Approximate_Memory_Requirements"]["Alert"]        # conformal-mesh caveat text
check["Frequency_WaveLength_Settings"]["Simulation_Bandwidth"]["Maximum_Wavelength_Micrometer"]
check["Memory_Details"]["Monitors"]   # per-monitor memory, keyed by mangled object name
check["Mesh_Override"]                # '' when none
```

There is no `Memory_Recommended` key, only `Memory_Recommended_Bytes`, and
`Total_FDTD_Yee_Nodes` is a string. Always use `.get()`:

```python
check = fdtd.runsystemcheck() or {}
nodes = float(check.get("Total_FDTD_Yee_Nodes", 0) or 0)
bytes_needed = check.get("Memory_Recommended_Bytes")
```

Call it on the built project **before** saving and launching; it is the cheapest
way to catch a mesh that will not fit in GPU memory.

### What the GPU solver refuses

Verified error/warning literals in `fdtd-engine.exe`. Errors abort the run; the
warnings silently change your physics.

| Engine message | Consequence |
| --- | --- |
| `Error: GPU simulation only supports 3D simulation region.` / `Error 2D Simulation not supported with GPU` | Run 2D on CPU. |
| `Error: GPU simulation does not support the use of TFSF sources.` | Scattering setups go to CPU. |
| `Error: GPU simulation does not support the use of BFAST sources.` | So does broadband-angled BFAST. |
| `Error: GPU simulation does not support (legacy) uniform anisotropic PML.` | Switch `pml type` to `stretched coordinate PML`. |
| `Error: GPU simulation does not support the use of deprecated mesh refinement '<name>'` | Use conformal mesh refinement. |
| `Error: GPU simulation does not support grid attribute types of 'lc orientation', 'permittivity rotation', 'matrix transform', 'np density', 'temperature'.` | Anisotropy/coupling workflows are CPU-only. |
| `Error: GPU simulation does not support the use of the following materials: <list>` | Usually a nonlinear or plugin material. |
| `Warning: GPU simulation does not support DFT monitor apodization.` | Apodization is **ignored**, not applied. Numbers differ from the CPU run with no error. |
| `Warning: GPU simulation does not support spatial interpolation with time monitors.` | Time-monitor sample points move. |
| `Warning: GPU simulation does not support the use of movie monitors.` | No movie output. |
| `Error cannot resume checkpoint with GPU` | Checkpoint restart is CPU-only. |
| `Multi-node GPU simulations require a CUDA-aware MPI installation` | One GPU per process locally. |

Memory is the other GPU gate. The engine prints `Minimum memory estimate for
GPU` and `Maximum memory estimate for GPU`, plus `Warning: GPU minimal memory
estimate may be inaccurate!`, and refuses with `GPU device reports insufficient
total memory. At least <n>Mb is required, while total memory capacity is <n>`.
Restrict visible devices with `CUDA_VISIBLE_DEVICES` in the child `env`, which
the log echoes back as `Configured with CUDA_VISIBLE_DEVICES=0`.

---

## 6. Error handling

### `lumapi.LumApiError`

Every script call goes through `appCall`, which wraps your command in a Lumerical
`try{...}catch(...)`, retrieves the caught message, strips the leading
`Error: prompt line N:` with a regex, and raises `LumApiError(message)`. Three
consequences:

- The Python traceback points at `appCall`, never at the Lumerical statement. The
  message text is the only locator you get - log the object and property name
  yourself.
- Argument-type mistakes get an appended hint. If the message contains `argument`
  plus `must be one of` / `type is not supported` / `is incorrect`, lumapi appends
  `" - <command> arguments were converted to (<lum types>)"`, which tells you how
  Python types were marshalled.
- `LumApiError.__str__` is `repr(self.value)`, so it prints wrapped in quotes.
  Strip them before matching, or use `in` tests.

### `inactive` vs `doesn't have`

Only `add*` commands go through `appCallWithConstructor`, and only it converts
`LumApiError` into `AttributeError`. The branch is a substring test on the word
`inactive`:

| Exception | What it means | What to change |
| --- | --- | --- |
| `AttributeError: In 'addfdtd', 'index' property is inactive` | The property **exists on this object** but is gated by another property whose current value disables it. Here `index` needs `background material` set to `<Object defined dielectric>` first. | An **ordering** fix. Move the gating property earlier in your `OrderedDict`. Not a typo. |
| `AttributeError: Type added by 'addrect' doesn't have 'radius' property` | The property is **not on this object type at all**, or is misspelled, or you used an underscore inside a `properties=` mapping (only kwargs get `_` -> space translation). | A **name** fix. Run `lum_docs.py props addrect`, or `print(fdtd.getnamed("<obj>"))`. |
| Plain `LumApiError: "in setnamed, the requested property 'kx' is inactive"` | Same gating cause, but outside a constructor, so no translation happens. | As the first row. Set the gating property (`kx` needs Bloch boundaries) first. |

Measured shapes:

```python
fdtd.addrect(properties=OrderedDict([("nonexistent prop", 1)]))
# AttributeError: Type added by 'addrect' doesn't have 'nonexistent prop' property

fdtd.setnamed("FDTD", "kx", 0.1)
# LumApiError: "in setnamed, the requested property 'kx' is inactive"

fdtd.setnamed("FDTD", "name", "solver")
# LumApiError: "in setnamed, the requested property 'name' is inactive"
```

That last one is structural: **the FDTD solver object cannot be renamed.** Always
address it as `"FDTD"`. Ports live at `"FDTD::ports::<name>"`.

The "doesn't have" branch is the `else` of an `if "inactive" in str(e)`, so it is
a catch-all, not a real "no such property" probe. When the wording surprises you,
confirm with `getnamed` before believing it.

### A helper that says something useful

```python
import difflib


def explain_lum_error(session, objname, exc):
    """Turn a LumApiError/AttributeError into a message naming the real problem."""
    text = str(exc)
    try:
        available = [p for p in session.getnamed(objname).split("\n") if p]
    except Exception:
        available = []

    if "inactive" in text:
        return (f"{text}\n  -> the property exists on '{objname}' but is gated. "
                f"Set its controlling property first (material before index, "
                f"'monitor type' before spans, 'injection axis' before transverse "
                f"spans, Bloch boundaries before kx/ky/kz) and order your "
                f"OrderedDict accordingly. 'name' on the FDTD object is permanently "
                f"inactive - the solver cannot be renamed.")

    if "doesn't have" in text:
        name = text.split("'")[-2] if text.count("'") >= 2 else ""
        close = difflib.get_close_matches(name, available, n=3, cutoff=0.6)
        hint = f" Did you mean: {close}?" if close else ""
        if "_" in name:
            hint += " (underscores are translated for kwargs only, not for properties=)"
        return f"{text}\n  -> '{objname}' has {len(available)} properties.{hint}"

    return text
```

`session.getnamed("objname")` with **one** argument returns every property name
on that object, newline separated; `session.getresult("objname")` with one
argument does the same for result names. Those two calls are the ground truth for
the installed version and beat any cached list.

### Duplicate names

Adding a second object with an existing name is never an exception, and what
happens next depends on the operation: `setnamed` writes to every match,
`getnamed` returns the smallest value when the matches differ, and a Python
object handle only raises a `lumWarning`. The per-operation table is in
[api-pitfalls.md](api-pitfalls.md). Give every object a unique name and require
`getnamednumber("<name>") == 1` before you mutate it.

---

## 7. Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `import lumapi` -> `ModuleNotFoundError` | `api/python` is not on `sys.path`; lumapi is never installed into site-packages. | Load it by absolute path with the `importlib` loader in 1a, or append `<install>/api/python` to `sys.path`. |
| `import lumapi` -> `ImportError: Unable to find file ...interopapi.dll`, or an `OSError` at `CDLL` | `LUMERICALINSTALLDIR` resolved to the wrong root, or the loader cannot find `Qt5Core.dll`/`Qt5Network.dll` beside the interop DLL. lumapi's own PATH fix is broken: `os.path.join(root, "/bin")` evaluates to `<drive>:/bin`. | Point at the real `api/python`; on Windows register it with `os.add_dll_directory`, or `os.chdir` into it around the import and restore the cwd after. |
| `UserWarning: Lumerical installation not found` from `ansys.lumerical.core`, then a later crash | Autodiscovery only scans `C:\Program Files\...`; the registry key was absent or the install is on another drive. | Set `LUMERICAL_HOME` to the install root, or call `InteropPaths.setLumericalInstallPath(...)` **before** importing. |
| `RuntimeError: A different 'lumapi' module is already loaded` | You used the pinned importlib loader (1a) and then imported `ansys.lumerical.core`, which refuses to alias over a foreign `lumapi`. | Pick one loader per process. If you need PyLumerical, import it first and never run the 1a loader. |
| `AttributeError: 'FDTD' object has no attribute 'runparallel'` (or `exit`, `setparallel`, `setglobal`, `showdata`) | `docs.json` and `getcommands` list different command sets (section 0); lumapi also refuses to bind its `keywordsLumerical` and `deprecatedScriptCommands` lists. | `close()` instead of `exit()`; `run()`/`setresource(...)` instead of `runparallel`/`setparallel`. Check membership in `getcommands`, not in `docs.json`. |
| `License error: No license server configured.` in `_p0.log` | `ANSYSLMD_LICENSE_FILE` was not inherited by the child - typically you built `env` from scratch instead of `os.environ.copy()`. | Build the child env from `os.environ.copy()` so the caller's licensing is inherited; set `env["ANSYSLMD_LICENSE_FILE"] = "port@host"` only when the caller has none or you mean to override it, and confirm the log echoes `license host:`. |
| Environment variable is set but the log names a different server | `"If FlexNet Publisher License Servers are enabled in the Ansys Client Settings Utility, they will take precedence over these settings."` | Clear the GUI-configured server, or stop fighting it and use its value. |
| Second concurrent run cannot check out a license, or hangs, after you killed the first | A killed session does not check its seat back in (`"Force quit may not check in your licenses correctly."`). | Always close through the context manager or `try/finally`; wait for the server timeout or reset the seat before retrying. |
| Two concurrent engines corrupt each other's settings or stall on an invisible dialog | They share `%APPDATA%`. | Give every process its own `APPDATA` directory (section 4) and always pass `hide=True` to interactive sessions. |
| `LumApiError: 'you cannot modify simulation objects while in analysis mode, use switchtolayout first'` | The solver is in ANALYSIS mode after a solve. | Check `fdtd.layoutmode()` (1.0 = LAYOUT), extract your results, then `fdtd.switchtolayout()` - which discards them, so extract first. |
| Results vanished after an edit loop | `switchtolayout()` deletes all results; `getresult("FDTD","status")` drops from `2.0` to `0.0`. | Extract everything into NumPy before switching. |
| `setresource("FDTD", "GPU", 1)` raises `The syntax for this command has changed...`, or `setresource("FDTD", 1, 1)` raises `2nd argument must be a string` | The 2024 GPU form was removed in 2025 R2 (v252). | `setresource("FDTD", 1, "device type", "GPU")`; add the 2024 form as a `try/except` fallback only if the code must also run on a 2024 release. |
| `setnamed("FDTD", "express mode", 1)` raises `"...is now obsolete..."` | The resource manager selects the device; `express mode` is obsolete. | Use `setresource("FDTD", index, "device type", "GPU")`. |
| `runsystemcheck()["Memory_Recommended"]` -> `KeyError`, or the call returns `{}` | The key is `Memory_Recommended_Bytes`, and the command returns `{}` when no solver region exists yet. | Add the FDTD region first, then `check = fdtd.runsystemcheck() or {}` and `.get()` everything. |
| Engine exits immediately, `_p0.log` is missing or stale, script reports success | The engine never started (bad path, missing MPI, license failure) and your check read the previous run's log. | Move `_p0.log` aside under a unique name before launching (do not delete it), fail if a new one is not created, and capture the child's stdout/stderr to a separate file. |
| `"Simulation completed successfully"` but transmission is nonsense, or spectra look rippled and truncated | The run reached the `simulation time` ceiling (status `1`, no autoshutoff line) with residual energy still in the domain when the DFT closed. | Establish how the run ended from status and log. For a transmission-type measurement raise `simulation time` until auto shutoff fires, or find the trapped mode; confirm the decay with a time monitor. |
| The run always burns the full `simulation time`, whatever you do | `use early shutoff` is `0`, or `auto shutoff min` was loosened past the point of firing. | `getnamed("FDTD", "use early shutoff")` must be `1.0`; read the default `auto shutoff min` with `getnamed` (`1e-05` on 2026 R1). |
| `ERROR: Early termination of simulation, the electromagnetic fields are diverging.` | Typically a dispersive material fit going active, a mesh override reaching into the PML, or too large a `dt stability factor`. | Check the material fits, keep overrides out of the PML, lower `dt stability factor`; the log links `fdtd-fix-divergence`. |
| Monitor data carries `" is from a simulation that diverged."` | You are reading data the engine already flagged as garbage. | Discard and re-solve; do not post-process it. |
| GPU run aborts with `Error: GPU simulation only supports 3D simulation region.` or `...does not support the use of TFSF sources.` | GPU solver feature gaps (full list in section 5). | Drop `-gpu` / set `device type` to `CPU` for those projects. |
| GPU and CPU give different numbers for the same project, with no error | `Warning: GPU simulation does not support DFT monitor apodization.` (or the time-monitor interpolation warning) - the setting was silently ignored. | Grep `_p0.log` for `Warning: GPU simulation` on every GPU run; move apodized monitors to CPU. |
| MPI CPU run is far slower than the core count suggests, desktop lags | Work landed on efficiency cores and every MPI barrier waits for them. | Pin the launching process to the performance-core logical CPUs before spawning (section 4); verify the affinity of the real `fdtd-engine*.exe`, not the wrapper. |
| Two objects with the same name, and edits land on the wrong one or on both | Duplicate names are not an error; `setnamed` writes to every match, `getnamed` returns the smallest differing value, and an object handle only warns. | Give every object a unique name; check `getnamednumber("<name>") == 1` before mutating. |
| `save("out.fsp")` lands somewhere unexpected | The session `cd`'d to Python's cwd at construction time, and relative paths resolve there. | Pass absolute paths to `save`/`load`/`addjob`. |
| Script is slow with no solve running | Every `getv`/`getresult` copies data across the process boundary; pulling arrays in a loop dominates. | Batch the work into one `eval` and retrieve once. |
| `lumapi.getVar(handle, "E")` misbehaves on Windows | Documented as broken in SiEPIC-Tools, which guards it with `if not 'win' in sys.platform`. | Use the bound method `fdtd.getv("E")` or `fdtd.getresult(...)` instead of the module-level `getVar`. |
