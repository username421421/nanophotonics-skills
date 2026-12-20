# PyLumerical

PyLumerical is the PyAnsys package `ansys-lumerical-core`, imported as
`ansys.lumerical.core`. It drives an installed Lumerical from an ordinary Python
environment and wraps the same interface the application ships as `lumapi.py`:
session classes, script commands as methods, `putv`/`getv`, `getresult`, object
handles and error types are the same code. Everything else in this skill -
property names, ordering, result shapes, running, pitfalls - therefore applies
unchanged, and this file covers only what is specific to the package.

Choosing between the package and the bundled file, the import guard that stops
both being loaded in one process, and how the package finds an installation
(`LUMERICAL_HOME`, registry, default folders) are in
[running.md](running.md), section 1.

- [Install and import](#install-and-import)
- [Object handles](#object-handles)
- [Custom script functions](#custom-script-functions)
- [lumopt2](#lumopt2)
- [Official pages](#official-pages)
- [Troubleshooting](#troubleshooting)

## Install and import

```text
python -m venv .venv
.venv\Scripts\activate            Windows; elsewhere: source .venv/bin/activate
python -m pip install ansys-lumerical-core
```

- The package is an automation layer, not a solver. A local Lumerical
  installation and its licenses are still required, and a session checks out a
  GUI license exactly as with the bundled file.
- The package and Lumerical are versioned separately. The package documentation
  states the oldest supported Lumerical release (2022 R1 in the pages this file
  was written from); `python -m pip show ansys-lumerical-core` and
  `ansys.lumerical.core.__version__` give the package version in use.
- Importing the package runs installation discovery. If it warns that no
  installation was found, or picks the wrong one, set `LUMERICAL_HOME` to the
  install root before the import.

```python
import ansys.lumerical.core as lumapi          # sessions: lumapi.FDTD, lumapi.MODE, ...
import ansys.lumerical.core.lumopt2 as lmpt    # inverse design, where the installation ships it
```

The `as lumapi` alias is the documented form, so code written against either
entry point reads the same from the session object down:

```python
with lumapi.FDTD(hide=True) as fdtd:
    fdtd.addfdtd(dimension="2D", x_span=3.0e-6, y_span=1.0e-6)
    fdtd.save("base.fsp")
```

Session classes are `FDTD` (`.fsp`), `MODE` (`.lms`), `DEVICE` (`.ldev`) and
`INTERCONNECT` (`.icp`). Constructor arguments, `serverArgs`, closing and the
working directory are described in [running.md](running.md), section 2.

## Object handles

An `add*` constructor returns a handle to the object it created, and
`getObjectById` returns one for an existing object. A handle reads and writes
properties by their exact names:

```python
source = fdtd.addgaussian(name="src", injection_axis="z", direction="Forward")
source["x span"] = 3.0e-6
source["wavelength start"] = 1.50e-6
print(source["wavelength stop"])
```

- A handle addresses its object **by name**. With duplicate names it warns and
  can read or write the wrong object ([api-pitfalls.md](api-pitfalls.md)), so
  give every object a unique name before using handles.
- Keyword arguments translate `_` to a space (`x_span` is `"x span"`) and are
  applied after any `properties=` mapping. Where one property gates another -
  monitor type before spans, injection axis before transverse spans, an override
  flag before the value it enables - pass `properties=OrderedDict([...])` in the
  required order instead.
- `getParent()` and `getChildren()` walk the object tree. Use them to inspect a
  project; build with explicit names.

## Custom script functions

Functions defined in `.lsf` files become session methods when the files are
loaded at construction, or after their text is evaluated:

```python
from pathlib import Path

with lumapi.FDTD(script=["helpers.lsf"], hide=True) as fdtd:
    value = fdtd.custom_function(1.0, 2.0)

with lumapi.FDTD(hide=True) as fdtd:
    fdtd.eval(Path("helpers.lsf").read_text(encoding="utf-8"))
    value = fdtd.custom_function(1.0, 2.0)
```

Call them with positional arguments; keyword arguments are a feature of the
`add*` constructors only. Script-language operators and reserved variables such
as `c` have no Python counterpart: compute in Python, or `eval()` the expression
and read the result with `getv`. The two workspaces share nothing implicitly.

## lumopt2

`lumopt2` is the inverse-design module used through PyLumerical. It is part of
the Lumerical installation, not of the pip package, and exists only on releases
that ship it. The PyLumerical documentation names the first such release
(2026 R1.2 in the pages this file was written from); a 2026 R1 installation
does not contain it. Confirm on the installation in use before planning around
it - [sweeps-optimization.md](sweeps-optimization.md) has the commands, and
covers the bundled `lumopt` that every installation with an `api/python/lumopt`
folder provides.

- Import it only as `ansys.lumerical.core.lumopt2`. Do not add Lumerical install
  folders to `sys.path` to reach it; the package refuses a `lumopt2` it did not
  load itself. Inside the application's own script editor the form is
  `import lumopt2 as lmpt`, because that environment uses the bundled Python.
- The official workflow has these parts: a function that builds the base
  simulation in a session (solver region, materials, structures, ports,
  monitors); a parametrization of the design region; a figure of merit built
  from monitor or port results; a project that ties them together; an
  optimizer; and optional callbacks for logging and plots.
- It is not a generic optimizer wrapper. The base simulation has to be a valid
  FDTD setup with correct ports and monitors, and the figure of merit has to be
  the physical quantity wanted; validate both with a plain forward run first.
- Class and function names belong to the release. Take them from the installed
  module (`sorted(dir(lmpt))`, `help(...)`) and the API reference below, not
  from memory or from this file.

## Official pages

The PyLumerical documentation at `lumerical.docs.pyansys.com` describes the
current package release; `version/stable` in a URL follows it.

| Page | Use for |
| --- | --- |
| [PyLumerical home](https://lumerical.docs.pyansys.com/version/stable/index.html) | Scope of the package, supported products, `lumopt`/`lumopt2` note |
| [Installation and getting started](https://lumerical.docs.pyansys.com/version/stable/getting_started/index.html) | Install, requirements, `LUMERICAL_HOME`, import forms, first project |
| [User guide](https://lumerical.docs.pyansys.com/version/stable/user_guide/index.html) | Index of the automation and `lumopt2` topics |
| [Session management](https://lumerical.docs.pyansys.com/version/stable/user_guide/session_management.html) | Product sessions, context managers, several sessions, `serverArgs`, closing |
| [Script commands as methods](https://lumerical.docs.pyansys.com/version/stable/user_guide/script_commands_as_methods.html) | Command methods, constructor forms, loading `.lsf` functions, unsupported constructs |
| [Working with simulation objects](https://lumerical.docs.pyansys.com/version/stable/user_guide/working_with_simulation_objects.html) | `OrderedDict`, keyword arguments, object handles, duplicate names, tree traversal |
| [Passing data](https://lumerical.docs.pyansys.com/version/stable/user_guide/passing_data.html) | Type conversion, `getv`, `putv`, copy semantics |
| [Accessing simulation results](https://lumerical.docs.pyansys.com/version/stable/user_guide/accessing_simulation_results.html) | `getresult`, `getdata`, dataset dictionaries |
| [API reference](https://lumerical.docs.pyansys.com/version/stable/api/index.html) | Index of the API pages |
| [Interface classes](https://lumerical.docs.pyansys.com/version/stable/api/interface_class.html) | `FDTD`, `MODE`, `DEVICE`, `INTERCONNECT` sessions |
| [Auxiliary classes](https://lumerical.docs.pyansys.com/version/stable/api/simobject_class.html) | `SimObject`, `SimObjectResults`, `SimObjectId` |
| [Autodiscovery](https://lumerical.docs.pyansys.com/version/stable/api/autodiscovery.html) | How an installation is located |
| [Examples](https://lumerical.docs.pyansys.com/version/stable/examples.html) | Index of the official examples |
| [Basic session management](https://lumerical.docs.pyansys.com/version/stable/examples/Sessions_and_Objects/basic_session_management/basic_session_management.html) | Session startup and context managers |
| [Basic FDTD - script-command style](https://lumerical.docs.pyansys.com/version/stable/examples/Sessions_and_Objects/fdtd_example1_lsf/fdtd_example1_lsf.html) | A build written as `add*()` then `set()` calls |
| [Basic FDTD - Python style](https://lumerical.docs.pyansys.com/version/stable/examples/Sessions_and_Objects/fdtd_example1_pythonic/fdtd_example1_pythonic.html) | The same build with keyword arguments and handles |
| [Photonic crystal bandstructure (FDTD)](https://lumerical.docs.pyansys.com/version/stable/examples/Single_Solver_Workflows/photonic_crystal_bandstructure/photonic_crystal_bandstructure.html) | Structure groups, object-library analysis groups, Bloch boundaries, built-in sweeps |
| [Metalens (FDTD)](https://lumerical.docs.pyansys.com/version/stable/examples/Multiple_Solver_Workflows/metalens_FDTD_with_projections/metalens_FDTD_with_projections.html) | RCWA unit-cell data feeding a full FDTD lens, symmetry, far-field projection |
| [Inverse design with lumopt2](https://lumerical.docs.pyansys.com/version/stable/user_guide/photonic_inverse_design_with_lumopt2.html) | Import and workflow entry point |
| [lumopt2: simple metalens](https://lumerical.docs.pyansys.com/version/stable/user_guide/lumopt2/getting_started_simple_metalens.html) | Smallest complete project |
| [lumopt2: L-bend](https://lumerical.docs.pyansys.com/version/stable/user_guide/lumopt2/getting_started_l_bend.html) | Closed-curve parametrization, ports, figure of merit, optimizer, callbacks |
| [lumopt2: optimization session](https://lumerical.docs.pyansys.com/version/stable/user_guide/lumopt2/optimization_session.html) | How project, base simulation, parametrization, figure of merit and callbacks fit together |
| [lumopt2 API reference](https://lumerical.docs.pyansys.com/version/stable/api/lumopt2/index.html) | Classes and functions |

When adapting the bandstructure example, read
[boundaries-symmetry.md](boundaries-symmetry.md) first and be explicit about
`kx/ky/kz`, their units and the period. When adapting the metalens example, read
[boundaries-symmetry.md](boundaries-symmetry.md) for symmetry validation and
[results.md](results.md) for the far-field commands and the shapes they return.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `ModuleNotFoundError: ansys.lumerical.core` | The interpreter in use is not the environment the package was installed into: `python -m pip show ansys-lumerical-core` with that interpreter. |
| Import warns `Lumerical installation not found` | Set `LUMERICAL_HOME` to the install root before the import, or call `InteropPaths.setLumericalInstallPath` ([running.md](running.md), section 1c). The default-folder scan looks on `C:` only. |
| `RuntimeError: A different 'lumapi' module is already loaded` | The bundled `lumapi.py` was imported first in this process. Use one entry point per process. |
| A session drives an unexpected Lumerical release | Discovery picked another installation. Print `session.version()` and set `LUMERICAL_HOME` explicitly. |
| `import ansys.lumerical.core.lumopt2` fails | The installation does not ship `lumopt2`, or a manual `sys.path` entry is in the way. |
| Anything else - commands, properties, results, hangs | Not specific to the package: [api-pitfalls.md](api-pitfalls.md) and the troubleshooting table in [running.md](running.md). |
