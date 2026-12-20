# Live Sources

An index of the official Ansys Optics and PyAnsys pages worth fetching when the installation and the rest of this skill cannot answer a question. It holds links and what each page answers, nothing else.

## Contents

- [Read local first](#read-local-first)
- [How these URLs behave](#how-these-urls-behave)
- [Solver and normalization](#solver-and-normalization)
- [Mesh](#mesh)
- [Boundaries](#boundaries)
- [Sources and ports](#sources-and-ports)
- [Monitors and results](#monitors-and-results)
- [Materials](#materials)
- [Convergence and compute resources](#convergence-and-compute-resources)
- [Python API (bundled lumapi)](#python-api-bundled-lumapi)
- [PyLumerical](#pylumerical)
- [Scripting index, sweeps, inverse design](#scripting-index-sweeps-inverse-design)

## Read local first

For version-specific behavior the selected installation outranks a web page, which may describe another release: its command reference (`lum_docs.py show <command>`), its `lumapi.py`, and a live `session.getnamed("object")` or `session.getresult("object")`. [tooling.md](tooling.md) lists the lookup commands.

Fetch the relevant official page when that evidence is missing or insufficient, or when the user asks for live verification. This includes property names as well as physics, figures, and numerical conventions.

One real gap: `docs.json` has no entry for `setresource`, `addresource`, or `runsystemcheck`. Resource, GPU, and system-check questions need the online pages listed here.

## How these URLs behave

- Ansys reorganizes articles, so if a link 404s, search the exact page title on `optics.ansys.com` instead of guessing a new slug.
- The numeric article ID is the stable part of the URL and the trailing slug is cosmetic: `https://optics.ansys.com/hc/en-us/articles/360034382534-anything-at-all` redirects to `.../360034382534-FDTD-solver-Simulation-Object`. A 404 therefore means the ID itself is wrong or the article was deleted, not that the title drifted.
- `optics.ansys.com` returns HTTP 403 to a fetch with no browser `User-Agent` and 200 to the same URL with one. A 403 is a blocked client, not a dead link.
- The `link` field in `<install>/api/python/docs.json` points at `kb.lumerical.com`. That host redirects: `https://kb.lumerical.com/en/ref_scripts_addfdtd.html` lands on `https://optics.ansys.com/hc/en-us/articles/360034924173-addfdtd-Script-command`. Note `docs.json` links `addport` to `ref_scripts_addport2.html`, which correctly resolves to the FDTD port article, not the INTERCONNECT one.

## Solver and normalization

| Page | What it answers |
| --- | --- |
| [FDTD product reference manual](https://optics.ansys.com/hc/en-us/articles/360033154434-FDTD-product-reference-manual) | Master index of every FDTD article. Start here when the page you need is not in this table. |
| [FDTD solver - Simulation Object](https://optics.ansys.com/hc/en-us/articles/360034382534-FDTD-solver-Simulation-Object) | What each field on the FDTD object means: `mesh accuracy`, `mesh refinement`, `simulation time`, `auto shutoff min`, `dt stability factor`. |
| [Units and normalization conventions in Lumerical solvers](https://optics.ansys.com/hc/en-us/articles/360034397034-Units-and-normalization-conventions-in-Lumerical-solvers) | What units E, H, and power come back in, and what a source amplitude of 1 physically means. |
| [Understanding frequency domain CW normalization](https://optics.ansys.com/hc/en-us/articles/360034394234-Frequency-domain-normalization) | What monitor data is divided by by default, and when to switch the global monitor setting to no normalization. Read this before believing a transmission above 1. |

## Mesh

| Page | What it answers |
| --- | --- |
| [Understanding Mesh Refinement and Conformal Mesh in FDTD](https://optics.ansys.com/hc/en-us/articles/360034382594-Understanding-Mesh-Refinement-and-Conformal-Mesh-in-FDTD) | Why a conformal interface beats staircasing, and how the remaining error scales with cell size. |
| [Selecting the best mesh refinement option in the FDTD simulation object](https://optics.ansys.com/hc/en-us/articles/360034382614-Selecting-the-best-mesh-refinement-option-in-the-FDTD-simulation-object) | Which `mesh refinement` value is valid for metals, dispersive media, and inverse design, and which ones are unsafe there. |
| [Mesh override - Simulation Object](https://optics.ansys.com/hc/en-us/articles/360034901833-Mesh-override-Simulation-Object) | Precedence when several overrides overlap, and when `set equivalent index` is the right control instead of `override x mesh` plus `dx`. |
| [Understanding mesh order for overlapping objects](https://optics.ansys.com/hc/en-us/articles/360034915233-Mesh-Order) | Which material wins in cells where two structures overlap, and how `mesh order` interacts with the material-database default. |

## Boundaries

| Page | What it answers |
| --- | --- |
| [PML boundary conditions in FDTD and MODE](https://optics.ansys.com/hc/en-us/articles/360034382674-PML-boundary-conditions-in-FDTD-and-MODE) | Which `pml profile` and how many `pml layers` for evanescent fields, grazing incidence, or a diverging run. |
| [Symmetric and anti-symmetric BCs in FDTD and MODE](https://optics.ansys.com/hc/en-us/articles/360034382694-Symmetric-and-anti-symmetric-BCs-in-FDTD-and-MODE) | Which parity matches which source polarization, and how symmetry changes the power a monitor reports. |
| [Bloch boundary conditions in FDTD and MODE](https://optics.ansys.com/hc/en-us/articles/360034382714-Bloch-boundary-conditions-in-FDTD-and-MODE) | When an angled or bandstructure run needs Bloch rather than periodic, and why the fields become complex. |
| [Periodic boundary conditions in FDTD and MODE](https://optics.ansys.com/hc/en-us/articles/360034382734-Periodic-boundary-conditions-in-FDTD-and-MODE) | Unit-cell requirements, and the rules for pairing periodic axes with PML on the remaining axes. |

## Sources and ports

| Page | What it answers |
| --- | --- |
| [Plane wave and beam source - Simulation object](https://optics.ansys.com/hc/en-us/articles/360034382854-Plane-wave-and-beam-source-Simulation-object) | Bloch/periodic versus BFAST plane-wave types, Gaussian versus thin-lens beam definitions, and the edge effects of a finite plane-wave source. |
| [Understanding injection angles in broadband simulations](https://optics.ansys.com/hc/en-us/articles/360034382894-Understanding-injection-angles-in-broadband-simulations) | Why one angled plane wave is exact at only a single frequency, and what BFAST changes about that. |
| [Tips and best practices when using the FDTD TFSF source](https://optics.ansys.com/hc/en-us/articles/360034382934-Tips-and-best-practices-when-using-the-FDTD-TFSF-source) | Where to place the TFSF box relative to the scatterer, why that box wants a uniform mesh, and how scattering and absorption cross sections are normalized. |
| [Dipole source - Simulation object](https://optics.ansys.com/hc/en-us/articles/360034382794-Dipole-source-Simulation-object) | Dipole orientation conventions, what `record local field` is for, and how `dipolepower` feeds a Purcell factor. |
| [Mode source - Simulation object](https://optics.ansys.com/hc/en-us/articles/360034902153-Mode-source-Simulation-object) | How `mode selection` picks a mode, the bandwidth limit of a single stored profile, and what `frequency dependent profile` costs. |
| [Ports (FDTD) - Simulation Object](https://optics.ansys.com/hc/en-us/articles/360034382554-Ports-FDTD-Simulation-Object) | How the port group works, what `source port` does to the rest of the ports, and which results a port exposes for S-parameter extraction. |

## Monitors and results

| Page | What it answers |
| --- | --- |
| [Frequency-domain monitor - Simulation object](https://optics.ansys.com/hc/en-us/articles/360034902393-Frequency-domain-monitor-Simulation-object) | Which components the monitor stores, the memory cost of enabling `output Hx`/`output Hy`/`output Hz`, and what `spatial interpolation` does to the returned grid. |
| [Mode expansion monitor - Simulation object](https://optics.ansys.com/hc/en-us/articles/360034902413-Mode-expansion-monitor-Simulation-object) | Forward versus backward expansion amplitudes, and how they become S parameters. |
| [Tips for accurately measuring reflection in an FDTD simulation](https://optics.ansys.com/hc/en-us/articles/360034915753-Tips-for-accurately-measuring-reflection-in-an-FDTD-simulation) | Where to put the reflection monitor relative to the source, and which reference normalization makes R correct. |
| [Far field projections in FDTD overview](https://optics.ansys.com/hc/en-us/articles/360034914713-Far-field-projections-in-FDTD-overview) | What the near-field monitor surface must enclose, why the projection region has to be homogeneous, and which `farfield*` command matches which geometry. |

## Materials

| Page | What it answers |
| --- | --- |
| [Using the Material Explorer to view and adjust optical material models](https://optics.ansys.com/hc/en-us/articles/360034915033-Material-Explorer) | How to plot the fitted permittivity against the sampled source data over your actual band before trusting a built-in material. |
| [Tips for improving the quality of optical material fits](https://optics.ansys.com/hc/en-us/articles/360034915053-Modifying-the-Material-Fits) | Which fit controls to change when a multi-coefficient fit is bad, and what RMS fit error is acceptable. A bad fit is a common cause of nonphysical absorption. |

## Convergence and compute resources

| Page | What it answers |
| --- | --- |
| [Convergence testing process for FDTD simulations](https://optics.ansys.com/hc/en-us/articles/360034915833-Convergence-testing-process-for-FDTD-simulations) | The order to converge things in (PML distance, PML layers, mesh, material fit) and the error each one contributes. |
| [Getting started with running FDTD on GPU](https://optics.ansys.com/hc/en-us/articles/17518942465811-Getting-started-with-running-FDTD-on-GPU) | Which sources, monitors, materials, and boundaries the GPU solver does not support, plus its hardware and licensing requirements. |
| [Resource configuration elements and controls](https://optics.ansys.com/hc/en-us/articles/360058790674-Resource-configuration-elements-and-controls) | What each `setresource` field means for CPU, GPU, and job-manager runs. `setresource` has no entry in local `docs.json`, so this is the only reference for it. |

## Python API (bundled lumapi)

| Page | What it answers |
| --- | --- |
| [Python API overview](https://optics.ansys.com/hc/en-us/articles/360037824513-Python-API-overview) | Entry page for the bundled API: what it is and where the other Python API articles are. |
| [Installation and Getting Started - Python API](https://optics.ansys.com/hc/en-us/articles/39744901602707-Installation-and-Getting-Started-Python-API) | Supported Python versions and how the application's API is made importable. |
| [Session Management - Python API](https://optics.ansys.com/hc/en-us/articles/360041873053-Session-Management-Python-API) | Session constructors, hidden and remote sessions, startup arguments, closing. |
| [Passing Data - Python API](https://optics.ansys.com/hc/en-us/articles/360041401434-Passing-Data-Python-API) | `putv`/`getv` type mapping between Python and the script workspace. |
| [Lumerical Python API Reference](https://optics.ansys.com/hc/en-us/articles/38660003331859-Lumerical-Python-API-Reference) | Class and method reference for the API. |
| [Script Commands as Methods - Python API](https://optics.ansys.com/hc/en-us/articles/360041579954-Script-Commands-as-Methods-Python-API) | Which script commands become session methods, and when a command takes positional arguments rather than keywords. |
| [Working with Simulation Objects - Python API](https://optics.ansys.com/hc/en-us/articles/39744946400659-Working-with-Simulation-Objects-Python-API) | Why ordered property application matters (`OrderedDict`, not `dict`), how object handles behave, and what duplicate object names do. |
| [Accessing Simulation Results - Python API](https://optics.ansys.com/hc/en-us/articles/39744236202771-Accessing-Simulation-Results-Python-API) | `getresult` versus `getdata`, and the dataset dictionary layout including the `Lumerical_dataset` metadata key. |

## PyLumerical

| Page | What it answers |
| --- | --- |
| [Installation and getting started - PyLumerical](https://lumerical.docs.pyansys.com/version/stable/getting_started/index.html) | Installing `ansys-lumerical-core`, and pointing autodiscovery at a specific install with `LUMERICAL_HOME`. |
| [Interface classes - PyLumerical](https://lumerical.docs.pyansys.com/version/stable/api/interface_class.html) | The `ansys.lumerical.core` class surface, for checking whether a `lumapi` call exists under the PyAnsys package. |

## Scripting index, sweeps, inverse design

| Page | What it answers |
| --- | --- |
| [Lumerical scripting language - Alphabetical list](https://optics.ansys.com/hc/en-us/articles/360034923553-Lumerical-scripting-language-Alphabetical-list) | Canonical spelling and deprecation status of a command that `lum_docs.py find` does not return - including the commands missing from `docs.json`. |
| [S-parameter matrix sweep utility](https://optics.ansys.com/hc/en-us/articles/360034403214-S-parameter-matrix-sweep) | What `addsweep(3)` generates, which port entries it expects, and the column layout of the INTERCONNECT `.dat` file `exportsweep` writes. |
| [Inverse Design Optimization - List of Examples](https://optics.ansys.com/hc/en-us/articles/360043165294-Inverse-Design-Optimization-List-of-Examples) | Which official adjoint / `lumopt` examples exist and which solver each one uses. |
