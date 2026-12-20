---
name: meep
description: Build, debug, and validate Meep/PyMeep simulations and adjoint workflows when the user selects Meep or project imports such as `import meep as mp` identify it. Checks the installed Meep version and API against a bundled snapshot of the upstream manual, package sources and example scripts. Generic FDTD requests alone do not select Meep.
---

# Meep

Prefer Python (`import meep as mp`) unless another interface is requested.
Preserve the project's interpreter, environment, and structure.

The installed Meep is the authority. `doc/` is a snapshot of upstream Meep
(manual pages, tutorials, package sources, example scripts, release notes) at
the commit that `python scripts/meep_docs.py snapshot` reports; it can be newer
or older than the installed package. Record interpreter, module path, and
`mp.__version__`, check version-sensitive calls against the installed signature
(`inspect.signature`, `help`), and say so when installed and snapshot differ.
`python scripts/meep_docs.py news --since <installed version>` lists what
upstream changed after that release. Never upgrade silently. Refresh the
snapshot only when asked: `python scripts/refresh_snapshot.py` (needs git and
network; nothing else in this skill uses the network).

## Find only what the task needs

Paths below are relative to this skill. Start with the affected symbol or one
matching reference; expand only if unresolved. Do not load whole manuals, all
routing files, or global example inventories.

```text
python scripts/meep_docs.py symbol "<Class.method or function>"
python scripts/meep_docs.py search "<regex>" --max-results 8
python scripts/meep_docs.py section Python_User_Interface.md "<heading>" --max-lines 100
python scripts/meep_docs.py compose <relative-page> --title "<section>" --lang py --max-lines 100
python scripts/meep_docs.py code <example-or-module> --max-lines 120
```

`symbol` prints the reference-page entry plus the signature found in the bundled
sources, because the page can trail the code; a name with no page entry (all of
`meep.adjoint`, some newer functions) is printed from the sources. `search`
covers the pages; add `--in code` or `--in all` for the Python files. Use full
relative page paths if names are ambiguous; a repeated heading needs
`--occurrence N` (the error lists the candidates). Cut output ends with a
`... truncated` notice naming the `--offset` continuation command. A truncated
result is a locator, not a complete API contract: retrieve the rest before
implementing unresolved arguments or return semantics. Figures are not bundled;
image links in the pages do not resolve.

| Need | Read the relevant section |
| --- | --- |
| Constructor/method/step function | `symbol <name>`, or `doc/docs/Python_User_Interface.md` |
| `meep.adjoint` classes, objectives, filters | `symbol <name>` (from `doc/python/adjoint/`) |
| New setup, flux normalization, modes, far field, adjoint, convergence | `references/workflows.md` |
| A complete official example | `references/examples.md`, then the selected tutorial section or script |
| Installation, materials, cylindrical/symmetry, Harminv, MPI or other topic | Matching row in `references/navigation.md` |
| Divergence or suspicious results | `references/troubleshooting.md` |

## Implement correctly

For a new setup: define units, cell, geometry/materials, sources, PML, resolution,
then `mp.Simulation`; add monitors and stopping logic before execution. Audit
changed calls against the installed runtime, not a tutorial from another version.

- Meep frequency is `f`, not angular frequency `2*pi*f`; state length units.
- `sim.run` accepts step-function callables, not arbitrary loop bodies. Factories
  such as `mp.at_every(...)` return callables; do not execute a callback prematurely.
- Prefer pulsed sources for spectra/LDOS/near-to-far; for a single steady frequency,
  consider the frequency-domain solver or smoothly turned-on CW with sufficient runtime.
- PML lies inside the cell: keep monitors out. Plane-wave sources extending into
  PML need `is_integrated=True`. Symmetry must hold for geometry and excitation.
- Match normalization/scattering source and monitor geometry; the scattering run
  is a second `mp.Simulation` that contains the structure (`reset_meep()` adds none).
  Inspect flux signs and reject weak incident bins before ratios or S-parameters.
- Set a decay probe that samples the relevant field, plus a maximum simulation
  time or launcher timeout. Record stop reason; a ceiling hit is unconverged.

## Validate within scope

Follow the workspace's rules on what may be run before solves, normalization,
optimization, or convergence sweeps. Documentation/logging/path edits need no new
simulation. Before scientific claims, establish or reuse applicable resolution,
runtime/decay, PML, and symmetry evidence for the named metric and tolerance.
Budget refinements; doubling resolution is optional. Report units, boundaries,
normalization, checks performed/reused/pending, and limitations. A plausible plot
is not convergence.
