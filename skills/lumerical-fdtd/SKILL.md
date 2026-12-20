---
name: lumerical-fdtd
description: Build, debug, and review Ansys Lumerical FDTD projects and automation - .fsp projects, .lsf scripts, lumapi, lumopt, or PyLumerical code. Use for solver setup, API errors, running, sweeps, and result or far-field extraction. Session and command-lookup guidance also applies to Lumerical MODE (.lms); property data, linter, and physics references are FDTD-only. Not for generic FDTD requests that do not name Lumerical, or for other Ansys products.
---

# Lumerical FDTD

The installed Lumerical is the authority on API behavior. Command syntax,
property names, defaults and messages differ between releases, so the helpers
here read them from the installation in use: the one selected, else the newest
one found. An existing project keeps its installation, interpreter, API entry
point, materials and saved settings unless the user asks for a change.

## Choose the relevant evidence

Read the reference section or run the query needed for the affected behavior.
Reuse the project's own code and validation where they apply; documentation,
path, or logging edits do not require a new simulation or a full physics audit.

- **Command syntax:** `scripts/lum_docs.py show <command> --max-lines 0` reads the
  installed command reference without a session; `--install "<install root>"`
  selects an installation. For Python wrapper behavior, read that installation's
  `lumapi.py`.
- **Property and material names:** `lum_docs.py props <addcommand>` and
  `lum_docs.py materials --grep <name>` read the name lists in
  `references/generated/`. Those were generated from the build named in the
  files, not from a live session. The helpers and the linter say when the
  installation in use is a different build; `scripts/lum_introspect.py`
  regenerates the lists and opens a session to do it. Project materials and
  runtime properties may differ. The name lists, linter, examples, and physics
  references cover FDTD only; for MODE (`lumapi.MODE`, `.lms`) use the session,
  data-transfer, and command-syntax guidance and take property names from a live
  session or a generated list.
- **Unresolved runtime behavior:** ask the application. `session.getnamed("object")`
  lists properties; `session.getresult("object")` lists result names, some of
  which may be dataset members rather than fetchable results. Use a session that
  is already open for the task, or open a temporary one under the rule below, and
  close every session you opened.
- **Missing evidence:** consult [live-sources.md](references/live-sources.md) and
  the matching official documentation, including when live verification is
  requested. Absence from `docs.json` or a name list does not establish runtime
  absence.

Paths and commands are relative to this skill. See
[tooling.md](references/tooling.md) for install selection, what the name lists
cover, and which commands open sessions or retrieve arrays.

## Route by the task

| Need | Read or use |
| --- | --- |
| Measurement recipe or nearest worked example | Relevant section of [how-to.md](references/how-to.md); `lum_example.py search "<workload>"` queries the installed catalog offline |
| New builder | Adapt the project's own builder or the [waveguide](examples/waveguide_transmission.py), [periodic grating](examples/periodic_grating.py), or [dipole](examples/dipole_farfield.py) example; keep build/run/export separable |
| Constructor errors, inactive properties, duplicate names | [api-pitfalls.md](references/api-pitfalls.md) |
| Bundled `lumapi.py` or PyLumerical, import, sessions, license, GPU, engine launch, termination status | Relevant heading of [running.md](references/running.md) |
| `ansys.lumerical.core` object handles, `lumopt2` | Relevant heading of [pylumerical.md](references/pylumerical.md) |
| Geometry, groups, materials, overlap order | [geometry-materials.md](references/geometry-materials.md) |
| Solver region, units, spectrum, background | [fdtd-setup.md](references/fdtd-setup.md) |
| Mesh or curved interfaces | [mesh.md](references/mesh.md) |
| PML, periodic/Bloch, symmetry, unfolding | [boundaries-symmetry.md](references/boundaries-symmetry.md) |
| Source placement, polarization, modes, TFSF, ports | [sources.md](references/sources.md) |
| Monitor placement, components, sampling, apodization | [monitors-results.md](references/monitors-results.md) |
| `putv`/`getv` data transfer, dataset axes, normalization, S parameters, far field; directivity versus collection or extraction efficiency | Relevant heading of [results.md](references/results.md) |
| Sweeps, resumption, optimization, adjoint | Relevant heading of [sweeps-optimization.md](references/sweeps-optimization.md) |
| Scientific acceptance or requested convergence study | Applicable checks in [convergence-checklist.md](references/convergence-checklist.md) |

## Implement within the requested scope

For changed solver behavior, verify affected properties, gating order, source and
boundary compatibility, and result definitions. Use exact property strings and
ordered application where dependencies matter. `lint_lumerical.py` can catch
literal-name mistakes without executing a builder; its name lists and static
analysis are not a complete API or physics validator.

Preserve results before `switchtolayout()`, which discards them. For extraction,
reuse known dataset keys and axes; enumerate names when uncertain and retrieve
only necessary datasets. `inspect_results.py` lists object and result names from
a saved project; reporting shapes means fetching arrays, so select only what is
needed and assess the cost first ([tooling.md](references/tooling.md)).

Ask before anything that runs a solver or holds a license seat: a solve, restart,
sweep, optimization, far-field or directivity export, an expensive extraction, or
any helper or program that opens a Lumerical session. Prepare everything that
needs no session first, then state the concrete configuration - project, mesh,
run time, resources, outputs, what would be overwritten - and wait for a yes. A
request to run something covers that run as described; example settings and
diagnostic recipes do not authorize changed mesh, runtime, resource,
normalization, output, or overwrite settings. Stricter rules set by the project
or its owner take precedence.

Validate the affected behavior with the smallest relevant check. A new model may
need a diagnostic solve or convergence study, subject to the rule above; neither
is a compulsory step for every edit. Report the result, decisive evidence, and
relevant performed/reused/pending checks. Successful termination alone does not
establish convergence, and missing convergence evidence remains pending.
