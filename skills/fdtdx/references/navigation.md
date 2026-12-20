# FDTDX Task Navigation

## Contents

- [Bundled snapshot](#bundled-snapshot)
- [Fast local lookup](#fast-local-lookup)
- [Task-to-source map](#task-to-source-map)
- [Public API categories](#public-api-categories)
- [Choosing examples versus tests](#choosing-examples-versus-tests)

## Bundled snapshot

`doc/` is a copy of upstream FDTDX taken from its newest `main` commit at the last refresh. `python scripts/fdtdx_docs.py manifest` prints the commit, its `git describe` string and the file counts from `doc/snapshot-manifest.json`. The installed FDTDX of a project can be older, newer or a fork: the snapshot is for reading, the installed package decides what runs.

| Path | Contents |
| --- | --- |
| `doc/package-src/fdtdx/` | Package source |
| `doc/examples/` | Official example scripts |
| `doc/tests/` | Upstream tests: complete, validated setups and per-object usage. They are reading material and are not run here |
| `doc/notebooks/` | Tutorial notebooks as Markdown: prose, code cells and short printed outputs, no figures |
| `doc/sphinx/` | Documentation pages: overview, FAQ, contributing, API name lists |
| `doc/api-index.json` | Every public export with signature, docstring, fields and members; read it with `fdtdx_docs.py api` |
| `doc/pyproject.toml`, `doc/README.md` | Upstream dependency ranges and overview |
| `doc/snapshot-manifest.json` | Repositories, requested refs, resolved commits and file counts, written by the refresh |

Everything except the notebooks comes from one commit of the FDTDX repository. The notebooks come from the separate `fdtdx-notebooks` repository and can lag the package: several still construct `SimulationConfig(resolution=...)`, which the bundled source replaced with `grid=UniformGrid(spacing=...)` (see [capabilities-and-versioning.md](capabilities-and-versioning.md#known-limits-and-tutorial-drift)).

Refresh the snapshot with one command from the skill folder:

```bash
python scripts/refresh_snapshot.py
```

It needs Python 3.11 or newer, `git`, network access, and `uv` (it builds a throwaway CPU-only environment for the API index) or `--api-python <interpreter with the FDTDX dependencies>`. `--commit` takes a branch, tag or commit; the default is `main`. The new snapshot is built beside `doc/` and swapped in only when complete, so a failed run changes nothing. No simulation runs.

After a refresh run `python -m unittest discover -s tests` in the skill folder. `tests/test_reference_consistency.py` compares these references with the new snapshot and fails on a cited file that moved, an API name that left the public exports, a gradient method the references do not describe, or a tutorial-drift note that no longer applies. Update the reference text it names.

## Fast local lookup

Choose one task row; read the second source only if the first leaves a gap. Rows lead with source, tests and examples. Read a notebook for prose after the code route: some notebooks lag the package (see [capabilities-and-versioning.md](capabilities-and-versioning.md)).

Run commands from the skill root. Without `--source installed`, `api` reads the snapshot index. For the signatures a project will actually run, use the project interpreter and add `--source installed`; a failed import or missing symbol there never falls back to the snapshot:

```text
python scripts/fdtdx_docs.py manifest
python scripts/fdtdx_docs.py search "apply_params" --kind source,tests --max-results 8
python scripts/fdtdx_docs.py search "BlochBoundary|bloch_vector" --max-results 40
python scripts/fdtdx_docs.py search "place_objects(" --literal --max-results 40
python scripts/fdtdx_docs.py section doc/package-src/fdtdx/utils/sparams.py calculate_sparam --max-lines 60
python scripts/fdtdx_docs.py api SimulationConfig
python scripts/fdtdx_docs.py api GradientConfig --field-docs
python scripts/fdtdx_docs.py api SimulationObject --member place_relative_to
python scripts/fdtdx_docs.py toc doc/notebooks/quickstart/04_basic_simulation.md
python scripts/fdtdx_docs.py compose doc/notebooks/quickstart/01_jax_introduction.md --title "Working with TreeClass Instances"
python scripts/fdtdx_docs.py examples
```

`compose` prints a section's code cells as one script. Notebook code is reading material, not a template: check every constructor in it with `api <Name> --source installed` before running it.

`search` ranks the definition of a named symbol first, then source, tests, examples, docs and notebooks. `--kind` takes `all` or a comma-separated subset of `source,tests,examples,docs,notebooks`. A truncated `search`, `section`, `toc` or docstring ends with a line that gives the total and the flag that continues it (`--max-results 0`, `--offset N`, `--max-lines 0`). `section` accepts a bare class or function name for Python files and `--occurrence N` for a repeated heading.

Use `rg` directly for cross-file audits:

```text
rg -n "SimulationConfig|UniformGrid|place_objects|apply_params|run_fdtd" doc/examples doc/tests
rg -n "LorentzPole|DrudePole|DispersionModel|orientation" doc/package-src doc/tests doc/examples
rg -n "ModeOverlapDetector|calculate_sparam|PortSpec" doc/package-src doc/tests
```

## Task-to-source map

| Task | Open first | Then inspect |
| --- | --- | --- |
| Install/backend diagnosis | `references/jax-performance.md` | `scripts/fdtdx_doctor.py`, `doc/pyproject.toml` |
| JAX/TreeClass fundamentals | `references/jax-performance.md` | `doc/package-src/fdtdx/core/jax/pytrees.py`; `doc/notebooks/quickstart/01_jax_introduction.md` for prose |
| Minimal simulation | `references/workflows.md` | `doc/tests/simulation/physics/test_plane_wave.py` |
| Materials and objects | `doc/package-src/fdtdx/materials.py`, `doc/tests/unit/test_materials.py` | `doc/examples/simulate_gaussian_source.py`; `doc/notebooks/quickstart/02_basic_materials.md` for prose |
| Object placement and sizing | `doc/tests/integration/placement/test_constraint_placement.py` | `doc/package-src/fdtdx/objects/object.py`; `doc/notebooks/quickstart/03_object_placement_guide.md` for prose |
| Uniform/Gaussian source | `doc/tests/simulation/physics/sources/test_plane_source.py` | `test_gaussian_source.py`, `test_temporal_profiles.py` |
| Mode source/detector | `doc/tests/simulation/physics/sources/test_mode_source.py`, `doc/tests/simulation/physics/test_sparams.py` | `doc/package-src/fdtdx/objects/sources/mode.py`, `doc/package-src/fdtdx/objects/detectors/mode.py`; `doc/notebooks/components/02_mode_source_detector.md` for prose |
| Dipole/TFSF sources | `doc/tests/simulation/physics/sources/test_dipole_radiation.py` | `test_tfsf_region.py`, `test_tfsf_grid_normalization.py` |
| PML/periodic/Bloch/PEC/PMC | `doc/tests/simulation/physics/boundaries/` | `doc/package-src/fdtdx/objects/boundaries/` |
| Mirror symmetry/reduction | `doc/tests/simulation/physics/boundaries/test_simulation_symmetry.py` | `doc/tests/integration/fdtd/test_symmetry_reduction.py` |
| Nonuniform grid | `doc/tests/simulation/physics/test_nonuniform_grid.py` | `doc/tests/unit/core/test_grid.py` |
| Quasi-2D simulation | `doc/tests/simulation/physics/test_mie_scattering.py` | `doc/notebooks/advanced/01_2d_simulation.md` for prose |
| Phasors/steady state | `doc/tests/simulation/physics/test_phasor_poynting_flux.py` | `doc/tests/unit/objects/detectors/test_phasor.py` |
| Flux, energy, normalization | `doc/tests/simulation/physics/test_fresnel.py` | `doc/tests/unit/objects/detectors/` |
| Modes/S-parameters | `doc/tests/simulation/physics/test_sparams.py` | `doc/package-src/fdtdx/utils/sparams.py` |
| Field projection/far field | `doc/tests/unit/objects/detectors/test_field_projection.py` | `doc/package-src/fdtdx/objects/detectors/field_projection.py` |
| Dispersion | `doc/examples/dispersive_gaussian_pulse.py` | `hyperbolic_dispersive_slab.py`, `hyperbolic_asymmetric_refraction.py` (oriented poles), `doc/package-src/fdtdx/dispersion.py`, dispersion tests |
| Anisotropy | `doc/examples/simulate_gaussian_source_anisotropic.py` | `simulate_gaussian_source_fully_anisotropic.py`, `test_birefringence.py` |
| Bloch band structure | `doc/examples/bloch_band_structure.py` | `test_bloch_oblique.py`, `test_bloch_zero_vector.py` |
| Inverse design/gradients | `doc/examples/optimize_ceviche_corner.py`, `references/jax-performance.md` | `doc/package-src/fdtdx/config.py` (`GradientConfig`), `doc/tests/simulation/fdtd/test_fdtd.py`, `test_time_reversal.py`, `test_adjoint_gradient.py`, `doc/package-src/fdtdx/fdtd/adjoint.py`, Device tests |
| Stopping conditions | `doc/tests/unit/fdtd/test_stop_conditions.py` | `doc/tests/integration/fdtd/test_stop_conditions.py` |
| GDS | `doc/package-src/fdtdx/objects/static_material/gds_layer_stack.py` | GDS layer-stack tests; `gds_layer_stack_from_gdsfactory` for gdsfactory components |
| JSON/STL/VTK | `doc/tests/integration/conversion/` | `doc/package-src/fdtdx/conversion/` |
| Plotting/video/logging | The example scripts | `doc/package-src/fdtdx/utils/`, detector plotting tests |
| Multi-device/sharding | `doc/tests/unit/core/jax/test_sharding.py` | `references/jax-performance.md` |
| Contributing/internal changes | `doc/sphinx/05_contributing.rst` | Source and tests |

## Public API categories

- Lifecycle/config: `SimulationConfig`, `GradientConfig`, grids, containers, `place_objects`, `apply_params`, `run_fdtd`, `full_backward`.
- Materials/dispersion: `Material`, pole classes, `DispersionModel`, coefficient/spectrum helpers.
- Geometry/placement: `SimulationObject`, constraints, volume, primitives, polygons, GDS helpers.
- Boundaries/symmetry: `BoundaryConfig`, PML/Bloch/Periodic/PEC/PMC, unfold helpers.
- Sources/profiles: plane, Gaussian, mode, dipole, TFSF, `WaveCharacter`, temporal profiles, `OnOffSwitch`.
- Detectors/metrics: field, energy, phasor (optional `apodization` window: `TukeyWindow`, `GaussianWindow`), flux, mode overlap (`ModeOverlapDetector`, `CustomModeOverlapDetector`, `GaussianModeOverlapDetector`), field projections, normalization functions.
- Inverse design: `Device`, transformations, projections, smoothing, discretization, symmetry and morphology modules.
- I/O/utilities: JSON/STL/VTI/VTR, plotting, logger, S-parameters, PML extension.

Use the API query script instead of relying on this category list for arguments. `doc/sphinx/07_api.rst` lists every documented name by category.

## Choosing examples versus tests

- Start from a test when correctness and a minimal setup matter.
- Start from an example when the task needs a complete application architecture, visualization, optimization loop, or analysis pipeline.
- Preserve the physical validation from the test when adapting an example.
- Do not copy private attributes or internal functions from `width_sweep_analysis.py` without auditing the source; its manual mode analysis is not the preferred public S-parameter workflow.
- Do not use notebook constructors without checking the installed signature (`api --source installed`); the API index describes only the snapshot.
- Three bundled dispersion examples pass one PRNG key to placement, parameter application, and the run; split the key when adapting them.
