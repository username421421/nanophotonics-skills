# FDTDX Capabilities and Versioning

## Contents

- [Source-of-truth order](#source-of-truth-order)
- [Capability matrix](#capability-matrix)
- [Known limits and tutorial drift](#known-limits-and-tutorial-drift)
- [Version-mismatch policy](#version-mismatch-policy)

## Source-of-truth order

For executable behavior, trust the project's selected installed source and
version-matched tests/docs. Record interpreter, module path, package version,
source commit when available, and lock metadata. Resolve official upstream for
requested upgrades, latest-capability questions, or unresolved compatibility;
keep its target release/commit separate from the installed runtime. For a new
project without a runtime, select an official release before coding.

The bundled `doc/` folder is upstream `main` as of its last refresh;
`python scripts/fdtdx_docs.py manifest` prints the commit, the nearest tag and
the refresh date. Its API index, source, tests, examples, and tutorials describe
that commit, which can be newer or older than the installed package. The
"Bundled snapshot" section of `references/navigation.md` lists the contents and
the refresh command.

Runtimes differ in ways that change code:

| Runtime | `SimulationConfig` grid argument | `GradientConfig(method=...)` | Other |
| --- | --- | --- | --- |
| `v0.6.2` and earlier (PyPI) | `resolution=<metres>` | `reversible`, `checkpointed` | No `num_checkpoints_reversible` |
| `v0.6.3` (PyPI) | `grid=UniformGrid(spacing=...)` | `reversible`, `checkpointed` | Adds `num_checkpoints_reversible`, `recording_mode`, oriented poles |
| `main` after `v0.6.3` | `grid=...` | `reversible`, `checkpointed`, `adjoint` | Adds `adjoint_*` fields, `gds_layer_stack_from_gdsfactory` |
| A fork or a later commit | Inspect | Inspect; forks may add methods | Inspect |

The installed lookup (`fdtdx_docs.py api <Symbol> --source installed`) prints the real
fields of whichever row is running, so use it instead of this table when a runtime exists.

## Capability matrix

What the bundled snapshot supports:

| Area | Supported surface |
| --- | --- |
| Solver | Explicit 3D Yee-grid FDTD through `place_objects -> apply_params -> run_fdtd` |
| Grids | `UniformGrid`, `QuasiUniformGrid`, realized `RectilinearGrid`; CFL uses the smallest axis spacing |
| Materials | Isotropic, diagonal anisotropic, full tensor material properties, conductivity, per-axis dispersive poles subject to restrictions |
| Dispersion | `LorentzPole`, `DrudePole`, `DispersionModel`; per-axis or oriented (off-diagonal, `DispersionModel.rotated`) poles; spectral/coefficient helpers and source correction |
| Geometry | Simulation volume, uniform material objects, cylinders, spheres, extruded polygons, GDS layer stacks, parameterized `Device` objects |
| Placement | Relative/absolute positions, grid coordinates, same/relative sizes, face placement, extension to objects or domain boundaries |
| Boundaries | PML, Bloch, zero-vector periodic alias, PEC, PMC, and domain-reducing mirror symmetry |
| Sources | Uniform/Gaussian plane, guided mode plane, point dipole, temporal profiles, TFSF source region |
| Detectors | Field, energy, phasor (optional temporal apodization window), Poynting flux, closed-surface flux, mode overlap (solved, custom, and Gaussian reference modes), angular/cartesian/k-space field projection |
| Analysis | Energy/power/flux metrics, normalization, modes, S-parameters, plotting, videos, logging |
| Differentiation | `reversible` (full or segmented interface recording), `checkpointed`, and frequency-domain `adjoint` gradients; recorder modules and parameter transformations for inverse design |
| Scaling | JAX JIT, device sharding helpers, CPU/GPU/TPU/Metal backend selection |
| I/O | JSON setup serialization, STL export, uniform-grid VTI, rectilinear-grid VTR, array snapshots, GDS and gdsfactory layer-stack import helpers |
| Symmetry | PEC/PMC mirror reduction plus unfold helpers for fields, detectors, and modes |

Use `python scripts/fdtdx_docs.py api <symbol> --source snapshot` for indexed snapshot fields and docs. Use the project interpreter with `--source installed` for the actual runtime signature, fields with options and defaults, and requested member; add `--field-docs` for each field's source comment. Without `--source` the lookup reads the snapshot, and its first output line says which source answered.

## Known limits and tutorial drift

- The solver is 3D. “2D” means a thin periodic extrusion, not a separate true-2D solver. Use the validated pattern in `doc/tests/simulation/physics/test_mie_scattering.py`.
- The tutorial `doc/notebooks/quickstart/02_basic_materials.md` says dispersion is not implemented. The source has dispersive poles, with examples and tests.
- Several tutorial notebooks construct `SimulationConfig(resolution=...)`, the form of `v0.6.2` and earlier. From `v0.6.3` the constructor is `SimulationConfig(grid=UniformGrid(spacing=...), time=...)` and has no `resolution` field. Prefer the installed signature, then examples, tests, API index, and source.
- Dispersive media support only `GradientConfig(method="checkpointed")`. `reversible` (the default), `adjoint`, and `full_backward` raise for them.
- The `adjoint` method differentiates losses of phasor-detector states only, rejects dispersive media and complex (Bloch) fields, needs all sources pulsed or all CW, and gives zero material gradient outside its gradient regions, which must not overlap a PML or a source.
- Any `stopping_condition` raises once `config.gradient_config` is set. `calculate_sparam(s)` always install one and apply empty device parameters, so they are forward-only helpers for scenes without a parameterized `Device`.
- Per-axis and oriented dispersive poles are supported, also together with full material or conductivity tensors (fully anisotropic kernel). Oriented poles are rejected on nonuniform grids.
- Sub-pixel smoothing assumes locally isotropic permittivity at interface cells: next to an anisotropic material it warns and ignores the yy/zz and off-diagonal terms there.
- `SimulationConfig(backend="gpu")` (the default) becomes `"cpu"` without raising or logging when JAX has no GPU device.
- A static nonpositive permittivity is numerically unsafe; represent metals/negative epsilon with a stable dispersive model and validate its spectrum.
- `Material` stores forward relative tensors; inverse material arrays are created for the solver. Material/device index order is sorted by electromagnetic properties, not input-dictionary order.
- Device parameter transforms execute in the order supplied. On nonuniform grids, physical-unit design voxels are not implemented; use `partial_voxel_grid_shape` after auditing the realized mesh.
- `DiffractiveDetector` and stopping-condition subclasses exist internally but are not exported from the `fdtdx` root. Do not advertise or import them from `fdtdx` without checking the installed source.
- The bundled tests cover sharded array construction (the multi-host test skips on a single process) but no end-to-end real multi-GPU physics/scaling benchmark. Do not claim multi-GPU correctness or scaling without testing the target machine.
- Native Windows normally receives CPU-only official JAX wheels. Use Linux/WSL for official NVIDIA CUDA wheels.
- Some public examples are intentionally large or analysis-specific. Prefer tests as minimal validated patterns; use the examples as architecture.

## Version-mismatch policy

For changed FDTDX API behavior:

1. Identify the selected interpreter and dependency/source pins.
2. Run `fdtdx_doctor.py --project <project>` with that interpreter when environment evidence is missing or changed; it reports the module path, version, source commit, grid API, and gradient methods, and warns when the interpreter is not the project's `.venv`.
3. Inspect affected symbols with `fdtdx_docs.py api <symbol> --source installed`; this imports the package but does not solve. Its first line carries `module_path`, `version` with its source, and `source_commit`.
4. Compare with matching source/tests. Consult official upstream when the task requires a newer target or evidence is unresolved; never silently upgrade.
5. Label snapshot-specific examples. Missing installed imports/symbols are failures, not permission to fall back to the snapshot.
6. Record inspected versions/commits and reuse verified evidence for unchanged behavior. Documentation-only edits do not require a fresh backend check.
