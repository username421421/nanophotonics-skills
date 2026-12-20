# FDTDX Troubleshooting

## Contents

- [Import or backend failures](#import-or-backend-failures)
- [Placement failures](#placement-failures)
- [Divergence or nonfinite fields](#divergence-or-nonfinite-fields)
- [Zero or wrong detector results](#zero-or-wrong-detector-results)
- [Mode and S-parameter problems](#mode-and-s-parameter-problems)
- [Dispersion failures](#dispersion-failures)
- [JIT, memory, and sharding failures](#jit-memory-and-sharding-failures)
- [Gradient-mode failures](#gradient-mode-failures)
- [Serialization and export failures](#serialization-and-export-failures)

## Import or backend failures

1. Run `python scripts/fdtdx_doctor.py --project <project>` with the project's interpreter; for a GPU job add `--require-backend gpu` (exit code 2 when JAX would use another backend).
2. Confirm the active interpreter/venv and editable project path; the doctor warns when it is not the project's `.venv`.
3. Read the doctor's `Supported Python` line: it compares the interpreter with the range the FDTDX package declares.
4. Inspect `jax.devices()` before setting `backend="gpu"` or `"tpu"`. In the snapshot a missing device silently turns `config.backend` into `"cpu"`, so a slow "GPU" run can be a CPU run.
5. On native Windows, expect CPU unless using an unofficial stack; use WSL/Linux for official CUDA JAX.
6. If Tidy3D configuration initialization blocks in a restricted environment, set `TIDY3D_BASE_DIR` to a writable directory for that process.

## Placement failures

Search the exact exception in `doc/tests/integration/placement/` and inspect the `SimulationObject` member through the API script.

Common causes:

- A `None` size expanded to the domain but another constraint tries to reposition/resize it.
- Conflicting position, size, extension, grid-coordinate, or real-coordinate constraints.
- Duplicate object names.
- An extension target/direction is inconsistent or unresolved.
- Grid and real sizes round to incompatible cells.
- Symmetry requires an even cell count on each reduced axis.

Call `plot_setup` and inspect placed slices immediately after `place_objects`.

## Divergence or nonfinite fields

- Reduce the Courant factor and verify the realized grid's minimum spacing.
- Refine under-resolved geometry/material wavelengths.
- Check material tensor positive-definiteness where required.
- Replace static negative epsilon with Drude/Lorentz dispersion.
- Check dispersive stability (`omega_0 * dt < 2` on every coupled axis) against source/tests.
- Increase PML thickness/distance and ensure incompatible structures do not enter PML.
- Test a vacuum/background-only scene and one source at a time.

## Zero or wrong detector results

- Confirm the detector switch is on after fields arrive and covers enough periods/ringdown.
- Check source polarization, propagation axis/direction, detector normal, and requested components.
- Verify the detector is outside PML and not on a field node.
- Inspect detector state keys and shapes; do not assume component order.
- Use whole-period steady-state windows for phasors.
- Check `reduce_volume`, `aggregate`, and `as_slices` semantics.
- Assert finite and nonzero reference signals before normalization.

## Mode and S-parameter problems

- Verify source/detector cross section, material extension, mode index, polarization filter, and propagation direction.
- Extend waveguide material into PML where the validated S-parameter workflow requires it.
- Use a pulsed `ModePlaneSource`, source-normalization `ModeOverlapDetector`, output overlaps, and the public `calculate_sparam(s)` helpers.
- `KeyError` on a device name inside `calculate_sparam`: the helper applies empty parameters, so it cannot drive a scene with a parameterized `Device`. Use the explicit overlap in `references/workflows.md`.
- `NotImplementedError: Custom stopping conditions are not yet compatible with gradient computation`: the helpers always install a stopping condition. Clear `config.gradient_config` for evaluation, or use the explicit overlap for a differentiable objective.
- `Need to call apply on the mode-overlap detector before calling compute_overlap`: take the detector from the `objects` returned by `apply_params`.
- Keep `(detector_name, source_name)` result keys explicit.
- Move mode planes away from discontinuities and confirm the computed mode profile.
- Do not use the manual/private mode-analysis path from `width_sweep_analysis.py` as the default API.

## Dispersion failures

- Validate the intended epsilon spectrum with `compute_eps_spectrum_from_coefficients` before simulation.
- Use `eps_inf >= 1` unless source/tests explicitly justify another value.
- Enforce time-step stability restrictions from `doc/package-src/fdtdx/dispersion.py` and dispersion tests.
- Oriented poles (`orientation=`, `DispersionModel.rotated`) are rejected on nonuniform grids and move the whole simulation to the fully anisotropic kernel.
- `CCPRPole` is not in any release; an `ImportError` or `AttributeError` for it means code written against a development commit from before `v0.6.3`.
- Compare to a nondispersive/vacuum reference and analytic propagation/attenuation.

## JIT, memory, and sharding failures

- `TypeError: fdtdx.place_objects is a setup function and cannot be called inside jax.jit()`: move placement out of the traced function.
- Recompile after any static structure/shape/dtype/boundary change.
- Do not mutate Python state or perform plotting/file I/O inside JIT.
- Do not reuse donated buffers.
- Ensure PRNG keys and arrays live on devices compatible with the configured backend/sharding.
- Ensure the sharded dimension is divisible by device count.
- Reduce detector recording, domain size, dtype, gradient checkpoints, or design complexity before changing physics.

## Gradient-mode failures

Read the installed options first: `python scripts/fdtdx_docs.py api GradientConfig --source installed --field-docs`. The messages below are the snapshot's.

- `Need Recorder in gradient config`: `method` defaults to `"reversible"`; pass a `Recorder` or choose another method.
- `Need Checkpoint Number in gradient config`: `method="checkpointed"` needs `num_checkpoints`.
- `Unknown gradient computation method`: the installed runtime does not have that method (for example `adjoint` on `v0.6.3` or earlier, or a method that exists only in a fork).
- `Dispersive time-reversible gradient computation under active development`: a dispersive scene met `reversible` or `full_backward`. Use `method="checkpointed"`.
- `The adjoint gradient method does not support dispersive materials yet` / `complex fields (Bloch boundaries)`: use `checkpointed` or `reversible`.
- `has no PhasorDetector`, `whose recording is not a linear DFT of the fields`, or `depends on the fields at the end of the simulation`: the `adjoint` loss must be built from phasor-detector states only.
- `The gradient region ... overlaps the PML` or `overlaps the source`: move the device, or name other objects in `adjoint_gradient_objects`.
- `depends on traced values. Close over the objects`: under `adjoint`, do not pass `objects` as a JIT argument.
- `recording_mode='segmented' requires ...`: it needs `method="reversible"`, `num_checkpoints_reversible >= 1` or `"auto"`, and a recorder without time-step filters.

## Serialization and export failures

- JSON embeds an FDTDX version; treat version drift explicitly.
- VTI is for uniform grids; use VTR for nonuniform rectilinear grids.
- Validate array shape, dtype, offsets, and slices before snapshot export.
- STL expects a suitable binary 3D voxel representation.
- GDS helpers may need optional dependencies and valid layer/cell/port axis metadata.
- Use the matching tests under `doc/tests/unit/conversion/` and `doc/tests/integration/conversion/`.
