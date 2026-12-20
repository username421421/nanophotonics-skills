# FDTDX Workflows

## Contents

- [Simulation lifecycle](#simulation-lifecycle)
- [Build and inspect a scene](#build-and-inspect-a-scene)
- [Choose source and detector timing](#choose-source-and-detector-timing)
- [Extract modes and S-parameters](#extract-modes-and-s-parameters)
- [Model dispersion and anisotropy](#model-dispersion-and-anisotropy)
- [Build a quasi-2D simulation](#build-a-quasi-2d-simulation)
- [Sweep Bloch bands](#sweep-bloch-bands)
- [Run inverse design](#run-inverse-design)
- [Use symmetry, GDS, and exports](#use-symmetry-gds-and-exports)

## Simulation lifecycle

This is the lifecycle of `v0.6.3` and later (`grid=`, not `resolution=`). It keeps placement outside JIT and retains every returned object that may have been resolved or updated.

```python
import fdtdx
import jax
import jax.numpy as jnp

root_key = jax.random.key(0)
placement_key, transform_key, simulation_key = jax.random.split(root_key, 3)

config = fdtdx.SimulationConfig(
    time=120e-15,
    grid=fdtdx.UniformGrid(spacing=50e-9),
    backend="cpu",  # choose only after checking jax.devices()
    dtype=jnp.float32,
)
volume = fdtdx.SimulationVolume(partial_real_shape=(2e-6, 2e-6, 4e-6))

boundary_config = fdtdx.BoundaryConfig.from_uniform_bound(thickness=10)
boundaries, boundary_constraints = fdtdx.boundary_objects_from_config(
    boundary_config,
    volume,
)

object_list = [volume, *boundaries.values()]  # add geometry, sources, detectors
constraints = [*boundary_constraints]         # add their placement constraints

objects, arrays, params, config, placement_info = fdtdx.place_objects(
    object_list=object_list,
    constraints=constraints,
    config=config,
    key=placement_key,
)

arrays, objects, transform_info = fdtdx.apply_params(
    arrays=arrays,
    objects=objects,
    params=params,
    key=transform_key,
)

time_step, arrays_out = fdtdx.run_fdtd(
    arrays=arrays,
    objects=objects,
    config=config,
    key=simulation_key,
    show_progress=False,
)
```

Contracts that prevent subtle failures:

- Keep the `config` returned by `place_objects`; it contains the realized grid and any symmetry reduction.
- Treat the fifth `place_objects` return as an information dictionary, never as a PRNG key.
- Keep both `arrays` and `objects` returned by `apply_params`; device and source transformations can update both.
- Read detector data from `arrays_out.detector_states[name][state_key]` after checking the placed detector and its state shape.
- A new `run_fdtd` call resets dynamic fields and detector states. It is a fresh run, not a continuation.
- Some bundled application examples reuse one PRNG key across lifecycle stages; split placement, transformation, and simulation keys when adapting them.
- Releases through `v0.6.2` take `SimulationConfig(resolution=...)`; `v0.6.3` and later take `grid=UniformGrid(spacing=...)`. Inspect the installed signature before adapting either form.
- `place_objects` raises inside a JIT trace. `key=None` is accepted by `place_objects`, `apply_params`, and `run_fdtd` and resolves to the same fixed seed in each, so omitted keys are identical keys.

## Build and inspect a scene

1. Express all lengths in SI units and state the axes, propagation direction, polarization, and material reference frequency.
2. Create the volume, materials, geometry, sources, detectors, and boundary objects.
3. Add explicit constraints. Position anchors are numeric `-1`, `0`, and `+1`; offset keywords are `margins` and `grid_margins`.
4. Resolve with `place_objects` outside JIT.
5. Inspect the returned `config.resolved_grid`, object slices, rounded dimensions, and placement information.
6. Call `fdtdx.plot_setup(...)` before an expensive solve and check source/detector/PML overlap.
7. Estimate memory from cells, six field components, dtype, PML/dispersion state, detectors, and gradient recording.

For a small, validated plane-wave scene, adapt `doc/tests/simulation/physics/test_plane_wave.py`. It uses periodic transverse boundaries, PML along propagation, a one-cell `UniformPlaneSource`, and reduced phasor detectors. Preserve its nonzero-signal, phase-velocity, and impedance checks.

Object trees are immutable. Use functional updates such as `obj.aset("field", value)` or `.at[...]`; do not assign attributes. Higher `placement_order` overwrites lower material placement order.

## Choose source and detector timing

Use `WaveCharacter` with exactly one of `wavelength`, `frequency`, or `period`.

- For steady monochromatic fields, use `SingleFrequencyProfile`, allow startup/ringdown, and record an integer number of periods.
- For broadband spectra, S-parameters, and pulse clearing, use `GaussianPulseProfile(center_wave=..., spectral_width=...)` and verify the source spectrum covers every reported frequency.
- Use `OnOffSwitch` to define sampling rather than silently accepting all time steps.
- Use a phasor detector for complex amplitude/phase, Poynting detectors for oriented area-integrated flux, energy detectors for volume-integrated energy, and field detectors for field samples.
- Detector states include a leading latent-time dimension. Never guess axis order or reduction semantics; inspect the test/source for that detector.

Route to `doc/tests/simulation/physics/sources/` for source timing and to `doc/tests/unit/objects/detectors/` for detector state semantics. Validate pulse-versus-CW consistency, whole-period phasor windows, and finite nonzero reference signals.

## Extract modes and S-parameters

Prefer the public workflow in `doc/tests/simulation/physics/test_sparams.py` and `doc/package-src/fdtdx/utils/sparams.py`:

1. Inject a pulsed `ModePlaneSource` at the input port.
2. Add a same-mode `ModeOverlapDetector` beside the source for input normalization.
3. Add output `ModeOverlapDetector` objects with `scaling_mode="pulse"`.
4. Resolve placement, then call `extend_material_to_pml` when a waveguide enters PML.
5. Call `calculate_sparam` for one active input or `calculate_sparams` across inputs.
6. Interpret keys as `(detector_name, source_name)` and verify the expected vector shape/frequency order.
7. Check power conservation, reciprocity where applicable, detector-position stability, and a straight/reference device.

```python
sparams, detector_states = fdtdx.calculate_sparam(
    objects=objects, arrays=arrays, config=config,
    input_port_name="source", show_progress=False,
)
s_out = sparams[("out", "source")]  # complex, one entry per detector frequency

sparams, states_per_input = fdtdx.calculate_sparams(
    objects, arrays, config, input_port_names=["p1", "p2"],
    return_detector_states=True,  # default False returns an empty list
)
```

Both helpers return a 2-tuple; unpack it. `calculate_sparam` always returns the final detector-state dictionary. `calculate_sparams` returns one such dictionary per input only with `return_detector_states=True`, which is what you need to inspect each run's normalization detector. It passes the same `key` to every run.

The helpers are a forward-evaluation route for scenes they can drive unchanged (`calculate_sparam` in `doc/package-src/fdtdx/utils/sparams.py`):

- They switch off every source except the named input, then call `apply_params(arrays, objects, {}, subkey)`. A scene with a parameterized `Device` fails there, because `apply_params` reads `params[device.name]` (`doc/package-src/fdtdx/fdtd/initialization.py`).
- They install `EnergyThresholdCondition(min_steps=time_steps_total / 5)`. `run_fdtd` raises `NotImplementedError` for any stopping condition when `config.gradient_config` is set (`doc/package-src/fdtdx/fdtd/wrapper.py`), so they cannot run in gradient mode or be the objective of `jax.grad`.
- They divide by the input-mode overlap without a near-zero threshold, and they report every `BaseModeOverlapDetector` in the scene (mode, custom-mode, and Gaussian-mode detectors).

Reject nonfinite or implausibly large ratios and verify the normalization detector's returned state is finite and nonzero. In `test_sparams.py`, trust the executable assertion (over 99% for its lossless straight guide) rather than its docstring, which says 90%.

For a scene with device parameters, or for a differentiable objective, write the overlap explicitly with fixed time stepping:

```python
def band_average_transmission(amplitude, reference_power):
    # amplitude: complex (num_freqs,); reference_power: real (num_freqs,), same frequency order
    transmission = jnp.abs(amplitude) ** 2 / reference_power  # normalize each frequency first
    return jnp.mean(transmission)  # then reduce to the one real scalar jax.grad needs


def mode_transmission(params, arrays, objects, config, key, reference_power):
    transform_key, simulation_key = jax.random.split(key)  # independent keys
    arrays, objects, _ = fdtdx.apply_params(arrays, objects, params, transform_key)
    _, arrays = fdtdx.run_fdtd(arrays, objects, config, simulation_key, show_progress=False)
    detector = objects["out"]  # from the objects apply_params returned: its mode is solved there
    amplitude = detector.compute_overlap(arrays.detector_states[detector.name])  # complex (num_freqs,)
    return band_average_transmission(amplitude, reference_power)
```

`compute_overlap` returns one complex amplitude per entry of the detector's `wave_characters`, shape `(num_freqs,)` (`doc/package-src/fdtdx/objects/detectors/mode.py`). `reference_power` must have that shape and frequency order: `jnp.abs(reference_amplitude) ** 2` from the input-normalization detector of a reference run. Normalize each frequency before reducing. Summing the output power over frequency and then dividing by a frequency-dependent reference weights every frequency by the wrong denominator and leaves a vector, which `jax.grad` rejects. Choose the reduction on purpose and record it: `jnp.mean` for a band average, `jnp.min` for the worst frequency, or one index for a single-frequency objective.

Leave `stopping_condition` unset. Check in eager code that every entry of `reference_power` is finite and well above the noise floor, and pass it as a constant; dividing by an in-scene overlap makes the normalization parameter-dependent and part of the gradient. The `adjoint` gradient method accepts this objective because mode-overlap detectors are phasor detectors.

`setup_sparams_simulation(...)` is a convenience helper for polygon/GDS-derived layouts. Its own argument is named `resolution`; that does not mean `SimulationConfig` accepts `resolution`. The helper's mode detectors keep the default `scaling_mode="continuous"`, while the validated broadband manual pattern uses `"pulse"`; audit the returned setup or prefer the manual workflow. `PortSpec.center` is measured from the core-region origin, excluding PML padding.

The mode source/detector relies on Tidy3D. Confirm optional configuration, cross-section materials, mode index, polarization filter, and propagation direction. In restricted environments, point `TIDY3D_BASE_DIR` at a persistent writable directory before importing FDTDX. Do not default to the private/manual analysis in `width_sweep_analysis.py`.

`extend_material_to_pml` rewrites every PML face from its adjacent interior plane. Its warning only says the PML already contained non-volume-default material, so it can be benign when the rewritten values are exactly the intended continuation. Compare the affected pre/post material slices; treat the warning as an error if heterogeneous geometry, dispersion, or an unintended material would be erased.

## Model dispersion and anisotropy

1. Build metals or negative-epsilon media with positive `eps_inf` plus `LorentzPole` or `DrudePole`; do not use a nonpositive static diagonal permittivity.
2. Check the continuous model first with `DispersionModel.permittivity(omega, eps_inf)` or `permittivity_axes(...)` over the full source band.
3. After placement produces ADE coefficient arrays and a resolved `dt`, use `compute_eps_spectrum_from_coefficients` to audit the realized discrete spectrum where needed.
4. Check the pole/time-step stability restriction (`omega_0 * dt < 2` on every coupled axis) in `doc/package-src/fdtdx/dispersion.py` and the dispersion tests.
5. Compare propagation, attenuation, or reflection to an analytic/nondispersive reference and repeat at a refined grid and time step.

Use `doc/examples/dispersive_gaussian_pulse.py` and `hyperbolic_dispersive_slab.py`; both reuse one PRNG key across the lifecycle, so split it when adapting them. For anisotropy, start from the two anisotropic examples and `test_birefringence.py`.

Per-axis pole parameters (a scalar or an `(x, y, z)` tuple) keep the optic axes on the grid. A pole with `orientation=` or a model from `DispersionModel.rotated(...)` adds off-diagonal dispersion (`doc/examples/hyperbolic_asymmetric_refraction.py`): it runs the whole simulation through the fully anisotropic kernel with nine permittivity components, and it is rejected on nonuniform grids. Dispersion combined with full material or conductivity tensors uses the same kernel. Dispersive media support only `GradientConfig(method="checkpointed")`; `reversible` (the default method), `adjoint`, and `full_backward` raise.

## Build a quasi-2D simulation

FDTDX remains a 3D solver. Use a thin periodic extrusion only when the physics is invariant along one axis:

- Use a small uniform-grid thickness, commonly two cells, along the invariant axis.
- Use periodic boundaries on both faces of that axis and PML on open in-plane faces.
- Span geometry, sources, and detectors through the invariant axis.
- For scattering, use `TFSFPlaneSourceRegion` plus inner/outer closed-surface flux contours restricted to the two in-plane axes.
- Run a blank/reference scene to determine incident irradiance before normalizing scattering power.

Adapt `doc/tests/simulation/physics/test_mie_scattering.py`; the tutorial `doc/notebooks/advanced/01_2d_simulation.md` builds its config with the `resolution=` argument of `v0.6.2` and earlier. `QuasiUniformGrid` requires even cell counts on every axis and is not suitable for a one-cell invariant axis.

## Sweep Bloch bands

Adapt `doc/examples/bloch_band_structure.py`:

1. Model exactly one unit cell.
2. Use zero-vector periodic boundaries transversely and paired Bloch boundaries along the swept axis.
3. Supply the Bloch vector in rad/m; nonzero components require complex fields.
4. Excite multiple locations/parities with reproducible broadband sources to avoid missing modal nodes.
5. Record complex fields, window the time trace, FFT, and compare peaks to an analytic transfer-matrix or other reference.
6. Avoid or separately handle the exact Gamma point if the implementation changes real/complex field structure there.

The example recompiles for each static Bloch vector. Treat compile time separately and redesign only after numerical parity checks.

## Run inverse design

Use `doc/examples/optimize_ceviche_corner.py` as the architecture:

1. Create a `Device` with explicit materials, voxelization, and ordered `param_transforms`.
2. Choose the gradient method from the installed fields (`fdtdx_docs.py api GradientConfig --source installed --field-docs`); releases and forks differ. In the snapshot, `reversible` is the default and needs a `Recorder`, so bare `GradientConfig()` raises; `checkpointed` needs `num_checkpoints`; `adjoint` differentiates phasor-detector losses. Limits of each: `references/jax-performance.md`.
3. Run `place_objects` once outside differentiation and keep the `config` it returns (it resolves `num_checkpoints_reversible="auto"`).
4. Put `apply_params`, `run_fdtd`, and a scalar objective inside `jax.value_and_grad`; split independent transform/simulation keys even if an example reuses one. Leave `stopping_condition` unset: gradient mode rejects it, so `calculate_sparam(s)` cannot be the objective.
5. Guard every normalized objective against near-zero denominators.
6. Compile after placement with `.lower(...).compile()`; donate arrays only if they will never be reused.
7. Assert finite loss and gradients, run the directional finite-difference check in `references/convergence-validation.md`, and compare two gradient methods for difficult media or long runs.
8. Re-evaluate the final design in a forward-only converged simulation.

Parameter transforms execute in the order supplied. Pass `beta=...` to every `apply_params` call when using `SubpixelSmoothedProjection`, including initialization/evaluation. Subpixel smoothing uses a diagonal approximation unless `subpixel_full_tensor=True`; audit the source before relying on full-tensor behavior. Material index order follows the library's electromagnetic-property sort, not dictionary insertion order.

`full_backward` is only for explicit reverse-field propagation/inspection; ordinary JAX gradient computation does not require calling it manually, and it raises for dispersive media.

## Use symmetry, GDS, and exports

- Symmetry tuple entries are `0` (none), `-1` (PEC parity), and `+1` (PMC parity). Placement may reduce the grid; use the appropriate `unfold_*` helper before comparing full-domain fields, detectors, or modes.
- For GDS, inspect layer/port axes and units, then use the public layer-stack, port-source, and port-detector helpers. Confirm optional dependencies from the project lock file.
- Use JSON for supported setup trees, VTI for uniform grids, VTR for nonuniform rectilinear grids, and STL for suitable 3D binary voxel data.
- Record the FDTDX version/commit with serialized artifacts and validate round trips using `doc/tests/integration/conversion/`.
