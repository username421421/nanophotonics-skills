# JAX, Backends, Memory, and Differentiation

## Contents

- [Environment and backend](#environment-and-backend)
- [GPU job route](#gpu-job-route)
- [JIT workflow and timing](#jit-workflow-and-timing)
- [Memory rules](#memory-rules)
- [Randomness and static shapes](#randomness-and-static-shapes)
- [Sharding and multiple devices](#sharding-and-multiple-devices)
- [Automatic differentiation](#automatic-differentiation)
- [Checkpoint and resume](#checkpoint-and-resume)

## Environment and backend

Run `python scripts/fdtdx_doctor.py --project <project>` with the project's interpreter before expensive work. The doctor describes the Python that executes it and never switches environments: `--project` reads that project's `pyproject.toml`/`uv.lock` FDTDX pin and warns when the running interpreter is not the project's `.venv`. Confirm that the imported FDTDX is the intended editable/install path and commit and that `jax.devices()` reports the expected backend.

- The doctor's `Supported Python` line compares the interpreter with the range the FDTDX package itself declares (`Requires-Python`).
- Choose `SimulationConfig(backend=...)` consistently with the JAX arrays' devices. In the snapshot, `backend="gpu"` (the default) or `"tpu"` becomes `"cpu"` without raising or logging when JAX has no such device (`SimulationConfig.__post_init__` in `doc/package-src/fdtdx/config.py`). Read `config.backend` after construction.
- On Linux, install the JAX accelerator wheel matching the machine/driver. Do not infer CUDA support from `nvidia-smi` alone.
- Native Windows normally uses CPU JAX; use WSL/Linux for official CUDA wheels.
- Tests may force `JAX_PLATFORMS=cpu` before importing JAX to prevent CPU-buffer/CUDA-sharding mismatches.

## GPU job route

Follow this before any GPU or multi-device solve, in the environment that will run the job (the project's interpreter; on a cluster, from inside the job rather than from a login shell):

1. Run `python scripts/fdtdx_doctor.py --require-backend gpu --json`, adding `--min-devices N` for multi-device jobs. Exit code 2 means JAX would use another backend; exit code 1 means FDTDX or JAX did not import, so the backend is unknown. Stop in both cases rather than solve on CPU. The JSON repeats the verdict as `ready` and `exit_code`, and `requirements.evaluated` is false when JAX could not be queried. Keep the JSON with the run record.
2. After `place_objects`, record the resolved `config.backend`, `config.dtype`, the grid shape, `config.time_steps_total`, and `jax.devices()`; for sharded arrays also record `array.sharding`.
3. Estimate memory from `pytreeclass.tree_summary(arrays)` plus gradient storage before growing the domain, and record any `XLA_PYTHON_CLIENT_*` override.
4. Compile once, then time executions with synchronization (next section). Report compile time and run time separately.
5. For multi-device runs, show numerical parity with one device on a small case before any scaling claim.

## JIT workflow and timing

Keep the simulation function pure:

```python
def simulate(params, arrays, objects, config, key):
    transform_key, simulation_key = jax.random.split(key)
    arrays, objects, _ = fdtdx.apply_params(arrays, objects, params, transform_key)
    _, arrays = fdtdx.run_fdtd(arrays, objects, config, simulation_key, show_progress=False)
    return arrays

start = time.perf_counter()
compiled = jax.jit(simulate).lower(params, arrays, objects, config, key).compile()
compile_seconds = time.perf_counter() - start

start = time.perf_counter()
result = jax.block_until_ready(compiled(params, arrays, objects, config, key))
run_seconds = time.perf_counter() - start
```

Compile only after placement resolves object slices and the concrete grid. A changed shape, static field, dtype, boundary/Bloch vector, detector structure, or object tree can trigger recompilation.

JAX dispatches asynchronously: a call returns as soon as the work is queued, so a timer stopped right after the call measures dispatch, not the solve. Call `jax.block_until_ready` on the returned pytree before reading the clock. Printing a value or converting it to NumPy also blocks, but then the timing includes the host transfer. For a benchmark, discard the first execution (one-time allocation) and time a repeat with the same inputs; label a single timed run as such.

Use `donate_argnames=["arrays"]` only when the caller will never reuse the donated arrays; a donated buffer cannot serve a second timed call or a finite-difference check.

## Memory rules

- Inspect `pytreeclass.tree_summary(arrays)` after placement.
- Field storage scales with grid cells, components, dtype, dispersion states, PML states, detectors, recorders, and checkpoints.
- `EnergyDetector(as_slices=True)` limits video storage; full-volume and frequent detector recording can dominate memory.
- Reversible gradients store the PML-interface record instead of the trajectory; lossy media may need interior checkpoints for reconstruction accuracy.
- Checkpointed gradients trade recomputation for memory. Adjoint gradients store field DFTs only inside the gradient regions.
- JAX commonly preallocates accelerator memory. Tune `XLA_PYTHON_CLIENT_PREALLOCATE` or allocator settings only when needed and record them.

## Randomness and static shapes

- Split a key before every independent consumer (`key, subkey = jax.random.split(key)`); a key passed to two calls gives identical or correlated draws. Reuse a key only when identical stochastic inputs are the point, as in a finite-difference check.
- Omitting `key` in `place_objects`, `apply_params`, or `run_fdtd` selects the same fixed seed in each call, so omitted keys are one reused key.
- In an optimization loop, split per iteration and record the root seed.
- JAX arrays are immutable; use `.at[...]` or TreeClass `.aset(...)` functional updates.
- Array shapes must remain static inside compiled control flow.
- Use JAX control-flow primitives for data-dependent loops/branches.
- Keep file I/O, plotting, logging side effects, and Python mutation outside JIT unless an API explicitly supports callbacks.

## Sharding and multiple devices

Read `doc/tests/unit/core/jax/test_sharding.py` and the sharding source before changing distribution logic.

- The sharded dimension must be divisible by the device count.
- Avoid choosing a singleton dimension; use the library fallback or redesign the layout.
- Buffers, NamedSharding, and selected backend must refer to compatible devices.
- Verify per-device shapes, memory, and numerical parity against one device.
- The bundled tests cover sharded array construction (the multi-host test skips on a single process); there is no end-to-end multi-GPU physics benchmark. Measure correctness and scaling on the target machine.

## Automatic differentiation

The installed `GradientConfig` is authoritative. Run `python scripts/fdtdx_docs.py api GradientConfig --source installed --field-docs` and read `method` with its companion fields: releases and forks add, rename, or drop methods, so do not carry the table below to another runtime.

The table describes the bundled snapshot (`GradientConfig` in `doc/package-src/fdtdx/config.py`). `method` defaults to `"reversible"`, so bare `GradientConfig()` raises for the missing recorder.

| `method` | Requires | Stores | Limits |
| --- | --- | --- | --- |
| `"reversible"` | `recorder=Recorder(...)` | PML-interface record: every step with `recording_mode="full"`, one slice with `"segmented"` (one extra forward pass) | Rejects dispersive media. `num_checkpoints_reversible` (default `0`) bounds reverse-reconstruction drift in lossy media; `"segmented"` needs it `>= 1` or `"auto"` and a recorder without time-step filters |
| `"checkpointed"` | `num_checkpoints=<int>` | Field checkpoints, traded against recomputation | The only method for dispersive media |
| `"adjoint"` | A loss of phasor-detector states (`PhasorDetector` and subclasses such as `ModeOverlapDetector`, `PhasorPoyntingFluxDetector`) | Field DFTs inside the gradient regions | No dispersive media, no complex (Bloch) fields; sources all pulsed or all CW; gradient regions (`adjoint_gradient_objects`, default every `Device`) must not overlap a PML or a source |

- Release differences: `v0.6.2` has `reversible` and `checkpointed` with `recorder` and `num_checkpoints` only; `v0.6.3` adds `num_checkpoints_reversible` and `recording_mode`; `adjoint` and its `adjoint_*` fields are on main after `v0.6.3`.
- `adjoint_mode="exact"` (default, pulsed sources) reproduces the checkpointed gradient and its memory grows with source bandwidth times simulation time; `"frequency"` (always used for CW sources) keeps only the objective frequencies. `adjoint_frequencies`, `adjoint_window`, and `adjoint_time` apply to the frequency mode, `adjoint_band_tolerance` to the exact mode.
- Under `adjoint`, close over `objects` instead of passing them as JIT arguments: the exact mode samples the source time signals while tracing.
- `num_checkpoints_reversible="auto"` is resolved by `place_objects`; use the `config` it returns.
- Any `stopping_condition` raises `NotImplementedError` once `config.gradient_config` is set. This includes `calculate_sparam(s)`, which always install one.

Use the architecture in `doc/examples/optimize_ceviche_corner.py`, then add the gradient checks from `references/convergence-validation.md`. Where two methods apply to the same scene, compare them; a dispersive scene has only `checkpointed`, so check it against finite differences.

## Checkpoint and resume

This is about resuming an optimization run, not the gradient checkpoints above. A resumable checkpoint restores everything that determines the next step:

- Device parameters (`params`) and the optimizer state.
- The PRNG key in use and the iteration index.
- Continuation schedule values such as projection `beta`, filter radius, and learning rate.
- Objective configuration: detector names, frequencies, normalization constants, and reference values.
- Provenance: FDTDX module path, version and commit, JAX version, backend, dtype, grid, and the gradient config.

After a resume, recompute the loss of the restored state and compare it with the saved value before continuing; a mismatch beyond numerical noise means part of the state was not restored.
