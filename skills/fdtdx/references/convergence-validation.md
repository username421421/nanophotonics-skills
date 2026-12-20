# FDTDX Convergence and Validation

## Contents

- [Required validation plan](#required-validation-plan)
- [Numerical convergence](#numerical-convergence)
- [Physics references](#physics-references)
- [Detector semantics](#detector-semantics)
- [Gradient validation](#gradient-validation)
- [Result acceptance checklist](#result-acceptance-checklist)

## Required validation plan

For scientific acceptance, establish or reuse applicable evidence. This checklist does not authorize a solve or sweep. Follow the project's rules on what may be run; documentation-only edits need no numerical rerun. Report performed, reused, and pending checks.

Define before running:

1. The reported scalar/vector metric and acceptable tolerance.
2. The analytic, conservation, reciprocity, symmetry, or blank/reference result used for comparison.
3. The resolution, runtime/ringdown, PML, source, and detector sweeps.
4. The expected sign, units, normalization, shape, and dtype.
5. Runtime/memory limits and whether JIT compilation time is separated from execution time.

Do not treat a plausible field plot as validation. Stop at the approved runtime/memory or sweep budget and report incomplete convergence; do not add runs beyond it on your own.

## Numerical convergence

Sweep one control at a time while keeping the physical geometry fixed:

- Refine grid spacing; include the smallest wavelength inside the highest-index material and the smallest geometry feature.
- Increase simulation duration or tighten the stopping condition; verify pulse clearing or steady-state/ringdown convergence.
- Increase PML thickness and source/structure/PML separation.
- Move detectors and sources modestly to expose near-field or injection artifacts.
- Increase the phasor/FFT window and frequency resolution for narrow features or high-Q structures.
- For nonuniform grids, refine the critical region and remember that the global time step follows the minimum spacing.
- Compare with and without optional symmetry reduction.

Record metric change, runtime, compiled shapes, and memory for every point.

## Physics references

Use the bundled tests as executable acceptance patterns:

- Phase velocity and normalized impedance: `doc/tests/simulation/physics/test_plane_wave.py`.
- Fresnel reflection/transmission and conservation: `test_fresnel.py`.
- Loss and skin depth: `test_skin_depth.py`.
- Mie scattering/quasi-2D/reference irradiance: `test_mie_scattering.py`.
- Bloch/oblique propagation: `boundaries/test_bloch_oblique.py`.
- PEC/PMC reflection and parity: boundary tests.
- Source temporal/spectral behavior: `sources/test_temporal_profiles.py`.
- Pulsed versus CW agreement: `fdtd/test_pulsed_vs_cw.py`.
- Time-domain versus phasor flux: `test_phasor_poynting_flux.py`.
- Dispersion/anisotropy: `test_dispersion.py`, `test_anisotropic_dispersion.py`, `test_birefringence.py`.
- S-parameters: `test_sparams.py`.

For normalized ratios, reject zero, near-zero, or nonfinite reference signals before division.

## Detector semantics

- Reduced `FieldDetector` and `PhasorDetector` values are weighted means.
- `EnergyDetector` reduction is a volume integral.
- `PoyntingFluxDetector` is a face-area integral; orientation/direction controls sign.
- Plane flux/mode detectors require an unambiguous singleton normal axis.
- Phasors require complex-compatible dtype/state and a physically adequate sampling window.
- `EnergyDetector(as_slices=True, reduce_volume=True)` is invalid.
- Whole-period CW windows prevent phase/window bias; use the same window when comparing time and frequency domain results.
- Verify detector state keys and array axes from the API/source rather than assuming a shape.

## Gradient validation

For inverse design:

1. Assert finite loss and finite, nonzero gradients.
2. Run the directional finite-difference check below.
3. Compare two gradient methods on the same scene where both apply: `reversible` against `checkpointed` for lossy media or long runs, `adjoint` against `checkpointed` for phasor objectives. In the snapshot a dispersive scene has only `checkpointed`, so finite differences are its independent check.
4. Increase `num_checkpoints_reversible` if reverse reconstruction drifts.
5. Keep projection/filter continuation schedules explicit and log their values.
6. Validate the final design with a forward-only run at converged physics settings.
7. Guard objectives against near-zero denominators.

Do not reuse arrays after passing them through a JIT function with donated buffers.

### Directional finite-difference check

Compare the gradient's projection on one random direction with a centered difference along that direction. One direction tests every parameter at once, at the cost of one gradient and two forward solves per step size; include that cost in the agreed budget.

```python
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree


def directional_check(loss_fn, params, key, direction_key, eps):
    """Return (<grad, v>, centered difference) for a random unit direction v.

    loss_fn(params, key) -> scalar closes over arrays, objects and config, and must not
    donate buffers: it is evaluated three times. The same key is passed every time on
    purpose, so sources and stochastic transforms are frozen across the evaluations.
    """
    flat, unravel = ravel_pytree(params)
    direction = jax.random.normal(direction_key, flat.shape, flat.dtype)
    direction = direction / jnp.linalg.norm(direction)
    grads = jax.grad(loss_fn)(params, key)
    analytic = jnp.vdot(ravel_pytree(grads)[0], direction)
    plus = loss_fn(unravel(flat + eps * direction), key)
    minus = loss_fn(unravel(flat - eps * direction), key)
    return float(analytic), float((plus - minus) / (2 * eps))
```

- Sweep `eps` over a few decades (for example `1e-2`, `1e-3`, `1e-4`). Accept only a plateau where the two numbers agree: truncation error dominates at large `eps` and float32 round-off at small `eps`.
- Keep `params + eps * direction` and `params - eps * direction` inside the valid parameter range, away from any clipping.
- Use the continuous design path. Discretizing transforms with a straight-through estimator make the forward difference and the gradient disagree by construction.
- Repeat with a second `direction_key`. Report `eps`, both numbers, their relative difference, dtype, and gradient method.

## Result acceptance checklist

- All arrays and metrics are finite.
- Expected sources and detectors receive nonzero signal.
- Signs, units, normalization, component order, and propagation direction are explicit.
- Geometry, sources, detectors, and PML do not overlap unintentionally.
- The result is stable to grid, runtime, PML, and placement sweeps within tolerance.
- A physical reference or invariant passes.
- Symmetry/Bloch/periodicity assumptions are independently checked.
- The exact FDTDX/JAX versions, backend, dtype, grid, seed, and solver settings are recorded.
- Plot/table generation is reproducible from saved raw data.
