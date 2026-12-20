---
name: fdtdx
description: Build, debug, and validate FDTDX (`import fdtdx`) JAX FDTD simulations and inverse design - place_objects/apply_params/run_fdtd lifecycle, gradients, installed API and backend checks - when the user or project imports select FDTDX. Generic FDTD requests alone do not select it.
---

# FDTDX

The project's installed FDTDX is the authority: use its interpreter and installed
source with matching tests/docs. The bundled `doc/` is upstream `main` as of its
last refresh (`scripts/fdtdx_docs.py manifest` names the commit), so it can be
newer or older than the install. Never silently upgrade or mix the two APIs.
Record interpreter, module path, version/commit when available; version alone may
misidentify an editable or shadowing module. For an upgrade, or a new project
without a runtime, choose the upstream release first and state it. Disclose
unavailable verification.

## Query the API before loading tutorials

Paths are relative to this skill; run with the project Python.

```text
python scripts/fdtdx_docs.py api <Symbol> --source installed --max-doc-lines 20
python scripts/fdtdx_docs.py api <Symbol> --member <method> --source installed --max-doc-lines 20
python scripts/fdtdx_docs.py api GradientConfig --source installed --field-docs
```

Installed mode imports but does not construct/solve; import/missing-symbol errors
never fall back. It reports module path, version and source commit, and lists every
class field with its options and default; forks and releases add or drop fields, so
that output outranks reference text. Without `--source`, `api` reads the bundled
snapshot index whatever the interpreter; use that when no runtime exists. Tutorial
notebooks lag the source in places (`references/capabilities-and-versioning.md`).
Truncated output says so and names the flag that continues it.

| Need | Read/run only the matching route |
| --- | --- |
| Missing/changed environment evidence | `scripts/fdtdx_doctor.py --project <project>` |
| GPU or multi-device job | `scripts/fdtdx_doctor.py --require-backend gpu` (exit 2 on CPU), then the GPU-job route in `references/jax-performance.md` |
| Version mismatch or capability limits | `references/capabilities-and-versioning.md` |
| Build/placement/run pattern | Relevant section of `references/workflows.md` |
| Specific source/material/detector/geometry | Matching row in `references/navigation.md`, then selected source/test |
| JIT, memory, sharding, gradients | `references/jax-performance.md` |
| Scientific/gradient acceptance | `references/convergence-validation.md` |
| Failure diagnosis | `references/troubleshooting.md` |
| Snapshot contents/refresh | Bundled snapshot in `references/navigation.md` |

Use `scripts/fdtdx_docs.py search "<symbol>" --kind source,tests --max-results 8`
to locate snapshot code: the definition ranks first, then source, tests, examples,
docs, notebooks. Prefer matching tests for correctness, examples for architecture;
do not load all routing files or a whole tutorial to answer one signature question.

## Preserve lifecycle and physics

Define SI units, axes/polarization, material/spectrum/boundaries, metric and tolerance.
Audit affected symbols, never infer them from another solver. The following API
details describe the snapshot: verify changed behavior against the selected runtime.

- Place outside JIT; keep resolved `config` from `place_objects` (fifth return is
  placement info, not a key). Inspect realized grid/slices, PML clearance, planes,
  dtype, devices, time step/steps and memory before compiling/solving.
- Keep both `arrays` and `objects` from `apply_params`; split PRNG keys for
  `run_fdtd`. Use fresh field/detector state; never reuse donated arrays.
- TreeClass fields are generally immutable/keyword-only: use `.aset`/`.at`.
  `= null` means required, not a default. `key=None` can hide accidental reuse.
- Fields: `(3,Nx,Ny,Nz)`; detectors add latent time. Anchors: `-1/0/+1`, offsets:
  `margins`/`grid_margins`. Cell rounding resolves to `RectilinearGrid`; inspect it.
- Negative epsilon needs stable dispersion. Nonzero Bloch vectors: rad/m and
  complex fields; `PeriodicBoundary` is zero Bloch. Symmetry `0/-1/+1` means
  none/PEC/PMC; unfold for full-domain comparisons.
- Field/phasor reduction is a weighted mean, energy a volume integral, flux an
  oriented face-area integral. Check finite/nonzero signals, keys, shapes, signs,
  units and reference normalization before interpreting metrics.
- Snapshot `GradientConfig(method=...)`: `reversible` (default; needs `Recorder`,
  rejects dispersive media), `checkpointed` (needs `num_checkpoints`), `adjoint`
  (phasor-detector losses; no dispersion or complex/Bloch fields). Custom stopping
  conditions, hence `calculate_sparam(s)`, are forward-only. `backend="gpu"` falls
  back to CPU without raising; verify devices, divisibility, numerical parity and
  synchronized timing before GPU/multi-device claims.

## Validate within scope

Reuse unchanged evidence for local edits. Follow the project's rules on what may be run before solves,
optimization or expensive extraction; checklists authorize no additional runs.
Establish/reuse physical references and grid/runtime/PML/placement convergence
within the agreed budget. Report pending checks instead of extending it silently.
Record runtime/API provenance, backend/devices/dtype, seeds/grid, timing,
normalization, convergence and limitations. Import/placement checks or plausible
plots alone do not validate scientific results.
