# Meep Troubleshooting Guide

## 1) Fields Diverge Or Blow Up

Primary docs:

- `doc/docs/FAQ.md` ("Why are the fields blowing up in my simulation?")
- `doc/docs/Materials.md` (numerical stability and material models)
- `doc/docs/Perfectly_Matched_Layer.md`

Common causes and fixes:

- PML overlapping dispersive media with backward-wave behavior.
  - Try `mp.Absorber(...)` instead of `mp.PML(...)`.
- Lorentz resonance too high for current timestep.
  - Increase `resolution` and/or reduce `Courant`.
- Frequency-independent negative epsilon model used directly.
  - Replace with fitted Drude-Lorentz model.
- A voxel contains multiple dielectric interfaces with subpixel smoothing.
  - Disable subpixel averaging for that run and test higher resolution.
- Refractive index less than 1 with default Courant.
  - Lower `Courant`.

## 2) Reflectance/Transmittance Is Invalid (negative or >1 unexpectedly)

Primary docs:

- `doc/docs/FAQ.md` (reflectance/transmittance question)
- `doc/docs/Python_Tutorials/Basics.md`

Checks:

- The scattering run really contains the scatterer. `reset_meep()` does not add geometry; a result of `R ~ 0`, `T ~ 1` usually means the reference geometry ran twice (`references/workflows.md`, Workflow 2).
- Normalization and scattering runs are geometrically identical except for scatterer.
- Saved flux data was loaded with `load_minus_flux_data` before time stepping, into a run with the same process count and chunk layout.
- Runtime is long enough for DFT convergence, and neither run stopped at its time ceiling. A spectrum from an undecayed run is finite and plausible, so stop on the ceiling instead of normalizing (Workflow 1's `run_to_decay` raises `UnconvergedRun`).
- Frequency points are not too far into low source-spectrum tails; reject bins below a stated fraction of the peak incident flux before dividing. The incident peak itself must be finite and positive: a relative threshold accepts every bin of an all-zero spectrum, so also exclude zero and non-finite bins.
- Source and monitors are not too close to structures causing LDOS contamination.
- Reflection monitor in normalization run is not too close to source.

## 3) PML Is Not Absorbing Well

Primary docs:

- `doc/docs/Perfectly_Matched_Layer.md`
- `doc/docs/FAQ.md` (PML absorption behavior)

Checks:

- Increase PML thickness (often around half the largest wavelength, then test larger).
- For glancing-angle or inhomogeneous boundary-normal media, use `Absorber`.
- Keep analysis regions outside PML (fields in PML are not physical).
- If planewave source spans PML, set source `is_integrated=True`.

## 4) Harminv Finds Nothing Or Wrong Modes

Primary docs:

- `doc/docs/FAQ.md` (Harminv question)
- `doc/docs/Python_User_Interface.md` (Harminv section)

Checks:

- Wrap Harminv in `mp.after_sources(...)`.
- Increase run time.
- Move monitor off nodal lines/planes.
- Narrow source bandwidth around target resonance.
- Check for hidden field instability first.

## 5) Slow Parallel Scaling

Primary docs:

- `doc/docs/Parallel_Meep.md`
- `doc/docs/FAQ.md` (parallel speedup and DTFT costs)

Checks:

- Launch with `mpirun -np N python -m mpi4py script.py`: an unhandled exception on one rank then aborts the job instead of leaving the others waiting (`doc/docs/Parallel_Meep.md`).
- Every rank reports the same process count. The PyPI wheels (`pip install pymeep`) target the MPICH ABI; launched with Open MPI, each rank can run the whole simulation by itself (`doc/docs/Installation.md`, "PyPI Packages").
- Problem size large enough per MPI rank.
- Try `split_chunks_evenly=False` for better cost-based partitioning. When flux, force, or near-to-far data is saved in one run and loaded into another, the second run must then receive `chunk_layout=<first Simulation>` (or a `dump_chunk_layout` file) and the same process count; otherwise the saved data does not match the chunks.
- Reduce unnecessary frequency points in DFT monitors.
- Use parallel HDF5 build for heavy I/O workloads.
- Call collective operations on every rank, not inside `if mp.am_master():`. `get_array`, `get_dft_array`, `get_array_metadata`, and `get_array_slice_dimensions` are collective and deadlock otherwise; keep only printing and file writing on the master rank.

## 6) Wrong Physics Due To Unit/Convention Mistakes

Primary docs:

- `doc/docs/Introduction.md` (units)
- `doc/docs/FAQ.md` (2*pi convention)
- `doc/docs/Units_and_Nonlinearity.md`

Checks:

- Use frequency `f` (not angular `omega`) in API calls.
- Be explicit about chosen length unit and wavelength/frequency conversion.
- For nonlinear runs, verify coefficient conversions and power scaling assumptions.

## 7) Step Functions Not Executing As Expected

Primary docs:

- `doc/docs/The_Run_Function_Is_Not_A_Loop.md`
- `doc/docs/Python_User_Interface.md` (`Run and Step Functions`: the heading repeats; `--occurrence 1` holds `run` and the stop conditions)

Fix:

- Pass function objects to `sim.run(...)`, not immediate function-call results.
- Use wrappers like `mp.at_every`, `mp.at_beginning`, `mp.after_sources`.
- Step functions and stop conditions are called with the simulation (`lambda sim: ...`). Combine a decay test and a time ceiling in one stop condition passed to `until` (`references/workflows.md`, Workflow 1): under `until_after_sources` nothing ends the run before the sources do.

## 8) Convergence Is Unclear

Primary docs:

- `doc/docs/FAQ.md` ("Checking convergence")

Convergence protocol, within the run's budget:

1. Refine `resolution` in a budgeted sequence against a stated metric tolerance. Doubling is one option, not a requirement; a smaller step is valid when a 2x run does not fit the budget.
2. Increase runtime / reduce `decay_by`; a run that stopped at its time ceiling is unconverged.
3. Increase PML thickness.
4. Compare target metrics between runs.

Do not finalize quantitative claims until sensitivity checks are stable. Reuse existing evidence when the setup and metric are unchanged.

## 9) A Call From The Snapshot Fails On The Installed Meep

Symptoms: `AttributeError: module 'meep' has no attribute ...`, `TypeError: ... got an unexpected keyword argument ...`, or an example that behaves differently from its tutorial.

Checks:

- Compare `mp.__version__` with `python scripts/meep_docs.py snapshot`, then read `python scripts/meep_docs.py news --since <installed version>`. Commits after the newest release are in the pages and sources but not in the release notes.
- Read the installed signature (`inspect.signature`, `help`) and the snapshot's (`symbol <name> --source`). Write for the installed one; do not upgrade Meep unless asked.
- Differences that reach common scripts:
  - `stop_when_flux_decayed` and the `sampling_interval` argument of `stop_when_fields_decayed`: Meep 1.34 or newer.
  - Lists of stop conditions in `until` / `until_after_sources`: reliable from Meep 1.35.1 (`references/workflows.md`, Workflow 1).
  - `Mesh` geometry: Meep 1.34 or newer. `Simulation.plot1D`: Meep 1.35 or newer.
  - GDS import: the tutorial reads layouts with the `gdstk` package and builds `Prism` objects; the libGDSII helpers `GDSII_layers`, `GDSII_prisms`, and `GDSII_vol` are deprecated and work only in builds with libGDSII.
  - `get_array_metadata` returns an `ArrayMetadata` named tuple (`x, y, z, w`, plus `.points`) from Meep 1.35; `return_pw=True` is deprecated there.
- A snapshot example that needs a newer feature can usually be rewritten with the older call; say which version the rewrite targets.
