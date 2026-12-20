# Meep Implementation Workflows

For new solver behavior, start from the closest tutorial or an existing project pattern that fits the installed Meep. For local fixes, audit only the affected behavior and reuse verified evidence. The code below shows patterns; it is not permission to run them: follow the workspace's rules on running simulations. Before any run, set a time ceiling and a resource budget; a run that stops at its ceiling is unconverged. Check that the decay probe samples the field that matters for the target metric.

## Workflow 1: Minimal Valid Simulation

Use this for any new setup before adding complexity.

```python
import meep as mp

cell = mp.Vector3(16, 8, 0)
geometry = []
sources = [
    mp.Source(
        src=mp.GaussianSource(frequency=0.15, fwidth=0.1),
        component=mp.Ez,
        center=mp.Vector3(-6, 0, 0),
    )
]
boundary_layers = [mp.PML(1.0)]

sim = mp.Simulation(
    cell_size=cell,
    geometry=geometry,
    sources=sources,
    boundary_layers=boundary_layers,
    resolution=20,
)


class UnconvergedRun(RuntimeError):
    """The run reached its Meep-time ceiling before the fields decayed."""


def run_to_decay(sim, probe_pt, max_time, component=mp.Ez, dt=50, decay_by=1e-8, on_ceiling="raise"):
    """Run until the probe field has decayed after the sources end, or until a Meep-time ceiling.

    Returns "decayed". At the ceiling it raises UnconvergedRun, so no later line
    can compute spectra from that run by accident. Pass on_ceiling="return" to
    get "time_ceiling" back instead; the caller must then handle it.
    """
    decayed = mp.stop_when_fields_decayed(dt, component, probe_pt, decay_by)
    state = {"decayed": False}

    def stop(s):
        # The ceiling counts at any time and wins a tie. Below it, the decay test runs on
        # every step (it follows the field maximum) but counts only after the sources end.
        if s.meep_time() >= max_time:
            return True
        if decayed(s) and s.round_time() >= s.fields.last_source_time():
            state["decayed"] = True
        return state["decayed"]

    sim.run(until=stop)
    if state["decayed"]:
        return "decayed"
    if on_ceiling == "raise":
        raise UnconvergedRun(
            f"fields had not decayed by {decay_by:g} at the Meep-time ceiling {max_time:g}"
        )
    return "time_ceiling"


stop_reason = run_to_decay(sim, probe_pt=mp.Vector3(), max_time=2000)
```

`run_to_decay` is reused by the workflows below. `max_time` is total Meep time since the fields started (source included), taken from the run's budget. A run that reaches the ceiling is unconverged: the helper raises `UnconvergedRun`, so a script stops there instead of going on to compute spectra, far fields, or mode coefficients from it. Record the failure; do not catch the exception just to obtain numbers. For a deliberate diagnostic look at an unconverged run, pass `on_ceiling="return"`, test for `"time_ceiling"`, and label everything derived from that run as unconverged.

The helper passes one callable to `until`, not to `until_after_sources`. Under `until_after_sources` no condition can end the run before the last source turns off, so a ceiling placed there does not cap the run, and a `ContinuousSource` never turns off. Inside the callable the decay test counts only once `round_time()` has reached `fields.last_source_time()`, the rule `until_after_sources` applies, while the ceiling counts at any time and is checked first, so a run that reaches it is reported as unconverged even if the decay test would have passed on that step; the flag records which of the two ended the run. The same code works on every Meep version. A run whose sources never end cannot decay: give it a fixed duration (`until=<time>`) and judge the steady state another way. Other ways to stop a run:

- `until` and `until_after_sources` accept a list of conditions and stop at the first that fires; `until_after_sources=[decayed, 500]` means decayed, or 500 time units after the sources end. Lists need Meep 1.35.1 or newer: before that, `until_after_sources` looks its entries up through a late-bound loop index, so a mixed list calls the wrong entry or fails.
- `mp.stop_when_dft_decayed(tol, minimum_run_time, maximum_run_time)` follows every DFT monitor instead of one probe point, and `mp.stop_when_flux_decayed(flux, tol, minimum_run_time, maximum_run_time)` follows one flux monitor (Meep 1.34 or newer; it has no entry in the reference page, so read it with `symbol stop_when_flux_decayed`). Both carry their own ceiling and return normally when it ends the run: compare `sim.meep_time()` with `maximum_run_time` afterwards and treat a hit as unconverged. Their `maximum_run_time` is total time since the fields started, not time after the sources, and under `until_after_sources` it still cannot end the run before the sources do: set it well past the end of the sources.
- `mp.stop_after_walltime(t)` is a wall-clock condition for `until`; `t` is in seconds.

Then add one feature at a time (monitors, symmetry, custom materials, MPI).

## Workflow 2: Reflectance / Transmittance Spectrum

Use two simulations that differ only in the scatterer. The steps match the numbered comments in the code.

1. Reference run: same cell, source, PML, resolution, and monitors, without the scatterer. It must end by decay; a reference that reaches its time ceiling stops the workflow.
2. Save the incident spectrum and the reflection-monitor fields (`get_flux_data`), and require a finite, positive incident peak.
3. Build the scattering simulation: a second `mp.Simulation` whose geometry contains the scatterer, with identical monitors.
4. Load the negated incident fields into its reflection monitor (`load_minus_flux_data`) before any time stepping, then run. This run must end by decay too.
5. Reject frequency bins where the incident spectrum is weak, zero, or non-finite, then divide.

```python
import meep as mp
import numpy as np

fcen, df, nfreq = 0.15, 0.1, 100       # Meep frequency f, not 2*pi*f
sx, sy, dpml, w = 16, 8, 1.0, 1.0      # lengths in the chosen unit
resolution = 20
max_time = 2000                        # Meep-time ceiling from the run's budget
core = mp.Medium(epsilon=12)

src_x = -0.5 * sx + dpml + 0.5
refl_pt = mp.Vector3(src_x + 1.0, 0, 0)            # between source and scatterer
tran_pt = mp.Vector3(0.5 * sx - dpml - 0.5, 0, 0)  # beyond the scatterer, outside PML
mon_size = mp.Vector3(0, 2 * w, 0)


def make_sim(structure, **sim_kwargs):
    """Everything is shared by both runs except the scatterer."""
    geometry = [mp.Block(mp.Vector3(mp.inf, w, mp.inf), center=mp.Vector3(), material=core)]
    if structure:
        geometry.append(mp.Block(mp.Vector3(1, 3, mp.inf), center=mp.Vector3(), material=core))
    sources = [
        mp.Source(
            mp.GaussianSource(fcen, fwidth=df),
            component=mp.Ez,
            center=mp.Vector3(src_x, 0, 0),
            size=mp.Vector3(0, w, 0),
        )
    ]
    return mp.Simulation(
        cell_size=mp.Vector3(sx, sy, 0),
        geometry=geometry,
        sources=sources,
        boundary_layers=[mp.PML(dpml)],
        resolution=resolution,
        **sim_kwargs,
    )


def add_monitors(sim):
    refl = sim.add_flux(fcen, df, nfreq, mp.FluxRegion(center=refl_pt, size=mon_size))
    tran = sim.add_flux(fcen, df, nfreq, mp.FluxRegion(center=tran_pt, size=mon_size))
    return refl, tran


# 1. Reference run without the scatterer. run_to_decay (Workflow 1) raises
#    UnconvergedRun at the time ceiling, so nothing below runs on a failed reference.
ref_sim = make_sim(structure=False)
ref_refl, ref_tran = add_monitors(ref_sim)
ref_stop = run_to_decay(ref_sim, probe_pt=tran_pt, max_time=max_time)

# 2. Save the incident spectrum and the reflection-monitor fields
freqs = np.array(mp.get_flux_freqs(ref_tran))
incident = np.array(mp.get_fluxes(ref_tran), dtype=float)
incident_refl_data = ref_sim.get_flux_data(ref_refl)
finite_incident = np.abs(incident[np.isfinite(incident)])
peak = float(finite_incident.max()) if finite_incident.size else 0.0
if not peak > 0:
    raise RuntimeError(
        "incident spectrum has no finite positive peak: "
        "check the source, the monitor position, and the frequency range"
    )

# 3. Scattering simulation: new Simulation with the scatterer, identical monitors
sim = make_sim(structure=True)
refl, tran = add_monitors(sim)

# 4. Subtract the incident fields at the reflection monitor, then run.
#    An unconverged scattering run raises here; R and T are not computed from it.
sim.load_minus_flux_data(refl, incident_refl_data)
stop = run_to_decay(sim, probe_pt=tran_pt, max_time=max_time)

# 5. Reject weak, zero, and non-finite bins, then normalize
refl_flux = np.array(mp.get_fluxes(refl), dtype=float)
tran_flux = np.array(mp.get_fluxes(tran), dtype=float)
min_fraction = 1e-3                    # of the incident peak; state the threshold used
usable = (
    np.isfinite(incident) & np.isfinite(refl_flux) & np.isfinite(tran_flux)
    & (incident != 0)
    & (np.abs(incident) >= min_fraction * peak)
)
safe_incident = np.where(usable, incident, 1.0)
R = np.where(usable, -refl_flux / safe_incident, np.nan)
T = np.where(usable, tran_flux / safe_incident, np.nan)
print(f"stops: {ref_stop}, {stop}; rejected bins: {int((~usable).sum())} of {nfreq}")
```

Notes:

- `reset_meep()` clears the fields, structure, and monitors of a `Simulation`; it does not add the scatterer. The scattering run needs its own geometry, as in step 3. Running the reference geometry twice returns a plausible `R ~ 0`, `T ~ 1`.
- Only the geometry may differ between the runs: same cell, resolution, PML, source, monitor regions, and frequency grid.
- Saved flux data loads only into a simulation with the same cell and flux-region dimensions, the same number of MPI processes, and the same chunk layout (`Simulation.load_flux_data`). Use one process count for both runs. With `split_chunks_evenly=False` the partition is work-based and can differ between the two geometries, so pass `split_chunks_evenly=False` to the reference and build the second simulation with `make_sim(structure=True, chunk_layout=ref_sim)` (`Load and Dump Chunk Layout` in `doc/docs/Python_User_Interface.md`); do not reset `ref_sim` before the second simulation is initialized (its first `add_flux`).
- Flux is counted in the positive coordinate direction, so reflected power at `refl_pt` is negative: hence `-refl_flux`.
- `1 - R - T` is the power leaving by other channels (radiation, absorption); it is zero only when there are none. Values below 0 or above 1 beyond tolerance point to weak bins, a run that hit its ceiling, or mismatched runs.
- Neither run may stop at its time ceiling. The reference is checked before its fluxes are read, so no scattering run is built on an unconverged or empty incident spectrum, and an unconverged scattering run raises before `R` and `T` exist. A spectrum from a run that had not decayed is a truncated Fourier transform and stays finite and plausible, so nothing else would flag it.
- A relative threshold alone accepts every bin of an all-zero incident spectrum (`0 >= 1e-3 * 0`). That is why step 2 requires a positive finite peak and step 5 excludes zero and non-finite bins by name.
- For Fourier spectra, prefer pulsed sources (`GaussianSource`) and enough runtime for decay. Report both stop reasons, the threshold, and the rejected-bin count with the spectrum.

## Workflow 3: Resonance Extraction With Harminv

Use this for cavity mode frequencies and Q.

```python
h = mp.Harminv(mp.Ez, mp.Vector3(), fcen, df)
sim.run(mp.after_sources(h), until_after_sources=200)   # fixed duration: this is the time ceiling
for mode in h.modes:
    print(mode.freq, mode.Q, mode.err)
```

Rules:

- Wrap Harminv with `mp.after_sources(...)`.
- Place probe point away from expected nodal planes.
- If no modes found, extend runtime and narrow source bandwidth.
- A fixed `until_after_sources` time is not a decay test: an `err` much larger than `abs(mode.decay)` means `Q` is not trustworthy; repeat with a longer window before quoting it.

## Workflow 4: Near-To-Far Field

Use this when user needs radiation patterns or far-field metrics.

Prerequisites (`doc/docs/Python_User_Interface.md`, "Near-to-Far-Field Spectra"):

- Every near surface lies in one homogeneous material with isotropic permittivity and permeability, and outside the PML.
- The near surface and all far points lie in a single homogeneous, non-periodic 2d, 3d, or cylindrical region. A substrate, interface, or second scatterer between the near surface and a far point violates this; the transform then needs a different method or a different near surface.
- The regions form a closed surface around the radiating content, or at least capture all radiation heading toward the far points. Each region carries `weight=+1` or `-1` for the outward normal relative to the positive coordinate direction.
- Far fields carry Fourier-transform units; use ratios or normalized patterns, not absolute values.

```python
n2f = sim.add_near2far(
    fcen, df, nfreq,
    mp.Near2FarRegion(center=..., size=..., weight=+1),
    mp.Near2FarRegion(center=..., size=..., weight=-1),
)

stop_reason = run_to_decay(sim, probe_pt=probe_pt, max_time=max_time)   # Workflow 1; raises if unconverged
far = sim.get_farfields(n2f, resolution=..., where=mp.Volume(center=..., size=...))
```

Rules:

- Keep near-field monitors away from PML and inside the homogeneous region named above.
- Validate against a larger near-field box if results are sensitive.
- Near-to-far data saved in one run and loaded into another (`get_near2far_data`, `load_minus_near2far_data`) follow the same process-count and chunk-layout rule as flux data in Workflow 2.

## Workflow 5: Mode Decomposition / S-Parameters

Use when user asks for mode amplitudes, coupling, or S-parameters.

```python
mon = sim.add_mode_monitor(
    fcen, df, nfreq,
    mp.ModeRegion(center=mode_plane_center, size=mode_plane_size)
)

stop_reason = run_to_decay(sim, probe_pt=probe_pt, max_time=max_time)   # Workflow 1; raises if unconverged
res = sim.get_eigenmode_coefficients(mon, [1], eig_parity=mp.NO_PARITY)
forward, backward = res.alpha[0, :, 0], res.alpha[0, :, 1]   # (band, frequency, direction)
```

Rules:

- `alpha` has shape (`len(bands)`, `nfreq`, 2); the last index is forward/backward relative to the sign of the mode's propagation constant. Normalize by the incident-mode coefficient from a reference run; band numbering starts at 1.
- Choose correct monitor orientation and region for guided mode basis.
- Use `eig_parity` consistent with symmetry assumptions.
- Validate that mode order/band index matches the intended physical mode.

## Workflow 6: Frequency-Domain Solver

Use when user wants a single-frequency steady-state response and time stepping is too slow.

```python
sim = mp.Simulation(..., force_complex_fields=True)
sim.init_sim()
sim.solve_cw(tol=1e-8, maxiters=10000, L=2)
```

Rules:

- Requires `ContinuousSource`.
- Requires `force_complex_fields=True`.
- Not for Lorentz-Drude dispersive media in the built-in frequency-domain solver.

## Workflow 7: Adjoint Optimization

Use for gradient-based inverse design with `meep.adjoint`. The reference page has no entry for this module: read signatures with `symbol <name>` (for example `OptimizationProblem`, `EigenmodeCoefficient`, `FourierFields`, `Near2FarFields`, `LDOS`, `DesignRegion`, `conic_filter`, `tanh_projection`), which prints them from `doc/python/adjoint/`.

```python
import meep as mp
import meep.adjoint as mpa
import numpy as np
from autograd import numpy as npa

design = mp.MaterialGrid(mp.Vector3(nx, ny), low_medium, high_medium, weights=np.full((nx, ny), 0.5))
region = mpa.DesignRegion(design, volume=mp.Volume(center=mp.Vector3(), size=design_size))
geometry = [*fixed_geometry, mp.Block(center=region.center, size=region.size, material=design)]
sim = mp.Simulation(
    cell_size=cell,
    geometry=geometry,
    sources=sources,
    boundary_layers=[mp.PML(dpml)],
    resolution=resolution,
)

transmitted = mpa.EigenmodeCoefficient(sim, mp.Volume(center=out_pt, size=out_size), mode=1)


def objective(t):
    return npa.mean(npa.abs(t) ** 2)   # one number from all frequencies; autograd's numpy


run_end_times = []                     # Meep time at the end of every run the problem makes


def record_end(s):
    run_end_times.append(s.meep_time())


def require_converged_runs():
    if max(run_end_times) >= max_time:
        raise RuntimeError(f"a run reached maximum_run_time={max_time:g}: its result is unconverged")


opt = mpa.OptimizationProblem(
    simulation=sim,
    objective_functions=[objective],
    objective_arguments=[transmitted],
    design_regions=[region],
    frequencies=frequencies,
    maximum_run_time=max_time,         # Meep-time ceiling of each forward and adjoint run
    step_funcs=[mp.at_end(record_end)],
)

weights = np.full(nx * ny, 0.5)
value, gradient = opt([weights])       # one forward run, then one adjoint run per objective
require_converged_runs()

# Gradient check before optimizing: two more forward runs per sampled weight, each
# from a fresh copy of the original weights.
db = 1e-4
interior = np.flatnonzero((weights >= db) & (weights <= 1 - db))   # MaterialGrid clips weights to [0, 1]
if interior.size == 0:
    raise RuntimeError("no design weight lies at least db inside [0, 1]: nothing to check")
idx = np.random.default_rng(0).choice(interior, size=min(5, interior.size), replace=False)
fd = []
for k in idx:
    values = []
    for step in (db, -db):
        w = weights.copy()
        w[k] += step
        values.append(np.asarray(opt([w], need_gradient=False)[0]))   # a forward run only
    fd.append((values[0] - values[1]) / (2 * db))
fd = np.array(fd)
opt.update_design([weights])           # hand the original weights back
require_converged_runs()
adjoint = np.asarray(gradient).reshape(weights.size, -1)   # (weights, frequencies), axes of length 1 restored
if np.ndim(value) == 0:
    adjoint = adjoint.sum(axis=1)      # one number from all frequencies: sum the columns
print(np.column_stack([fd, adjoint[idx]]))
```

Rules:

- Every objective function takes all objective quantities as arguments, in the order of `objective_arguments`, and is written with `autograd.numpy`.
- `opt([weights])` returns `(f0, gradient)`. Singleton levels are dropped: with one objective and one design region the gradient is one array, `squeeze`d, so every axis of length one disappears: with one frequency it is 1d over the weights, with one weight 1d over the frequencies, with both a single number. `reshape(weights.size, -1)` restores (weights, frequencies), as the code does. Read `symbol OptimizationProblem.__call__` before indexing it.
- With several frequencies, column `k` of the gradient is the part that comes through frequency `k`. For an objective that returns one number, such as the mean above, the gradient is the sum of the columns. For an objective that returns one value per frequency, each computed from that frequency alone, column `k` is the gradient of value `k`.
- The gradient is with respect to the weights handed to `opt`. When a filter or projection (`mpa.conic_filter`, `mpa.tanh_projection`) maps optimizer variables to those weights, backpropagate through that mapping, as the tutorial does with `tensor_jacobian_product`.
- Check the gradient before optimizing, as the code does, and budget those runs: two forward runs per sampled weight, through `opt([w], need_gradient=False)`, which sets the design and runs no adjoint. Each central difference of the objective's own output starts from a fresh copy of the original weights, at a weight at least `db` from 0 and 1 (`MaterialGrid` clips weights to [0, 1]), and is compared with the adjoint gradient reduced the same way at the same indices. The built-in `opt.calculate_fd_gradient(num_gradients=5, db=1e-4)` does not restore the design between samples: each sample starts from the weights the earlier ones left shifted by `db`, the last shift stays in place, and with an `LDOS` objective its runs stop on `mp.stop_when_energy_decayed` with no ceiling.
- Every forward and adjoint run, including the forward runs of the gradient check, stops on `mp.stop_when_dft_decayed`, called under `until_after_sources` with the problem's `decay_by`, `minimum_run_time`, and `maximum_run_time`. Each run starts its clock at zero (`reset_meep()` before each forward run, `restart_fields()` before each adjoint run), so the ceiling applies per run, and a run that reaches it returns normally. `opt.sim.meep_time()` afterwards shows only the last run; the code passes an `mp.at_end` step function that records the end of every run, and treats any run that reached the ceiling as unconverged. If the sources end after `maximum_run_time`, every run ends with the sources and its decay is never tested; the same check reports that. If the installed `OptimizationProblem` has no `step_funcs` parameter (`symbol OptimizationProblem`), run the two halves separately, `opt([weights], need_gradient=False)` and then `opt(need_value=False)`, and read `opt.sim.meep_time()` after each; with several objectives that shows only the last adjoint run.
- Normalize by a reference run as in Workflow 2 or 5; pass the saved incident fields to a reflection monitor through `subtracted_dft_fields`.
- The release notes list fixes to adjoint gradients (parallel runs, `MaterialGrid` smoothing in 3d). On an older installed Meep read `python scripts/meep_docs.py news --since <installed version>` first.

Complete scripts: `doc/python/examples/adjoint_optimization/`. Tutorial: `doc/docs/Python_Tutorials/Adjoint_Solver.md`.

## Workflow 8: Convergence And Validation

Establish or reuse applicable evidence before final scientific claims. Plan any new runs under the workspace's rules on running simulations; do not run this sequence for unrelated edits.

1. Refine `resolution` using a budgeted sequence and explicit metric tolerance.
2. Increase PML thickness (often 2x).
3. Increase runtime or tighten `decay_by`.
4. Confirm key scalar outputs change less than tolerance.
5. Re-check with and without optional symmetry assumptions when feasible.
