# How To Do Things

The other reference files are organized by *topic* - what an object is, what its
properties mean, what goes wrong with it. This one is organized by *task*: you
know what you want to measure, and you need the order to do it in.

Each recipe is the minimum correct sequence plus the check that it worked. The
detail lives in the topic files; the point here is not to have to assemble the
order yourself.

- [Before any recipe](#before-any-recipe)
- [Use a shipped analysis group instead of hand-rolling](#use-a-shipped-analysis-group-instead-of-hand-rolling)
- [Transmission through a guided-mode device](#transmission-through-a-guided-mode-device)
- [Reflection and transmission of a periodic cell](#reflection-and-transmission-of-a-periodic-cell)
- [S-parameters between ports](#s-parameters-between-ports)
- [Absorbed power in a region](#absorbed-power-in-a-region)
- [Dipole emission: Purcell factor and radiated power](#dipole-emission-purcell-factor-and-radiated-power)
- [Far-field radiation pattern](#far-field-radiation-pattern)
- [Resonance wavelength and Q](#resonance-wavelength-and-q)
- [Sweep a parameter](#sweep-a-parameter)
- [Run a convergence study](#run-a-convergence-study)
- [Use your own n and k data](#use-your-own-n-and-k-data)
- [Run headless or on GPU](#run-headless-or-on-gpu)

## Before any recipe

Three habits that make every recipe below shorter:

1. **Copy the nearest file in `examples/`** rather than starting from an empty
   project. `waveguide_transmission.py` covers guided-mode devices,
   `periodic_grating.py` covers periodic cells and angled incidence,
   `dipole_farfield.py` covers emitters, symmetry and far field.
2. **Lint before you run**: `python scripts/lint_lumerical.py your_builder.py`.
   It catches wrong property names, wrong material strings, and `add*` commands
   called with keywords they do not accept.
3. **Never type a result key you have not listed.** `getresult("<obj>")` with one
   argument lists them, and `scripts/inspect_results.py <file.fsp>` lists them for
   a saved project; `references/tooling.md` says what each of its options fetches.
4. **Find the shipped example for the workload before writing physics yourself.**
   Lumerical ships a library of worked objects with a catalogue of descriptions and tags:

   ```text
   python scripts/lum_example.py search "<what you are measuring>"
   python scripts/lum_example.py inspect <script_ID>     # its actual setup and analysis scripts
   ```

   `inspect` prints the Lumerical script that does the physics - how the monitors
   are arranged and what maths runs on them. It is the fastest way to learn how a
   quantity is *supposed* to be measured, and it is Ansys's own answer, not a
   reconstruction. `search` and `show` read the catalog only. `inspect` opens a
   hidden Lumerical session and takes a license seat while it runs; it never
   solves, but it is still a session, so ask before running it.

## Use a shipped analysis group instead of hand-rolling

Before writing your own analysis, check whether Lumerical already ships one.
The object library (129 objects on 2026 R1) includes validated analysis
groups for most of the quantities people hand-roll badly.

```python
fdtd.eval("names = addobject;")     # NOT fdtd.addobject() - see below
print(fdtd.getv("names"))           # every script_ID in the installed library
fdtd.addobject("Qanalysis")         # adds that object to the project
```

`addobject()` called directly from Python raises
`LumApiError: 'Object ::model:: not found'`. It is in lumapi's constructor
allowlist, so the wrapper ends by calling `getObjectBySelection()`, and the
query form selects nothing. Go through `eval` + `getv` as above.

Analysis groups worth knowing about (`lum_example.py search` confirms each on
the installed release):

| `script_ID` | Gives you |
| --- | --- |
| `Qanalysis`, `lowQanalysis` | Resonance frequency and Q from a time signal |
| `mode_volume`, `mode_area` | Cavity mode volume, waveguide mode area |
| `pabs`, `pabs_adv` | Absorbed power density in a volume |
| `cross_section` | Scattering and absorption cross sections |
| `bandstructure` | Photonic band diagram |
| `quantum_efficiency` | Emitter quantum efficiency |
| `grating_s_params`, `grating_transmission` | Grating orders and S parameters |
| `directivity`, `scat_ff`, `scat_ff_radiation` | Directivity from a closed monitor box; scattered far field from a closed box |
| `power_dir` | Forward and backward power fractions through one monitor |
| `optical_force_MST`, `optical_force_volumetric` | Optical force |
| `trans_box` | Net transmission through a closed box |

An analysis group holds no results until its script runs: `runanalysis("<name>")`.
It does not re-run if it already has data - `clearanalysis` first if you changed
something.

**The `script_ID` is not always the object's name.** Of the analysis groups in
the 2026 R1 library, five come out under a different name, and
`runanalysis("pabs")` on the first of them fails:

| `addobject(...)` | creates an object named |
| --- | --- |
| `pabs` | `Pabs` |
| `bsdf` | `BSDF` |
| `grating_s_params` | `grating_s_parameters` |
| `change_index_ff` | `far_field_change_index` |
| `scat_ff_radiation` | `ff_radiation_plot` |

Read the name back rather than assuming it:

```python
fdtd.addobject("pabs")
fdtd.eval("groupscope('::model'); selectall(); nm = get('name', 1);")
name = fdtd.getv("nm")        # 'Pabs'
fdtd.runanalysis(name)
```

Their input properties are user-defined by the group's own script, so they sit on
no built-in object type. `scripts/lum_introspect.py` records them in the
generated name lists, so `scripts/lint_lumerical.py` recognises them and
`lum_docs.py props library:<script_ID>` lists them. The ones you are most
likely to configure:

| Group | Inputs |
| --- | --- |
| `Qanalysis` | `f min`, `f max`, `t start`, `nx`, `ny`, `nz`, `make plots` |
| `lowQanalysis` | `number resonances`, `start time`, `nx`, `ny`, `nz`, `make plots` |
| `mode_volume` | `calc type` |
| `bandstructure` | `f1`, `f2`, `max_band`, `n monitors`, `t_start` |
| `directivity` | `frequency`, `resolution theta`, `resolution phi`, `source window`, `inf gp`, `down sample`, `window ...` |
| `quantum_efficiency` | `dipole x/y/z`, `dipole span`, `structure x/y/z`, `structure span`, `use dipole box` |
| `optical_force_MST` | `sample per cycle`, `symm x`, `symm y`, `symm z` |
| `grating_s_params` | `angle theta`, `angle phi`, `polarization angle`, `propagation axis`, `start wavelength`, `stop wavelength`, ... |

`pabs`, `cross_section`, `trans_box` and `mode_area` take no inputs at all -
they read the monitors their setup script creates, so you place the group and
run it.

## Transmission through a guided-mode device

Shipped examples: `straight_wg, 90_bend_wg, y_splitter_wg, directional_coupler` - read one with
`python scripts/lum_example.py inspect straight_wg`.

1. Build geometry, then the solver region with PML on all sides.
2. `addmode()` for the input. Set `"injection axis"` **before** the transverse
   spans, then `"mode selection"`.
3. `adddftmonitor()` past the device for transmission; a second one **behind**
   the source plane for reflection.
4. Set `setglobalsource` wavelength range and `setglobalmonitor` frequency
   points once, not per object.
5. Run, then `transmission("<monitor>")` - already normalized to source power.

Check: R + T should approach 1 in a lossless device. If T exceeds 1, the monitor
is probably inside the source's near field. Copy `examples/waveguide_transmission.py`.

## Reflection and transmission of a periodic cell

Shipped examples: `blaze_grating, bragg_grating, grating_transmission` - read one with
`python scripts/lum_example.py inspect blaze_grating`.

1. Solver span in the periodic directions must equal the pitch **exactly** - no
   padding. `"x min bc"` / `"x max bc"` to `Periodic`, PML above and below.
2. `addplane()` above the stack, injecting down.
3. T monitor below the stack, R monitor **above the source plane**.
4. For non-normal incidence switch the in-plane boundaries to `Bloch`. A
   broadband source with Bloch boundaries sweeps angle with frequency, because
   the in-plane wavevector is fixed - use single frequencies or BFAST.

Check: R + T = 1 in a lossless stack, at every wavelength. Copy
`examples/periodic_grating.py`. Detail in `references/boundaries-symmetry.md`.

## S-parameters between ports

Shipped examples: `grating_s_params` - read one with
`python scripts/lum_example.py inspect grating_s_params`.

1. `addport()` per port. Order matters: `"injection axis"` first, then the
   transverse spans, then `"mode selection"`, then `updateportmodes`.
2. Select which port drives on the **group**, not the port:
   `setnamed("FDTD::ports", "source port", "opt1")`.
3. For the full matrix use the built-in sweep: `addsweep(3)`,
   `setsweep("s-parameter sweep", "name", "sparams")`, one
   `addsweepparameter` entry per port/mode, `runsweep("sparams")`.
4. `getsweepresult("sparams", "S parameters")`, or `exportsweep` to a `.dat`
   for INTERCONNECT.

For one excitation by hand, read `getresult("FDTD::ports::<name>",
"expansion for port monitor")` and use `.b` for a Forward port, `.a` for a
Backward one. Detail in `references/results.md` and
`references/sweeps-optimization.md`.

## Absorbed power in a region

Shipped examples: `pabs, pabs_adv, trans_box, cross_section` - read one with
`python scripts/lum_example.py inspect pabs`.

Two ways, and the right one depends on what you need:

- **Total absorbed power in a volume**: enclose it in a closed box of DFT
  monitors and take the *net inward* flux - sum the signed `transmission()` of
  the six faces with the outward faces negated. Or use the `trans_box` library
  object.
- **Spatially resolved absorption**: add the `pabs` or `pabs_adv` analysis group.
  It needs a field monitor plus an index monitor covering the same region,
  because absorbed power density needs both E and the imaginary index.

Check: absorbed power must be positive and no larger than the incident power.

## Dipole emission: Purcell factor and radiated power

Shipped examples: `quantum_efficiency, dipole_cloud` - read one with
`python scripts/lum_example.py inspect quantum_efficiency`.

1. `adddipole()` - bare, it does **not** accept `properties=`. Then `set()` each
   property in order.
2. Set `"record local field"` to 1, or `dipolepower()` will not work.
3. Enclose the emitter in a six-face DFT monitor box if the medium is dispersive.
4. After the run: `dipolepower(f)` is the power the dipole actually **injected**
   into the simulation; `sourcepower(f)` is what the same dipole would radiate in
   a homogeneous medium. Purcell factor (emission enhancement) is their ratio.
5. Injected is not radiated. In a lossless structure the two are equal; when
   anything absorbs, the power radiated to the far field is smaller, and their
   ratio is the radiative efficiency. Measure radiated power separately, with a
   closed monitor box outside the absorber or a far-field integral.

`dipolepower` is documented as unreliable for a dipole inside a lossy medium,
and noisy when the mesh step approaches lambda/1000 - use the monitor box in
those cases. Definitions of each ratio are in the "Far field" section of
`references/results.md`. Copy `examples/dipole_farfield.py`.

## Far-field radiation pattern

Shipped examples: `directivity, scat_ff, scat_ff_radiation, polarztn_ellipse` - read one with
`python scripts/lum_example.py inspect directivity`.

1. Near-field DFT monitor(s) around the emitter or aperture. Every face must sit
   in **one homogeneous medium** that continues to infinity beyond it.
2. `farfield3d("<monitor>", f, na, nb)` returns |E|^2. The second argument is
   the **index** of the frequency point, not a frequency, and it defaults to 1 -
   pass a vector for several.
3. `farfieldux` / `farfielduy` give the matching direction-cosine grids; compute
   them once and reuse for every frequency.
4. `farfield3dintegrate(E2, ux, uy, halfangle, theta0, phi0)` integrates over a
   cone. Multiply by `0.5*n*sqrt(eps0/mu0)` for power in watts.
5. Decide which ratio you are reporting, because the denominator is the whole
   answer:

   | Quantity | Ratio |
   | --- | --- |
   | Upper-hemisphere collection fraction | cone power / hemisphere power |
   | Extraction efficiency | cone power / injected power |
   | Directivity | `4*pi*U(theta, phi)` / power radiated over the **whole sphere** |

   Cone power over hemisphere power is a collection fraction, not a directivity.

For directivity, add the `directivity` analysis group: it projects a closed
six-monitor box and normalizes by the full far-field integral. It requires the
whole box to be in one homogeneous medium. With a substrate, one planar monitor
sees only half the sphere, so justify the denominator independently before
calling anything a directivity or an efficiency. Definitions, both cases and
the code are in the "Far field" section of `references/results.md`.

## Resonance wavelength and Q

Shipped examples: `Qanalysis, lowQanalysis, mode_volume, ring_resonator, hex_pc_cav` - read one with
`python scripts/lum_example.py inspect Qanalysis`.

Lumerical has no `Q` script command. Use the shipped analysis group:

1. Put a **time** monitor (`addtime`) inside the cavity, off any symmetry plane
   and away from a field node.
2. Excite with a short pulse - a dipole is usual - and choose the analysis group
   by how the run is expected to end. The catalog states the difference:
   `Qanalysis` is for fields that "decay very slowly", with Q "determined from
   the slope of the decaying envelope"; `lowQanalysis` is for fields that "decay
   completely by the end of the simulation", with Q from the FWHM of the
   resonant peaks.
3. `addobject("Qanalysis")` or `addobject("lowQanalysis")`, point it at the time
   monitor, `runanalysis`.

Check: the temporal evidence depends on the method. For `lowQanalysis` the
signal must have decayed before the run ended, so a run that stopped at the
`simulation time` ceiling truncates the spectrum and broadens the peak. For
`Qanalysis` a run that ends at the ceiling while still ringing is the normal
case; what matters is that the recorded window after the source has ended is
long enough for a clean exponential fit, and that Q stops changing when the
window is lengthened. How to tell how a run ended is in
`references/running.md`.

## Sweep a parameter

Default to an external Python loop rather than the built-in sweep object: you
get a manifest, a resume, and arbitrary analysis, and a crash costs one point
instead of the whole sweep.

1. Write `build(cfg, path)` that takes a config and writes one `.fsp`.
2. Loop over parameter values, building one project per point, recording the
   path and the parameter in a CSV manifest.
3. Run each project with the engine binary, recording from the log how each run
   ended (auto shutoff or the time ceiling), not just "completed successfully".
4. Extract into the manifest row, and skip rows already marked complete.

The built-in sweep is the right choice for S parameters only. Skeleton and the
built-in flow in `references/sweeps-optimization.md`.

## Run a convergence study

Sweep in this order, one knob at a time, and stop when the reported metric stops
moving by more than your tolerance:

1. Domain size and PML distance from the structure.
2. PML layers, then profile, if there is ripple or grazing incidence.
3. `"mesh accuracy"` globally (integer 1-8; 6, 10, 14, 18, 22, 26, 30, 34 cells
   per wavelength).
4. Local mesh override `dx`/`dy`/`dz`, geometrically spaced, not linearly.
5. Source and monitor placement.

Tie the tolerance to the physical or fabrication uncertainty, not a round
number. Checklist in `references/convergence-checklist.md`.

## Use your own n and k data

Shipped examples: `interpolation` - read one with
`python scripts/lum_example.py inspect interpolation`.

1. `addimport()`, then `set("name", ...)`.
2. `putv` the arrays as NumPy arrays (a Python list arrives as a cell, not a
   matrix): `n` is the complex refractive index, not permittivity (imaginary
   part is k), plus `x`, `y`, `z` in meters, uniformly spaced. `n` must be
   `NxMxP` or `NxMxPx3`, each dimension at least 2.
3. `importnk2(n, x, y, z)` inside `eval` - it reads script-workspace variables,
   so there is no clean Python form. It returns 1 on success; check it.
4. Set `"x span"` / `"y span"` / `"z span"` explicitly afterwards. The imported
   object's extent is set by the first and last sample coordinates, which is one
   voxel short if your coordinates are cell centers.

Check with an index monitor that the imported region is where and how big you
think. Detail in `references/geometry-materials.md`.

## Run headless or on GPU

1. Build and save the `.fsp` without running.
2. Launch the engine as a separate process:
   `fdtd-engine.exe -t 1 <project.fsp>`, adding `-gpu` for the GPU solver.
3. The engine writes `<stem>_p0.log` next to the project. Read three things
   from it separately: `Simulation completed successfully` says the engine
   finished; `Early termination of simulation, the autoshutoff criteria are
   satisfied.` says the fields decayed to `auto shutoff min`, while a run that
   reached the `simulation time` ceiling needs its own decay evidence; neither
   says the reported metric is converged.
4. Give each concurrent engine process its own `APPDATA` directory, or they
   fight over Ansys settings.

GPU silently ignores DFT monitor apodization and rejects 2D regions and TFSF
sources - grep the log for `Warning: GPU simulation`. Full command lines, the
log parser, and resource configuration in `references/running.md`.
