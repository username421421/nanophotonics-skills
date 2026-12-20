# Getting Numbers Out Of A Solved Project

How to read results from a solved `.fsp` without guessing a single key name, and how to
know what the returned array actually means.

Sources, in order of authority: the installed `docs.json` (Ansys's own reference text for
each script command), the installed `api/python/lumapi.py` (the code that actually performs
the conversion), and `references/generated/fdtd-objects.json` (what the application itself
reports through `getnamed` / `getresult`). Anything not traceable to one of those is marked
unverified in place, with the command to confirm it yourself.

- [Discovery first](#discovery-first) - establish unknown keys and preserve known dataset contracts
- [Dataset anatomy](#dataset-anatomy) - `Lumerical_dataset`, parameters, attributes, exact shapes
- [The squeeze trap](#the-squeeze-trap) - singleton dimensions carry meaning
- [transmission, sourcepower, dipolepower](#transmission-sourcepower-dipolepower) - what each is normalized to
- [Mode expansion monitors](#mode-expansion-monitors) - forward and backward power
- [Ports and S parameters](#ports-and-s-parameters) - `.a` / `.b`, sweep flow, `.dat` layout
- [Far field](#far-field) - the `farfield*` family, quantity definitions, collection fraction and directivity
- [Python to Lumerical bridge](#python-to-lumerical-bridge) - `putv` / `getv` / `eval`
- [Troubleshooting](#troubleshooting) - symptom, cause, fix

## Discovery First

Three calls, three different jobs:

| Call | Returns |
| --- | --- |
| `getresult("obj")` (one argument) | A **newline-separated string** of every result name on that object |
| `getresult("obj", "name")` | That result as a dataset (a Python `dict`) |
| `getdata("obj", "field")` | One raw array, e.g. `Ex`, `f` - no dataset wrapper, no metadata |

The one-argument form is the primitive everything else rests on. `lumapi.py` itself relies on
it: `SimObjectResults.__getattr__` does `gparent.getresult(self._parent()._id.name).split("\n")`.
`getdata()` with **no** arguments "Returns names of all objects with
data" per its reference text, which is how you enumerate objects in the first place.

Reuse known keys and axes when their evidence remains applicable. For unknown
structure, list result names first and fetch only needed datasets. The loop below
is an optional full inspection for a small project: it transfers every fetched
array and may evaluate analysis results. Assess the cost and ask before running
it on a large project:


```python
for obj in filter(None, (o.strip() for o in fdtd.getdata().split("\n"))):
    for name in filter(None, (n.strip() for n in fdtd.getresult(obj).split("\n"))):
        try:
            r = fdtd.getresult(obj, name)
        except Exception as exc:          # not every listed name is fetchable - see below
            print(obj, "|", name, "| NOT FETCHABLE:", exc)
            continue
        print(obj, "|", name, "|",
              {k: np.shape(v) for k, v in r.items()} if isinstance(r, dict) else np.shape(r))
```

Keep the resulting schema with the analysis so compatible follow-up edits can reuse it.

**The one-argument listing is not a list of fetchable names.** It mixes real
result names with member names of the datasets inside them, so a name taken
straight from the listing can still raise. On a `DipoleSource`, for example,
`getresult("source")` lists `x`, `y`, `z` and `time0` among its names, and
`getresult("source", "x")` then fails with

```text
LumApiError: "Can not find result 'x' in the result provider 'source'"
```

because `x` is a key of that source's `fields` dataset, not a result in its own
right. That is why the loop above needs the `try`. When a name fails, find the
dataset that owns it and index the key instead.

`scripts/inspect_results.py <file.fsp>` does the same thing properly: it walks the object tree
with `groupscope("::model")` so it also reaches objects `getdata()` omits - ports live at
`FDTD::ports::<name>`, analysis groups at `<group>::<child>`. Listing names is cheap. Reporting
the `Lumerical_dataset` metadata, dtype and shape of a result means fetching it, and a fetch
transfers the arrays even though their contents are never printed. List first, then fetch
only the results you need; [tooling.md](tooling.md) documents the selectors and what each
one transfers.

Guards that cost nothing:

- `haveresult("name")` returns 1/0 for "has any result"; `haveresult("name", "data")` for one
  specific result. `havedata` is the same check for the `getdata` side.
- Check a name against the listing as a whole name. The listing is one newline-separated
  string, so `"T" in listing` is also true for a result called `T_total`:

  ```python
  def require_result(fdtd, object_name, result_name):
      available = [name.strip() for name in fdtd.getresult(object_name).split("\n") if name.strip()]
      if result_name not in available:
          raise RuntimeError(f"{object_name!r} has no result {result_name!r}; available={available}")
      return fdtd.getresult(object_name, result_name)
  ```
- Result names **change between layout and analysis mode**. In layout the installed
  application reports only the pre-computable ones - a `Port` object lists `neff`,
  `mode profiles`, `loss`, `TE polarization fraction`, `source neff`, `source mode`,
  `source loss`, `source TE polarization fraction`, and a `DFTMonitor` lists none at all. `T`,
  `E`, `H`, `P` and `expansion for ...` only exist after a run.
- An analysis group holds no results until its script has run: `runanalysis("<group>")`. Its
  reference text warns that "Scripts that already have data are not re-run; to re-run a
  script, first clear data using `clearanalysis`" - so if you change a property on the group
  and the numbers do not move, you are reading the previous run's cache.

Verified result names on solver and source objects (from
`references/generated/fdtd-objects.json`, listed in layout mode):

| Object type | `add*` command | Result names |
| --- | --- | --- |
| `FDTD` | `addfdtd` | `x`, `y`, `z`, `status` |
| `ModeSource` | `addmode` | `neff`, `mode profile`, `loss`, `TE polarization fraction` |
| `ModeExpansionMonitor` | `addmodeexpansion` | `neff`, `mode profiles`, `loss`, `TE polarization fraction` |
| `Port` | `addport` | `neff`, `mode profiles`, `loss`, `TE polarization fraction`, `source neff`, `source mode`, `source loss`, `source TE polarization fraction` |
| `IndexMonitor` | `addindex` | `index preview`, `index`, `surface conductivity preview` |
| `PlaneSource` / `GaussianSource` | `addplane` / `addgaussian` | `fields`, `index` |

Note `mode profile` (singular) on a mode source versus `mode profiles` (plural) on a port and
on a mode expansion monitor. That single character is a real `LumApiError`.

## Dataset Anatomy

`getresult(obj, name)` returns a `dict`. Alongside the data keys it carries one metadata key,
`"Lumerical_dataset"`, itself a dict. `GetTranslator.applyLumDatasetConventions` in
`lumapi.py` reads it and dispatches on `metaData.get("geometry", None)`:

| `"geometry"` value | Translator | Result shape for each attribute |
| --- | --- | --- |
| absent | `MatrixDatasetTranslator` | `[*parameters, ncomponents]`, trailing singleton component dimension **removed** |
| `"rectilinear"` | `RectilinearDatasetTranslator` | `[nx, ny, nz, *parameters, ncomponents]`, trailing singleton **removed** |
| `"unstructured"` | `UnstructuredDatasetTranslator` | `[npoints, *parameters, ncomponents]`, trailing singleton **kept** |

The asymmetry on the last column is in the source, not a typo: `RectilinearDatasetTranslator`
passes `removeScalarDim = True` and `UnstructuredDatasetTranslator` passes
`removeScalarDim = False`.

Inside `"Lumerical_dataset"`:

- `"attributes"` - the names of the data arrays that get reshaped. Everything else in the dict
  is passed through untouched.
- `"parameters"` - a **list of lists**. Each entry is one parameter dimension, and only its
  first element is used to size that dimension:
  `paramShape.append((d[param[0]]).size ...)`. A frequency axis commonly
  appears as `["lambda", "f"]`, meaning the dataset carries both `lambda` and `f` arrays for
  one dimension. Read `d["Lumerical_dataset"]["parameters"]` rather than assuming the order.
- `"cell_attributes"` - unstructured only; reshaped to `[ncell, ncomp]`.
- `"geometry"` - the dispatch key above. A rectilinear dataset also carries `x`, `y`, `z`;
  geometry shape is literally `[d["x"].size, d["y"].size, d["z"].size]`.

Concrete shapes, `nf` = number of frequency points:

| Source | Geometry | `E` shape | Notes |
| --- | --- | --- | --- |
| 2D DFT monitor, Z-normal, `nx` by `ny` | rectilinear | `(nx, ny, 1, nf, 3)` | the `1` is `z`; the `3` is Ex/Ey/Ez |
| 3D DFT monitor | rectilinear | `(nx, ny, nz, nf, 3)` | |
| Line monitor along x | rectilinear | `(nx, 1, 1, nf, 3)` | two singletons, not one |
| Point monitor | rectilinear | `(1, 1, 1, nf, 3)` | |
| `T` from a power monitor | matrix | `(nf,)` | one parameter, one component, singleton dropped |

The `T` result of a power monitor is a dict with a `"lambda"` key next to the `"T"` key.
Confirm both keys with `print(fdtd.getresult("<monitor>"))` before indexing; the
extraction then looks like this:

```python
result = fdtd.getresult(monitor_name, "T")
wavelength_um = np.asarray(result["lambda"]).astype(float).squeeze().reshape(-1) / 1e-6
transmission = np.abs(np.real(np.asarray(result["T"]).astype(float).squeeze().reshape(-1)))
```

The `np.real(...)` is not superstition: transmission can come back with a small imaginary
numerical residue, so drop it explicitly. The `np.abs(...)` is a separate decision. It is
right for a monitor whose sign convention you know (a reflection monitor behind the source
reports negative `T`), and wrong as a reflex, because it hides power flowing the wrong way.

`getdata` skips all of this. `getdata("monitor", "Ex")` is one raw Fortran-ordered array and
`getdata("monitor", "f")` is the frequency vector in Hz - no `Lumerical_dataset`, no
reshaping, no `lambda`. Use it when you want exactly one array and want it fast; use
`getresult` when you want the axes to come with it.

Two `getdata` arguments worth knowing: the optional third `option` argument defaults to **2**,
which unfolds data across symmetric/antisymmetric boundaries at `x min`, `y min`, `z min`.
`option = 1` returns the folded quarter/half. `transmission` and `sourcepower` take the same
`option` argument with the same default.

## The Squeeze Trap

**Symptom:** code that worked on a 3D monitor silently produces a transposed or wrong-axis map
on a 2D one, or `field[:, :, 0, fi, :]` raises `IndexError` after a refactor.

**Cause:** the singleton dimensions are the only record of what kind of monitor produced the
data. A point monitor, a line monitor, a plane monitor and a volume monitor all return
rectilinear `[nx, ny, nz, nf, ncomp]`; the difference is which of the first three is 1.
`np.squeeze` deletes that information, and after squeezing `(nx, ny, 1, nf, 3)` and
`(nx, 1, nz, nf, 3)` are both `(nx, ny_or_nz, nf, 3)` with no way to tell which axis survived.

**Fix:** index explicitly against the coordinate arrays that came with the dataset, and only
squeeze axes you have just checked are length 1.

```python
r = fdtd.getresult("field_xy", "E")
nx, ny, nz = r["x"].size, r["y"].size, r["z"].size
E = r["E"]                                  # (nx, ny, nz, nf, 3)
assert E.shape[:3] == (nx, ny, nz)          # fails loudly instead of silently transposing
plane = E[:, :, nz // 2, fi, :]             # (nx, ny, 3) - deliberate, not accidental
```

The defensive version walks trailing axes with `np.take`, then asserts
`field_mag.shape == (len(x_um), len(y_um))` and transposes only if the array came back
`(ny, nx)`. That assert is what turns a wrong plot into an exception.

Related shape-mover: the DFT monitor property `"spatial interpolation"` controls whether the
field components are interpolated onto a common grid or left on their native Yee positions.
Change it and the returned grid changes with it. The property name is verified on
`adddftmonitor`, `addindex`, `addmovie`, `addpower`, `addprofile` and `addtime`; its allowed
values are unverified - read them with `fdtd.getnamed("<monitor>", "spatial interpolation")`.

## transmission, sourcepower, dipolepower

`transmission("mname")` returns "the amount of power transmitted through power monitors and
profile monitors, **normalized to the source power**. A value of 0.3 means that 30% the optical
power injected by the source passed through the monitor. Negative values mean the power is
flowing in the negative direction." It requires that the normal axis be obvious from the
monitor's shape, so it works on 2D monitors, not on a volume. Its reference text also states
that "the normalization state (`cwnorm` or `nonorm`) does not affect the result because of the
source power normalization" - so flipping normalization state will not fix a bad `T`.

`sourcepower(f)` is the denominator, at the frequency vector `f` **in Hz**. Facts from its
reference text that decide whether your `T` is trustworthy:

- For non-dipole sources it is the Poynting flux through the source's injection plane.
- With multiple sources, `sourcepower(f)` returns the **sum over all sources**. Pass the third
  argument, `sourcepower(f, option, name)`, for one source's spectrum.
- In 3D, units are Watts under `cwnorm` and Watts/Hertz^2 under `nonorm`.
- For a **dipole**, `sourcepower` returns "the power the dipole source would radiate in a
  homogeneous medium", not what it actually radiated.

`dipolepower(f)` is the one that returns what a dipole actually injected, "equivalent to
measuring the power transmitted out of a small box surrounding the dipole". Two limits stated
in its reference: results are **not reliable** for a dipole inside a medium with non-zero
imaginary index, and numerical error becomes noticeable when the mesh step approaches
lambda/1000 - in both cases measure with a box of monitors instead. That measurement is a
signed flux sum over the six faces:

```python
net = (fdtd.transmission("box_x2") - fdtd.transmission("box_x1")
     + fdtd.transmission("box_y2") - fdtd.transmission("box_y1")
     + fdtd.transmission("box_z2") - fdtd.transmission("box_z1"))
```

The sign flips are the point: `transmission` is signed along the monitor normal, so an
enclosing box is an alternating sum, never a plain sum of magnitudes.

**When `T` is legitimately negative:** net power crosses the monitor in the negative normal
direction. On a reflection monitor behind the source this is normal and physical - take
`abs()` deliberately, do not `abs()` everything by reflex, or you will hide a device that is
leaking backwards.

**When `T` can legitimately exceed 1:**

- **Dipole source.** The denominator is the homogeneous-medium radiated power, so an
  environment that enhances emission gives `T > 1`. Normalize to the injected power,
  `dipolepower(f)`, when you want the fraction of what the dipole actually emitted that
  crossed the monitor. [Name the quantity](#name-the-quantity-before-computing-it) first:
  injected, radiated and collected power are three different numbers.
- **Radiation re-entering the source injection plane in the injection direction.** The
  reference states that in this case "the actual amount of power injected by the source will
  not be given by `sourcepower`", and adds "in most cases, this means your simulation is not
  set up properly".
- **Outside the source band.** `sourcepower(f)` falls toward zero past the source bandwidth,
  so `T = P(f)/sourcepower(f)` becomes small-over-small and blows up. Set `use source limits`
  to 1 on the monitor (verified property on `adddftmonitor`) so the monitor never records
  frequencies the source did not illuminate.
- **Gain media**, where the device really does add energy.

Anything else above 1 - a few percent overshoot near a resonance, a slow drift with mesh - is
a convergence or setup failure, not physics. Go to `references/convergence-checklist.md`.

Related commands that exist and are easy to misremember: `transmission_avg` (total spectral
average) and `transmission_pavg` (partial spectral average) normalize against
`sourcepower_avg` / `sourcepower_pavg`; `sourcenorm(f)` returns the normalization spectrum
itself. `cwnorm()` / `nonorm()` set the normalization state and both work in layout and
analysis mode.

## Mode expansion monitors

A mode expansion monitor decomposes the fields recorded by one or more DFT monitors onto a
waveguide mode basis. The wiring command is `setexpansion`:

```python
fdtd.select("expansion_out")
fdtd.setexpansion("out", "T_out")        # label "out" <- DFT monitor "T_out"
print(fdtd.setexpansion())               # lists the "Monitors for expansion" entries
```

The first argument is a **label you choose**, the second is the DFT monitor. That label is what
names the post-run result. `removeexpansion("name")` removes an entry.

Before a run the monitor reports only `neff`, `mode profiles`, `loss`,
`TE polarization fraction` (verified in `fdtd-objects.json`). After a run it also carries the
expansion result, named `"expansion for <label>"`. The port object's internal label is
`port monitor`, which is why `"expansion for port monitor"` is the key seen in production
photonics code (observed in SiEPIC/gds_fdtd). **The general `"expansion for <label>"` form is
inferred from the `setexpansion` reference text, not quoted from it - list it with
`print(fdtd.getresult("expansion_out"))` after the run before you hard-code it.**

The expansion dataset's documented keys are `.f`, `.a`, `.b` (observed in SiEPIC/gds_fdtd):
`a` is the amplitude of the mode traveling in one direction, `b` the other. Forward and
backward transmitted power are the two directions of that same decomposition; **the exact key
names for the power-normalized quantities (commonly `T_forward` / `T_backward`) are not
verifiable from the installed `docs.json` or `lumapi.py` - print the result names and read
them off.** Do not assume; a wrong key here raises, but a right-looking key on the wrong
direction silently reports the reflected wave as the transmitted one.

Setup rules that produce wrong numbers rather than errors:

- The mode basis must be solved on the same cross section the fields are in. Place the monitor
  far enough past a junction that radiation and evanescent content have died away, or the
  expansion attributes stray power to guided modes.
- `mode selection` and `selected mode numbers` are both real properties on
  `ModeExpansionMonitor`; set `mode selection` first.
- A mode expansion monitor also carries `frequency points`, `use source limits`, `bent waveguide`
  and `bend radius` - the full 49-property list is in `references/generated/fdtd-properties.md`.

Two neighbors that are not the same thing: `expand('monitor1','monitor_ref',x,y,z)` returns
expansion coefficients between two arbitrary DFT monitors or d-cards (`expand2` is the
unconjugated form), and `overlap` returns overlap and power coupling between two field
profiles. The `overlap` reference is explicit about the difference: the expansion monitor is
for "situations where the input file profile (mode2) is known **within the same waveguide
structure**"; `overlap` is for two **different** waveguide structures, for instance end-fire
coupling efficiency, and is "an approximate technique" assuming each profile propagates in a
single direction.

## Ports And S Parameters

Ports live under the solver group. Address them as `"FDTD::ports::<name>"`, and the group
itself as `"FDTD::ports"` - the group carries `source port` and `source mode`, so
`setnamed("FDTD::ports", "source port", "opt1")` chooses which port injects.

After a run, `getresult("FDTD::ports::<name>", "expansion for port monitor")` returns `.f`,
`.a`, `.b` (observed in SiEPIC/gds_fdtd). The rule for hand-built S parameters:

- port whose `direction` is `Forward` -> use `.b`
- port whose `direction` is `Backward` -> use `.a`

`getresult("FDTD::ports::<name>", "mode profiles")` returns `.E1` / `.E2` - the mode index is
appended to the field name - plus `.x`, `.y`, `.z`, laid out `[x, y, z, f, component]`
(observed in SiEPIC/gds_fdtd).

The built-in sweep does the bookkeeping for you and is the preferred path:

```python
fdtd.addsweep(3)                                       # 3 = S-parameter sweep
fdtd.setsweep("s-parameter sweep", "name", "sparams")

entry = fdtd.struct()
entry["Port"] = "opt1"
entry["Mode"] = "fundamental TE mode"
entry["Active"] = 1.0
fdtd.addsweepparameter("sparams", entry)

fdtd.runsweep("sparams")
print(fdtd.getsweepresult("sparams"))                  # list result names before indexing
S = fdtd.getsweepresult("sparams", "S parameters")     # keys: "lambda", "S11", "S21", ...
fdtd.exportsweep("sparams", "coupler.dat")
```

`getsweepresult()` with no arguments returns every sweep with results; with one argument,
every result name in that sweep - the same discovery-first pattern as `getresult`.
`havesweepresult("sparams", "S parameters")` is the 1/0 guard. The `.Port` / `.Mode` /
`.Active` field names and the `"S parameters"` result name are observed in SiEPIC/gds_fdtd,
not quoted from the installed `docs.json`.

`exportsweep("sparams", "coupler.dat")` writes an INTERCONNECT-loadable file whose columns are
frequency in Hz, `|S|`, and unwrapped phase in radians. Its reference text states it warns in
the script prompt "if the maximum passivity over the frequency range is larger than 1.03 or
the maximum reciprocity error over the frequency range exceeds 0.03", and that an existing
file of the same name is overwritten. Treat either warning as a physics failure: passivity
above 1 means the device appears to create energy, usually because PML is too close to a port,
a port plane sits inside the near field of a junction, or the run never decayed.

`references/sweeps-optimization.md` has the rest of the sweep mechanics, including the fact
that `removesweepparameter` signals "no more entries" by raising.

## Far Field

Sixteen commands, all listed by `python scripts/lum_docs.py find farfield`:

| Command | Returns |
| --- | --- |
| `farfield2d(mname, f, n, illumination, periods, index, direction)` | `\|E\|^2` on a 1 m semicircle; `NxM`, N = resolution, M = frequency points |
| `farfieldangle(mname, f, n, index)` | the theta vector in **degrees** matching `farfield2d` - the projection is **not** linearly spaced in angle, so re-interpolate |
| `farfield2dintegrate(E2, theta, halfangle, theta0)` | integral over a theta range; degrees in, radians used internally |
| `farfield3d(mname, f, na, nb, illumination, periodsa, periodsb, index, direction)` | `\|E\|^2`; `NxM` for one frequency, `NxMxP` for several |
| `farfieldux(mname, f, na, nb, index)` / `farfielduy(...)` | the direction-cosine grids for `farfield3d`; `NxM` with N spatial and M frequency |
| `farfieldvector3d(...)` | complex Ex, Ey, Ez; `NxMx3` or `NxMxPx3` |
| `farfieldpolar3d(...)` | complex Er, Etheta, Ephi; same layout. The visualizer calls these `E2`, `Ep` (Etheta), `Es` (Ephi) |
| `farfieldspherical(E2, ux, uy, theta, phi)` | interpolates E(ux,uy) onto E(theta,phi) |
| `farfield3dintegrate(E2, ux, uy, halfangle, theta0, phi0)` | integral over a cone; handles the (ux,uy)->solid-angle change of variables for you |
| `farfieldexact(mname, x, y, [z,] f, index)` | complex vector fields at listed points, element-by-element; `Lx3` |
| `farfieldexact2d` / `farfieldexact3d` | grid forms: `NxMxKx3` (3D, one frequency) or `NxMxKx3xP` |
| `farfieldfilter(x)` | sets/gets the spatial filter width, `0` to `1`; **default 0 = off** |

Defaults worth memorizing: `na` and `nb` default to **150**; `f` defaults to **1** (the first
frequency point, 1-indexed); `index` defaults to the index at the monitor center; `direction`
defaults to the direction of maximum power flow; `halfangle` defaults to **90** degrees, so
`farfield3dintegrate(E2, ux, uy)` with no further arguments is the full hemisphere.

Axis mapping, quoted from the `farfield3d` reference: for an **XY-plane** monitor (normal Z)
`na`/`ux`/`periods a` correspond to the x axis and `nb`/`uy`/`periods b` to y; for **XZ**
(normal Y) they are x and z; for **YZ** (normal X) they are y and z.

Hard requirement: the projection assumes the region beyond the monitor is **homogeneous**. A
monitor plane that cuts through a substrate, a waveguide, or any index step invalidates the
projection - the projection index is a single number (`index`, defaulting to the value at the
monitor center). Also keep the monitor off the PML; clipped near fields put ripples in the
projection, which is exactly what `farfieldfilter` exists to suppress ("used when the near
fields at the edge of the monitor are small but not precisely zero").

### Name the quantity before computing it

Five quantities are built from the same far-field arrays and are routinely mislabeled. They
differ only in the denominator, so write the denominator down before the integral:

| Quantity | Definition | What the denominator is |
| --- | --- | --- |
| Directivity `D(theta, phi)` | `4*pi*U(theta, phi) / P_rad` | Power radiated to the far field over the **whole sphere** |
| Upper-hemisphere collection fraction | `P_cone / P_upper` | Far-field power in the projected hemisphere only |
| Extraction efficiency | `P_cone / P_injected` | Power the source actually injected; say which estimator supplied it |
| Radiative efficiency | `P_rad / P_injected` | The same injected power; below 1 whenever something absorbs |
| Emission enhancement (Purcell factor of a dipole) | `P_injected / P_homogeneous` | The same source in the homogeneous reference medium |

`U(theta, phi)` is radiant intensity in W/sr, and `P_cone` is `U` integrated over the
collection cone. Where each term comes from:

| Term | Lumerical source | Limit |
| --- | --- | --- |
| `U` | `0.5*n*sqrt(eps0/mu0) * farfield3d(...)` | `farfield3d` returns `\|E\|^2` on the projection sphere; `n` is the projection `index` |
| `P_cone`, `P_upper` | `0.5*n*sqrt(eps0/mu0) * farfield3dintegrate(E2, ux, uy, halfangle, theta0, phi0)` | One planar monitor covers one half-space |
| `P_injected` | `dipolepower(f)` for a dipole, `sourcepower(f)` for other sources | `dipolepower` is unreliable in a lossy medium or at very fine mesh; use a monitor box around the emitter there |
| `P_homogeneous` | `sourcepower(f)` for a dipole | The analytic homogeneous-medium power |
| `P_rad` | `U` integrated over 4 pi | Needs a projection that covers the whole sphere |

The `0.5*n*sqrt(eps0/mu0)` factor is the one Ansys's shipped `change_index_ff` analysis group
applies: its script computes
`0.5*index_near*sqrt(eps0/mu0)*farfield3dintegrate(E2far1,ux,uy,90,0,0)/sourcepower(f)` as the
far-field power fraction. Evaluate every term in the same normalization state (`cwnorm` is
the default) so the ratios do not depend on the source spectrum. `dipolepower` returns the
power **injected** into the simulation; it equals the radiated power only when nothing
absorbs.

**Closed projection in one homogeneous medium.** When a box of six monitors sits entirely
inside one homogeneous medium, projecting every face and summing with the outward-normal
signs gives the far field over the whole sphere. `P_rad` is then the integral of `U` over
4 pi and directivity is well defined. The shipped `directivity` analysis group does exactly
this (below). The net power through the box equals `P_rad` whenever the medium outside the
box is homogeneous and lossless, whether or not something inside the box absorbs: every
watt that crosses the box reaches the far field. Absorption inside the box does not break
that equality. It shows up as `P_rad` below `P_injected`, their ratio being the radiative
efficiency. Comparing the box flux with the far-field integral in absolute units is
therefore the independent check that the projection is complete (below).

**Substrate-supported emitter, incomplete angular coverage.** A planar monitor above the
structure projects into the upper half-space only. `P_upper` is not `P_rad`: whatever
radiates into the substrate, stays guided in a film, or is absorbed is missing from it.
Dividing `P_cone` by `P_upper` gives a collection *fraction*. `4*pi*U/P_upper` is neither
that nor a directivity - it overstates the directivity by `P_rad/P_upper`, a factor of 2 for
a pattern that is symmetric up and down and more when the substrate takes most of the power.
The same number still integrates to 4 pi over the hemisphere, so that closure proves nothing
about it. Before reporting a directivity or an efficiency here,
justify the denominator independently and name it in the output:

- For an efficiency, take `P_injected` from `dipolepower` or from a monitor box around the
  emitter.
- For a directivity, obtain the lower half-space as well: a second monitor inside the
  substrate, projected with the substrate index (the default `index` is the value at the
  monitor center) in the downward `direction`, so that each projection is in its own
  homogeneous medium. Power that reaches neither far field (guided or absorbed) is then
  excluded from `P_rad` by definition; say so.
- If neither is available, report the collection fraction `P_cone / P_upper`, or
  `4*pi*U/P_injected` (a gain: directivity times radiative efficiency), and label it as such.

A collection-fraction and extraction-efficiency calculation for the single-monitor case,
kept inside `eval` so the large `NxM` arrays never cross the API boundary. Every workspace
variable the script uses is put there first:

```python
fdtd.putv("mon", "above")                  # 2D z-normal monitor in the homogeneous medium above
fdtd.putv("res", 201.0)                    # na = nb
fdtd.putv("fi", float(frequency_index))    # 1-indexed frequency point
fdtd.putv("n_far", 1.0)                    # index of the medium beyond the monitor
fdtd.putv("cone_deg", 30.0)                # collection half angle
fdtd.eval("""
    farfieldfilter(0);
    ux = farfieldux(mon, 1, res, res, n_far);
    uy = farfielduy(mon, 1, res, res, n_far);
    E2 = farfield3d(mon, fi, res, res, 1, 1, 1, n_far, 1);
    to_w = 0.5 * n_far * sqrt(eps0/mu0);                       # |E|^2 -> W/sr
    P_upper = to_w * farfield3dintegrate(E2, ux, uy);          # halfangle defaults to 90 deg
    P_cone  = to_w * farfield3dintegrate(E2, ux, uy, cone_deg, 0, 0);
    U_peak  = to_w * max(E2);
    f_hz    = getdata(mon, "f");
    P_inj   = dipolepower(f_hz(fi));                           # injected, not radiated
""")
P_upper, P_cone, U_peak, P_inj = (
    float(np.real(np.asarray(fdtd.getv(k)).squeeze()))
    for k in ("P_upper", "P_cone", "U_peak", "P_inj")
)
collection_fraction = P_cone / P_upper      # of the upper-hemisphere far field
extraction_efficiency = P_cone / P_inj      # of the injected power (estimator: dipolepower)
gain_peak = 4.0 * np.pi * U_peak / P_inj    # NOT a directivity: it includes radiative efficiency
```

`farfieldux` / `farfielduy` return an `NxM` matrix but `farfield3dintegrate` wants a **vector**,
which is why the reference says "it is sufficient to perform the `farfieldux` script command
for only 1 frequency point" - call them with `f = 1` once and reuse them for every frequency.

For directivity itself, use the closed projection. The shipped `directivity` analysis group
builds the six-monitor box, projects every face with `farfieldexact`, and normalizes by the
far-field integral; its analysis script ends with
`Dir = 4*pi*Usph / integrate(Usph_int, 1:2, phi, theta)`. Every monitor of the box must sit
in one homogeneous medium. The one supported exception is an infinite PEC ground plane with
a +z normal (`inf gp = 1`), which restricts `theta` to 0-90 degrees.

The property and result names below belong to that group's own script (as shipped with
2026 R1), not to any documented script command, so they are **not** in `docs.json`. List
them with `print(fdtd.getresult("directivity"))` on your own project before relying on them:

```python
fdtd.setnamed("directivity", "frequency", f_hz)          # Hz; the group picks the nearest point
fdtd.setnamed("directivity", "resolution theta", 2.0)    # degrees
fdtd.setnamed("directivity", "resolution phi", 3.0)      # degrees; keep n_phi != n_theta
fdtd.runanalysis("directivity")
print(fdtd.getresult("directivity"))                     # list result names before indexing
d = fdtd.getresult("directivity", "Directivity")
phi = np.asarray(d["phi"], dtype=float).ravel()          # radians
theta = np.asarray(d["theta"], dtype=float).ravel()      # radians


def as_phi_theta(values):
    """Return values as (n_phi, n_theta); raise rather than guess the orientation."""
    values = np.squeeze(np.asarray(values))
    if values.shape == (phi.size, theta.size):
        return values
    if values.shape == (theta.size, phi.size):
        return values.T
    raise ValueError(f"shape {values.shape} is neither (n_phi, n_theta) nor its transpose")


def coverage(theta, phi, pec_ground_plane=False, tol=1e-6):
    """Name what the grid covers - "sphere" or "half-space" - or raise.

    The half-space is a directivity only above an infinite PEC ground plane,
    where nothing radiates below. That case is declared by the caller, never
    inferred from a grid that happens to stop at 90 degrees.
    """
    if abs(theta[0]) > tol or abs((phi[-1] - phi[0]) - 2 * np.pi) > tol:
        raise ValueError("theta must start at 0 and phi must run over one full turn, "
                         "first angle repeated at the end")
    if abs(theta[-1] - np.pi) <= tol:
        return "sphere"
    if pec_ground_plane and abs(theta[-1] - np.pi / 2) <= tol:
        return "half-space"
    raise ValueError(f"theta stops at {np.degrees(theta[-1]):g} deg: the pattern does not cover "
                     "the sphere, so normalizing by its integral does not give a directivity")


covered = coverage(theta, phi, pec_ground_plane=False)   # True only when "inf gp" is 1
D_tot = np.real(as_phi_theta(d["Dtheta"]) + as_phi_theta(d["Dphi"]))
integrate = getattr(np, "trapezoid", None) or np.trapz
closure = integrate(integrate(D_tot * np.sin(theta), theta, axis=1), phi)
# Numerical consistency only. D is the pattern divided by this same integral, so it
# closes to 4 pi over whatever range was computed - a hemisphere passes as well.
assert abs(closure / (4 * np.pi) - 1) < 0.02, closure
P_box = float(np.real(np.asarray(fdtd.getresult("directivity", "Prad")).squeeze()))
```

What the block above relies on, and why it checks instead of assuming:

- The shipped script registers `phi` then `theta` as parameters, both in **radians**, and two
  attributes, `Dtheta` and `Dphi`. Total directivity is their sum. A project-customized copy
  of the group can add attributes (a precomputed total, for example) or change the order,
  which is why the names are listed first and the orientation is tested against both
  shapes. With `n_phi == n_theta` the shape cannot tell the two apart, so choose different
  resolutions.
- The closure test is a numerical consistency check and nothing more. `D` is the pattern
  divided by its own integral, so that integral is 4 pi over whatever angular range the
  group computed, and a projection that reaches only one hemisphere passes it too. It
  catches a transposed array, degrees read as radians and a grid too coarse to integrate.
  It cannot tell a directivity from a collection fraction.
- Coverage is established separately, from the grid: `coverage` requires `theta` from 0 to
  pi and `phi` over one full turn. The only half-space that still gives a directivity is the
  one above an infinite PEC ground plane (`inf gp = 1`), and the caller has to state that
  case. If a copy of the group samples `phi` without repeating the first angle at the end,
  append that sample before integrating; the check raises rather than integrate a gap.
- `Prad` is the net power through the monitor box in watts
  (`trans(fi)*sourcepower(f(fi))` in the script), not the far-field integral. With one
  homogeneous lossless medium outside the box the two are equal, whether or not anything
  inside absorbs; absorption puts both below `P_injected`. The group's `Directivity` result
  is normalized, so that comparison needs the far field in absolute units (next block).
- The group computes one frequency per run. To loop, set `frequency` and run again; if the
  numbers do not move, `clearanalysis("directivity")` first, because analysis scripts that
  already hold data are not re-run.

**Independent check: far-field power against the box flux.** Project the six faces yourself
with `farfieldexact`, which returns the complex field at the points you give it, convert to
radiant intensity `U = R^2 * n * |E|^2 / (2*eta0)` in W/sr, integrate over the sphere, and
compare with the net flux through the same box. Both sides are in watts and neither is
normalized by the other, so a face that was skipped, a wrong sign, a wrong mirror parity,
a face that cuts an index step, or fields that had not decayed moves the ratio away from 1
while the closure above still reads 4 pi:

```python
ETA0 = 376.730313412                      # sqrt(mu0/eps0) in ohm
integrate = getattr(np, "trapezoid", None) or np.trapz


def farfield_power(fdtd, faces, theta, phi, findex, n_far=1.0, radius=100.0):
    """Power in W through the (theta, phi) grid, from the far field in absolute units.

    `faces` maps each of the six box monitors to the sign of its outward normal:
    +1 for the max faces, -1 for the min faces. `findex` is the 1-based frequency
    index and `n_far` the index of the homogeneous medium the box sits in.
    """
    ph, th = np.meshgrid(phi, theta, indexing="ij")               # (n_phi, n_theta)
    x = (radius * np.sin(th) * np.cos(ph)).ravel()
    y = (radius * np.sin(th) * np.sin(ph)).ravel()
    z = (radius * np.cos(th)).ravel()
    e_far = np.zeros((x.size, 3), dtype=complex)
    for name, sign in faces.items():
        e_far += sign * np.asarray(fdtd.farfieldexact(name, x, y, z, findex)).reshape(x.size, 3)
    U = radius ** 2 * n_far * np.sum(np.abs(e_far) ** 2, axis=1) / (2.0 * ETA0)    # W/sr
    return float(integrate(integrate(U.reshape(ph.shape) * np.sin(theta), theta, axis=1), phi))


faces = {"x2": +1, "x1": -1, "y2": +1, "y1": -1, "z2": +1, "z1": -1}   # your monitor names
theta = np.linspace(0.0, np.pi, 91)
phi = np.linspace(0.0, 2.0 * np.pi, 121)
frequency_index = 1                                                    # 1-based
f_hz = np.asarray(fdtd.getdata("z2", "f"), dtype=float).ravel()
net_transmission = sum(sign * np.asarray(fdtd.transmission(name), dtype=float).ravel()
                       for name, sign in faces.items())               # normalized to sourcepower
P_box = float(net_transmission[frequency_index - 1]
              * np.asarray(fdtd.sourcepower(f_hz), dtype=float).ravel()[frequency_index - 1])
P_far = farfield_power(fdtd, faces, theta, phi, frequency_index)
farfield_over_box = P_far / P_box
assert abs(farfield_over_box - 1) < 0.05, farfield_over_box   # the tolerance is yours to set
```

Read this before relying on it:

- The equality holds for one homogeneous lossless medium outside the box. On a substrate, or
  with a face inside an absorber, it is not expected to hold and the comparison says nothing.
- `farfieldexact` is documented as "expected to be correct down to distances on the order of
  one wavelength"; at `radius` of many wavelengths the radial field component is negligible
  and `|E|^2` is the transverse intensity. The shipped group projects at 100 m.
- With symmetry boundaries the min faces record no data and must be mirrored from their
  partners with the right parity, and with a PEC ground plane the image fields must be
  added. The function above does neither. `examples/dipole_farfield.py` handles the
  symmetry case and writes this ratio to its summary as `farfield_over_box_power`.
- This ratio is derived from the definitions above; it has not been compared with a live
  session. Treat the first value from a box you trust as a calibration, and investigate
  before trusting a pattern whose ratio is far from 1.

## Python to Lumerical bridge

`putv(name, value)` and `getv(name)` move data across; `eval(code)` runs script-language text
in the session's workspace. The type mapping is a plain `isinstance` chain in
`Lumerical.putv`:

| Python | Lumerical | Path |
| --- | --- | --- |
| `float` | double | `putDouble` |
| `str` | string | `putString` |
| `np.ndarray` | matrix (complex preserved) | `putMatrix` |
| `list` | cell array | `putList` |
| `dict` | struct | `putStruct` |
| anything else | tries `float(value)`, then `list(value)` | - |

So a Python `int` is **not** matched by the `float` branch; it falls through to
`float(value)` and arrives as a double. Matrices are packed and unpacked in Fortran order
(`np.array(value, order='F')`, `r.reshape(dl, order='F')`), and a non-`float64`, non-complex
array is cast to `float64` before it crosses.

`getv` returns, by the wire type tag: `str` (0), `float` (1), `np.ndarray` (2, complex
preserved), `dict` (4, struct - with the dataset reshaping above applied), `list` (5, cell).

**`getVar("E")` is reported broken on Windows** - SiEPIC-Tools guards its call with
`if not 'win' in sys.platform`. Read fields with `getresult` / `getdata` instead of pulling a
workspace variable named `E`.

Drop into `eval` when:

1. **The command needs workspace variables rather than arguments.** `importnk2` is the
   canonical case - it imports n/k "from script variables" into a selected import primitive:

   ```python
   fdtd.putv("python_structure_n", index_grid)      # complex -> imaginary part is k
   fdtd.putv("python_structure_x", x_m)
   fdtd.putv("python_structure_y", y_m)
   fdtd.putv("python_structure_z", z_m)
   fdtd.eval("""
       switchtolayout;
       select("structure_import");
       python_import_ok = importnk2(python_structure_n,
                                    python_structure_x,
                                    python_structure_y,
                                    python_structure_z);
   """)
   assert float(np.asarray(fdtd.getv("python_import_ok")).squeeze()) == 1.0
   ```

   `importnk2` "returns 1 if the data is successfully imported" - check it, because a failed
   import leaves the primitive empty and the solve runs anyway. `n` must be `NxMxP` with
   N, M, P >= 2 (or `NxMxPx3` anisotropic) in 3D. Its bounds equal the first and last sample
   coordinates, so set `x span` / `y span` / `z span` afterward if you need a specific
   physical extent.

2. **You want to keep large intermediates on the Lumerical side.** The far-field block above
   never ships the `res x res` `E2` array to Python; only four scalars come back.

3. **You are running many small commands in a loop.** `eval`'s own docstring says writing them
   as one script string "can improve performance" by reducing API calls.

Error shape: everything raises `lumapi.LumApiError`. `appCall` wraps the script call in a
Lumerical `try{}catch()` and strips the `Error: prompt line N:` prefix, so the message you see
is the engine's own text. Inside `add*(properties=...)`, a `LumApiError` containing the word
`inactive` is re-raised as `AttributeError("In 'addfdtd', 'X' property is inactive")`; any
other failure becomes `AttributeError("Type added by 'addrect' doesn't have 'X' property")`.

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `LumApiError` on `getresult("mon", "T")`, project clearly solved | Result names differ in layout mode from analysis mode, or the monitor never recorded power | `print(fdtd.getresult("mon"))` first; check `output power` is 1 on the monitor; guard with `haveresult("mon", "T")` |
| `getresult("mon")` returns an empty string | The object has no results: the run never reached it, the monitor is `enabled = 0`, or you are still in layout | `havedata()` with no arguments to see whether anything recorded; confirm the run finished by the `"Simulation completed successfully"` line in `<project stem>_p0.log` (see `references/running.md`) |
| `KeyError` on a key you are sure exists | You are holding a dataset whose attribute names differ from the result name, e.g. the `"T"` result is a dict containing `"lambda"` and `"T"` | `print(list(r))` and `print(r["Lumerical_dataset"])`; never index a dataset you have not listed |
| Array has one more/one fewer dimension than expected | Trailing singleton component dimension is **removed** for rectilinear and matrix datasets but **kept** for unstructured | Branch on `r["Lumerical_dataset"].get("geometry")`, not on `ndim` |
| Field map is transposed or sliced on the wrong axis | `np.squeeze` collapsed the monitor-shape singletons | Index against `r["x"].size`, `r["y"].size`, `r["z"].size`; assert the shape before plotting |
| `T` slightly above 1 across the whole band | Under-resolved mesh, PML too close, or run stopped before decay | Tighten `auto shutoff min` below its `1e-05` default, raise `mesh accuracy`, re-check; see `references/convergence-checklist.md` |
| `T` enormous or noisy at the band edges only | `sourcepower(f)` approaches zero outside the source bandwidth, so `T = P/sourcepower` is small-over-small | Set `use source limits` to 1 on the monitor, or restrict the analysis band |
| `T > 1` with a dipole source | `sourcepower` for a dipole is the *homogeneous-medium* radiated power, not the actual one | Normalize to `dipolepower(f)`, or to a signed six-face monitor-box sum |
| `T` negative | Net power crosses the monitor in the negative normal direction | Physical on a reflection monitor - take `abs()` deliberately; on a transmission monitor, check the monitor normal and the source direction |
| Every field value is exactly 0 | Monitor sits inside PML, the component was disabled (`output Ex` etc. set to 0), or the source never overlapped the monitor band | Check the `output E*`/`output H*`/`output P*` flags, move the monitor clear of PML, confirm `frequency points` and the source band overlap |
| `NaN` in transmission or far field | Divide by a `sourcepower` of zero, an unconverged run that diverged, or a dipole inside a lossy medium (where `dipolepower` is documented as unreliable) | Check for divergence in the engine log first; switch to a monitor-box power measurement |
| Changing a property on an analysis group does not change its result | "Scripts that already have data are not re-run" | `clearanalysis`, then `runanalysis("<group>")` |
| Port result `expansion for port monitor` missing | That key only exists after a run; before it, a port lists only `neff`, `mode profiles`, `loss`, `TE polarization fraction`, `source *` | Run first, then `print(fdtd.getresult("FDTD::ports::<name>"))` |
| S parameters look fine but `exportsweep` warns about passivity or reciprocity | Passivity > 1.03 or reciprocity error > 0.03 over the band | Move PML away from the ports, refine the mesh at the port planes, re-run; do not ship the `.dat` |
| Far field has ripples or side structure that moves with monitor size | Near fields clipped at the monitor edge, or the projection region is not homogeneous | Enlarge the monitor, keep it clear of index steps, and set `farfieldfilter` above 0 |
| Operations silently act on the wrong object | Duplicate object names are not an error, and each operation resolves them differently (`setnamed` and `select` + `set` write to every match, `getnamed` returns the smallest value when they differ, `get` reads the first selected) | Give every monitor a unique name and require `getnamednumber("<name>") == 1` before reading or editing it; see `references/api-pitfalls.md` |
| "Directivity" of an emitter on a substrate is implausibly high | It was normalized by the upper-hemisphere power, so it is `4*pi*U/P_upper`, not `4*pi*U/P_rad` | Do not relabel that number: `4*pi*U/P_upper` is neither a directivity nor a collection fraction. Recompute the quantity you can support: the collection fraction `P_cone / P_upper`, with both powers from `farfield3dintegrate` (cone half angle, then the default 90 degrees); a directivity from an independently justified `P_rad`; or the gain `4*pi*U/P_injected`. See [Name the quantity](#name-the-quantity-before-computing-it) |
| Directivity closes to 4 pi but the pattern is suspect | The closure is the pattern divided by its own integral; it holds for any angular range and any missing face | Check coverage from the grid, then compare the absolute far-field power with the box flux; see the independent check under [Name the quantity](#name-the-quantity-before-computing-it) |
| Extraction efficiency above 1 | The denominator was `sourcepower` (the homogeneous-medium power) instead of the injected power, or the two terms were taken in different normalization states | Evaluate both in the same state; use `dipolepower` or a monitor box for a dipole's injected power |
| `getVar("E")` hangs or returns garbage on Windows | Known Windows defect (SiEPIC-Tools guards it with `if not 'win' in sys.platform`) | Use `getresult` / `getdata` instead of workspace variables for fields |
