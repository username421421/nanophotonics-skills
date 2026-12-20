# API and model pitfalls

Use the relevant item when diagnosing an API failure or changing solver behavior.
Lumerical changes between releases: where an item below quotes a count, a
default or a message, it was observed on 2026 R1, and the object, property or
command to query is named so it can be confirmed on the installation in use.
Any check below that needs a solve is subject to the ask-first rule in `SKILL.md`.

## Where releases, documentation and habit disagree

| Common assumption | What the application does |
| --- | --- |
| `addpower`, `addprofile` and `adddftmonitor` create different monitors | All three create type `DFTMonitor` with identical property sets. They are aliases. |
| A command that is not in `docs.json` does not exist | `docs.json` documents most commands, not all: `adddftmonitor`, `setresource` and `runsystemcheck` exist at runtime and have no entry. `getcommands` is the authority ([running.md](running.md), section 0). |
| `express mode` selects the GPU solver | That was the 2024 flag. From 2025 R2 no object has an `express mode` property; the device is chosen in the resource manager. |
| `setresource("FDTD", device, 1)` selects the device | From 2025 R2 (v252) the form is `setresource("FDTD", 1, "device type", "GPU")` and the 2024 form raises ([running.md](running.md), section 5). |
| `runsystemcheck()` always returns memory and node estimates | It returns `{}` when the project has no solver region, and some values are strings. Read it with `.get()`. |
| The install root is `C:/Program Files/Lumerical/vNNN` | Ansys installers use `<drive>/Program Files/ANSYS Inc/vNNN/Lumerical`, and both layouts exist. Discover it, never hardcode. |
| The `link` fields in `docs.json` are current URLs | They point at `kb.lumerical.com`, which redirects; the documentation is on `optics.ansys.com`. See [live-sources.md](live-sources.md). |
| The solver background is `background index` | The FDTD object's property is `index`, active only when `background material` is `<Object defined dielectric>`. |

## Failure patterns

- **Property names are strings containing spaces**, exactly as the GUI spells
  them: `"auto shutoff min"`, `"x span"`, `"mesh accuracy"`, `"override x mesh"`.
  Underscores are only for the kwargs form, where lumapi translates `x_span` to
  `"x span"` for you.
- **`AttributeError: ... 'X' property is inactive`** means the property exists
  but is gated by another one you have not set yet. Set the gating property
  first. This is an ordering bug, not a typo. Compare with
  `Type added by 'addrect' doesn't have 'X' property`, which means the property
  is not on that object type at all.
- **`properties=` must be an `OrderedDict`.** lumapi calls the `add` command,
  then applies each entry with `set()` in iteration order; a plain `dict` can
  produce a wrapper warning even though modern Python preserves insertion order. Order matters wherever one
  property gates another - `"monitor type"` before the spans it enables,
  `"injection axis"` before the transverse spans, `"override x mesh"` before
  `"dx"`, `"mode selection"` before mode indices.
- **Keyword arguments are applied after the `properties=` mapping**, not merged
  into it. Mixing the two scrambles the order you thought you controlled. Pick one.
- **Not every `add*` command accepts `properties=` at all.** lumapi binds only the
  names in its own `addScriptCommands` allowlist to the constructor wrapper;
  everything else takes positional arguments only, and a keyword raises
  `TypeError: ...<lambda>() got an unexpected keyword argument 'properties'` -
  a Python error, not a `LumApiError`. The ones you are most likely to hit are
  **`adddipole`**, `addsweep`, `addsweepparameter`, `addsweepresult`,
  `addtogroup`, `addmaterial` and `addjob`. Call them bare, then `set()` each
  property in order. `scripts/lint_lumerical.py` checks this against the
  installed allowlist.
- **Being in that allowlist breaks a command's *query* form.** The wrapper always
  ends by calling `getObjectBySelection()`, so an `add*` command called with no
  arguments to ask a question - rather than to create something - fails with
  `LumApiError: 'Object ::model:: not found'` because nothing got selected.
  `addobject()`, documented to return every object-library name, is the case you
  will hit. Route these through the script workspace instead:
  `fdtd.eval("names = addobject;")` then `fdtd.getv("names")`.
- **The FDTD solver cannot be renamed** - its `name` property is inactive.
  Always address it as `"FDTD"`.
- **Duplicate object names are not an error, and each operation resolves them
  differently.** From the installed command reference and `lumapi.py`:

  | Operation | With several objects of that name |
  | --- | --- |
  | `setnamed("name", prop, value)` | Writes to **every** match; a 4th argument `i` targets the i-th, ordered top-down in the object tree |
  | `getnamed("name", prop)` | "If multiple objects are selected, and the values are different, the smallest value is returned"; a 3rd argument `i` reads the i-th |
  | `select("name")` | Selects **all** matches in the current group scope, so a following `set(...)` or `delete()` acts on all of them |
  | `get(prop)` on a multiple selection | Reads the first selected object that has the property |
  | Python object handle (`getObjectById`, the `add*` return value) | `lumWarning("Multiple objects named ...")`, then writes through `setnamed` with its own index; its property list comes from an un-indexed `getnamed`, so it can be wrong when the duplicates differ in type |

  Require uniqueness before you mutate anything:
  `getnamednumber("name")` returns how many objects carry that name. It is the
  check for "does this exist yet" in an idempotent builder (expect `0`), for
  "is this the one object I mean" before a `setnamed`, `select` or `delete`
  (expect `1`), and it is what lumapi itself calls to decide whether to warn. It
  accepts a group path too: `getnamednumber("lens::core")`. Give every object a
  unique descriptive name - it is the only handle you get.
- **After a run the solver is in ANALYSIS mode** and every attempt to modify an
  object returns an error. `switchtolayout()` returns to LAYOUT mode - but doing
  so **discards the results**. Extract everything you need first, then switch.
  `layoutmode()` tells you which mode you are in.
- **Check divergence explicitly.** `simulationdiverged()` returns 1 if the run
  hit the `auto shutoff max` threshold. A diverged run still produces monitor
  data, and it is garbage. Pair it with `haveresult("name")` before reading any
  result.
- **Ports are children of a group.** Individual ports are `"FDTD::ports::<name>"`;
  `"source port"` and `"source mode"` live on the group `"FDTD::ports"`.
  Enabling the port group does not disable other sources in the project.
- **`updateportmodes` must come after `"mode selection"`**, and the injection
  axis must be set before the transverse spans that depend on it.
- **A monitor spanning the full simulation region sits inside the PML.** Inset
  monitors, or set `"record data in pml"` deliberately and know why.
- **Reflection monitor placement depends on the measurement method.** Use
  [monitors-results.md](monitors-results.md) for source separation and normalization.
- **Symmetry that does not match the source produces clean, plausible, wrong
  results with no warning** - no error, no divergence, just a different answer.
  `Symmetric` and `Anti-Symmetric` encode opposite field parities, and which one
  you need depends on the source polarization relative to the plane; verify the
  convention using [boundaries-symmetry.md](boundaries-symmetry.md). Establish
  new symmetry with an applicable full-domain comparison before relying on it;
  if that solve is not authorized, report the validation as pending.
- **Define the full physical span when using symmetry.** Do not manually halve
  the domain - the boundary condition omits the shaded region for you. Monitors
  entirely inside the omitted region record nothing.
- **Broadband plus Bloch means a frequency-dependent angle**, because the
  in-plane wavevector is fixed. A fixed broadband angle needs per-frequency runs
  or BFAST.
- **TFSF must not cross a PML boundary** (periodic and Bloch are the exception),
  and the scatterer must be entirely inside the box.
- **"Simulation completed successfully" does not mean converged.** It answers
  one of three separate questions: the engine finished. Whether the fields
  decayed enough for this measurement is the second: `getresult("FDTD",
  "status")` is `2` and the log carries the autoshutoff line when
  `auto shutoff min` was reached, and `1` when the run reached the
  `simulation time` ceiling, in which case the termination alone does not
  demonstrate adequate field decay. Whether the reported metric is converged
  within tolerance is the third, and no status or log line answers it. Use
  status and log together, check the shutoff settings and applicable
  time-convergence evidence, and otherwise mark temporal convergence pending.
  See [running.md](running.md).
- **Not every name `getresult(obj)` lists is fetchable.** The listing mixes real
  result names with member names of the datasets inside them, so
  `getresult("source", "x")` can fail with
  `Can not find result 'x' in the result provider 'source'` even though `x` was
  in the list. Read the dataset that owns it and index the key instead. A
  `DipoleSource` does this.
- **`np.squeeze` on a dataset destroys information.** Singleton dimensions encode
  whether data came from a point, line, plane or volume monitor. Index
  explicitly instead. Shapes are also not what you would guess: a `matrix`
  dataset parameter comes back as a column, e.g. `time (114, 1)` alongside
  `signal (114,)`, and a spectrum as `(1, 4033)`.
- **Materials must match the database string exactly** - `"Si (Silicon) - Palik"`,
  not `"Silicon"`. `lum_docs.py materials --grep <name>` searches the generated
  list and `fdtd.getmaterial()` lists the database of the session in use. A silent
  fallback to a constant index is a physics change, so make it loud.
- **Every `getv`/`getresult` call copies data across the process boundary.**
  Pulling arrays inside a loop is the usual reason a script is slow. Batch the
  work in one `eval` and retrieve once.
- **A leaked session holds a license seat.** Use the context manager, or
  `try/finally` with `close()`.
