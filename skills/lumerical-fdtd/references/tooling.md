# Local lookup and inspection tools

Use the helper that answers the current question. Scripts are Python 3.9+;
session tools need a Lumerical installation and result handling needs NumPy.
Read a helper's source when its behavior or cost is unclear.

## One installation per invocation

Every helper resolves ONE installation and takes `docs.json`, `lumapi.py` and
the example library from that root only. With nothing selected that is the
newest release found; a project that is tied to a particular installation
selects it explicitly. Resolution order:

1. an explicit selector: `--install "<install root>"` (all helpers), `--docs
   "<path>/docs.json"` (`lum_docs.py`, `lint_lumerical.py`) or `--lumapi
   "<path>/lumapi.py"` (`lum_example.py inspect`, `lum_introspect.py`,
   `inspect_results.py`);
2. a process-local `LUMERICAL_HOME` (do not change machine-wide settings);
3. `AWP_ROOT<version>` variables, newest release first;
4. a search of the standard install locations on every drive, newest release
   first. Versions are compared numerically, not by drive letter or path text.

A selector that is given but wrong is an error, exit code 2: a path that does
not exist, a directory that is not an installation, two selectors that name
different installations, a set-but-invalid `LUMERICAL_HOME`, or an installation
that lacks the file the helper needs. No helper falls through to another
installation. Each helper prints the installation it used (`install: ...`, with
the release and build read from `<install>/VERSION` when that file exists; the
linter also prints the `docs.json` and `lumapi.py` paths and includes them under
`install` in `--json`). `python scripts/_lumerical_install.py` lists what was
discovered and which one would be selected.

`--docs` may also point at a `docs.json` copied outside an installation. The
linter then takes commands from that file and, having no `lumapi.py` beside it,
uses its built-in constructor list and says so; it does not borrow `lumapi.py`
from another installation.

## The generated name lists

`lum_docs.py props/whichobj/materials` and the linter's property and material
checks read `references/generated/fdtd-objects.json`, not the installation. That
file holds the property, result and material names one build reported; its
`meta` block and the header of the two `.md` renderings beside it name the
product, version, release, build and date. Names are added and removed between
releases, so the lists are only as good as the match between that build and the
one in use:

- The linter compares the two on every run and prints the outcome as
  `name lists: ...` (`vocabulary.matches_install` and `vocabulary.note` in
  `--json`; `true`, `false`, or `null` when no build number was available to
  compare). A different build is flagged with `WARNING`; the exit code does not
  change, because the findings themselves may still be right.
- `lum_docs.py props/whichobj/materials` print `generated from <product>
  <version>` with every answer and add a note on stderr when the installation
  they resolve is a different build.

To refresh, run `python scripts/lum_introspect.py` (`--install "<root>"` to pick
the installation, `--product MODE` for MODE, `--out-dir "<dir>"` to write
somewhere other than `references/generated/`). It opens one hidden session,
creates each object type in a scratch project and solves nothing. The lookup
helpers and the linter read `references/generated/` only, and the linter uses
the FDTD lists only. The lists say nothing about a solved project's results,
materials a project added to its database, or user properties on a project's
own groups; ask a session for those.

## Offline commands: no license or simulation

All command paths below are relative to this skill; selectors such as `--install`
go before the subcommand.

| Command | Use |
| --- | --- |
| `python scripts/lum_docs.py find <pattern>` | Find command names |
| `python scripts/lum_docs.py show <command> --max-lines 0` | Read the complete installed command entry |
| `python scripts/lum_docs.py search "<text>"` | Locate entries; expand a hit before relying on its signature |
| `python scripts/lum_docs.py props <addcommand> --grep <pattern>` | Search the property names of one object type (generated lists) |
| `python scripts/lum_docs.py whichobj "<pattern>"` | Find the object types that have a property (generated lists) |
| `python scripts/lum_docs.py materials --grep <name>` | Search material database names (generated lists) |
| `python scripts/lum_example.py search "<workload>"` | Find relevant installed library objects |
| `python scripts/lum_example.py show <id>` | Read catalog description and example path |
| `python scripts/lum_example.py categories` | Browse the catalog when a focused search is insufficient |
| `python scripts/lint_lumerical.py <file.py> --json` | Analyze Python syntax and literal names without executing the file |

Exit codes for the lookup helpers: 0 found, 1 nothing matched, 2 could not run.
Command text covers script commands only. When `lum_docs.py find/search` matches
nothing it prints a one-line hint to `lum_example.py search`, because quantities
computed by a shipped analysis group (directivity, mode volume, ...) live in the
example library.

### What the linter checks

Exit codes: 0 clean, 1 errors, 2 could not run. It reports three kinds of finding:

- **command** - `session.<name>(...)` is a script command of the selected
  installation (skipped, with a notice, when no installation is found and none
  was selected).
- **material** - a literal `material` value is in the generated material list.
- **property** - a literal property name exists. Where the object type can be
  inferred, the name must belong to THAT type: `fdtd.addrect(mesh_accuracy=3)`
  and `fdtd.setnamed("FDTD", "radius", 3)` are errors even though both names
  exist on other objects. The type is inferred for constructor keywords and
  `properties=` mappings, for `set()` while the object a constructor just added
  (or a `select("<literal name>")` of an object the file created) is still
  selected, for `setnamed/getnamed` on a literal name the same file created (or
  `"FDTD"`), and for `setglobalsource/setglobalmonitor`.

Where the type cannot be inferred - an object loaded from a project, a name
built at run time, a selection changed inside a branch, a loop or a helper that
receives the session - the name is only checked against the union of all object
types, so a wrong-object name can pass. User properties
on group objects are a warning, not an error. The linter does not check values,
whether a property is active in the object's current state, gating order,
runtime availability, or physics. Resolve findings against the installation in
use; neither a warning nor a build mismatch is by itself a reason to change a
validated model. `--strict` promotes warnings to errors and is useful only when
that policy fits the project.

## Session commands and extraction cost

| Command | Side effects and scope |
| --- | --- |
| `python scripts/lum_example.py inspect <id>` | Opens a shipped project in a hidden session and reads object/setup/analysis scripts; no FDTD solve |
| `python scripts/lum_introspect.py --out-dir "<dir>"` | Creates temporary objects in a hidden session and writes a dictionary; no FDTD solve |
| `python scripts/inspect_results.py "<project.fsp>"` | Lists object, result and sweep-result NAMES; transfers no dataset; opens a hidden session, does not save the project |
| `python scripts/inspect_results.py "<project.fsp>" --monitor <name>` | Names for that object only; no tree walk, sweeps not listed |
| `... --monitor <name> --result <result>` | Fetches that one dataset to report dtype and shape; `<result>` must be a result of every named object |
| `... --monitor <name> --fetch` | Fetches every displayed result of that object (at most 40 names; the report says when more exist) |
| `... --include-sweeps` | Also fetches every listed sweep/optimization dataset |
| `... --result <result> --include-sweeps` | Fetches `<result>` from every object and every sweep that lists it, and nothing else. This is how a sweep result is read by name |

All session tools hold a license while open. Reuse existing metadata or a suitable
session when it already answers the question. `inspect_results.py` never prints
array contents, and by default never transfers them: a dataset is fetched only by
`--result`, `--fetch` or `--include-sweeps`, and each of those moves whole arrays
into Python. `--fetch` without `--monitor` fetches every result in the project.
`--monitor` and `--result` are repeatable.

`inspect_results.py` exit codes: 0 results present, 1 the project (or the named
objects) holds no results, 2 could not run, 3 a requested `--monitor` or
`--result` does not exist, 4 a requested dataset is listed but could not be
transferred. On 3 nothing is fetched - not the other names on the command line
and not any sweep - and close matches are suggested. Duplicate object names are
reported, since which one `getresult` reads is not documented.

How a request is matched:

- `--result` is matched against the full list of names the application reports,
  before the display cap (40 result names per object, 20 sweeps), so a result
  beyond the cap is still found and fetched. The listing says how many names are
  shown out of how many.
- With `--monitor`, every `--result` must be a result of every named object. A
  sweep result of the same name does not satisfy that, with or without
  `--include-sweeps`: the run exits 3 and fetches nothing. With `--monitor`, a
  sweep that holds results also does not turn an empty monitor into exit 0.
- Exit 4 means the request was not met: a dataset named with `--result` failed
  to transfer, or a `--fetch` / `--include-sweeps` run transferred nothing at
  all. Under `--fetch`, a name that is listed but is a member of another dataset
  rather than a result of its own can fail on its own; that failure is listed
  under `FAILED TRANSFERS` (and in `failed` in the JSON report) while the run
  still exits 0 if anything else came across.

For a large solved project, list names first and then name the monitor and the
result. Every command in this section opens a session, so ask before running
one, as for a solve.

The example programs include solve and export stages. Read their CLI and
configuration first and run only the stage and settings the user agreed to.
They locate `lumapi.py` through the same resolver (`--lumapi` to select). The
dipole and waveguide examples stop on a missing database material unless
`--allow-material-fallback` is passed, and write the resolved materials and the
boundary conditions read back from the project to `<project stem>_build.json`.
