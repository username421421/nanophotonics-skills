# Meep Snapshot Navigation

## What is bundled

`doc/` is a snapshot of upstream Meep. `python scripts/meep_docs.py snapshot` reports its commit and date.

| Path | Content |
|---|---|
| `doc/docs/*.md` | Manual pages, including the API reference `Python_User_Interface.md` |
| `doc/docs/Python_Tutorials/*.md` | Python tutorials |
| `doc/python/*.py`, `doc/python/adjoint/*.py` | Sources of the `meep` package and of `meep.adjoint` |
| `doc/python/examples/**/*.py` | The example scripts the tutorials link to |
| `doc/NEWS.md` | Release notes |
| `doc/snapshot-manifest.json` | Upstream repository, ref, commit and date of the snapshot |

Not bundled: figures, the Scheme and C++ interfaces, notebooks and data files. Image links and links to those pages do not resolve; work from the text and the code.

`python scripts/refresh_snapshot.py` replaces `doc/` with the newest upstream (`--ref` takes a branch, tag or commit; `--dry-run` only reports). The script's docstring is the definition of what is bundled. Run it in the skill's source checkout, run the tests in `tests/`, then reinstall any copies.

The snapshot is not the installed package. Compare `mp.__version__` with the snapshot, read `python scripts/meep_docs.py news --since <installed version>` for what changed in between, and check version-sensitive calls against the installed signature.

## Task to document map

Select the matching row and retrieve only the needed section. The second column is the first route; follow the third only for unresolved details. Introductory pages (`index.md`, `Introduction.md`, Basics, FAQ) are optional orientation, not a required reading sequence.

| Task | Open First | Then Open |
|---|---|---|
| Install or environment setup | `doc/docs/Installation.md` (Conda and PyPI packages) | `doc/docs/Build_From_Source.md`, `doc/docs/Parallel_Meep.md` |
| Core Python API usage | `doc/docs/Python_User_Interface.md` | `doc/docs/Python_Tutorials/Basics.md` |
| Geometry, objects, materials in scripts | `doc/docs/Python_User_Interface.md` (Medium, GeometricObject, Prism, Mesh, Simulation) | `doc/docs/Materials.md`, `doc/docs/Subpixel_Smoothing.md` |
| Source design and excitation | `doc/docs/Python_User_Interface.md` (Source, SourceTime, EigenModeSource) | `doc/docs/Python_Tutorials/Eigenmode_Source.md`, `doc/docs/Python_Tutorials/Custom_Source.md`, `doc/docs/Perfectly_Matched_Layer.md` |
| Flux, spectra, normalization runs | `doc/docs/Python_User_Interface.md` (Flux Spectra) | `doc/docs/Python_Tutorials/Basics.md`, `doc/docs/FAQ.md` |
| Resonant modes and Q extraction | `doc/docs/Python_User_Interface.md` (Harminv) | `doc/docs/Python_Tutorials/Resonant_Modes_and_Transmission_in_a_Waveguide_Cavity.md`, `doc/docs/FAQ.md` |
| S-parameters and mode decomposition | `doc/docs/Mode_Decomposition.md` | `doc/docs/Python_Tutorials/Mode_Decomposition.md`, `doc/docs/Python_User_Interface.md` |
| Near-to-far field transforms | `doc/docs/Python_Tutorials/Near_to_Far_Field_Spectra.md` | `doc/docs/Python_User_Interface.md` (Near-to-Far-Field Spectra) |
| LDOS, dipole emission, extraction efficiency | `doc/docs/Python_Tutorials/Local_Density_of_States.md` | `doc/docs/Python_Tutorials/Custom_Source.md`, `doc/docs/Python_User_Interface.md` (LDOS spectra) |
| Cylindrical coordinates | `doc/docs/Exploiting_Symmetry.md` | `doc/docs/Python_Tutorials/Cylindrical_Coordinates.md`, `doc/docs/FAQ.md` |
| Symmetry setup and parity | `doc/docs/Exploiting_Symmetry.md` | `doc/docs/Python_User_Interface.md` (Symmetry, Mirror, Rotate2, Rotate4) |
| Frequency-domain solver | `doc/docs/Python_User_Interface.md` (Frequency-Domain Solver, Frequency-Domain Eigensolver) | `doc/docs/Python_Tutorials/Frequency_Domain_Solver.md`, `doc/docs/FAQ.md` |
| Dispersive, lossy, nonlinear, gyrotropic media | `doc/docs/Materials.md` | `doc/docs/Units_and_Nonlinearity.md`, `doc/docs/Python_Tutorials/Material_Dispersion.md`, `doc/docs/Python_Tutorials/Gyrotropic_Media.md` |
| GDS layout import | `doc/docs/Python_Tutorials/GDS_Import.md` | `doc/python/examples/coupler.py`, `doc/docs/Python_User_Interface.md` (Prism, Volume) |
| Inverse design / adjoint | `doc/docs/Python_Tutorials/Adjoint_Solver.md` | `doc/python/adjoint/`, `doc/python/examples/adjoint_optimization/`, `doc/docs/Python_User_Interface.md` (MaterialGrid) |
| Field arrays, slices, plotting | `doc/docs/Python_User_Interface.md` (Array Slices, Array Metadata, Data Visualization) | `doc/docs/Field_Functions.md`, `doc/docs/Synchronizing_the_Magnetic_and_Electric_Fields.md` |
| Parallel runtime and scaling | `doc/docs/Parallel_Meep.md` | `doc/docs/Chunks_and_Symmetry.md`, `doc/docs/FAQ.md` |
| Divergence, unstable runs, odd outputs | `doc/docs/FAQ.md` | `doc/docs/Perfectly_Matched_Layer.md`, `doc/docs/Materials.md`, `doc/docs/The_Run_Function_Is_Not_A_Loop.md` |
| Behaviour that differs between Meep versions | `python scripts/meep_docs.py news --since <installed version>` | Installed signature, then `symbol <name> --source` |

For concrete script patterns, open `references/examples.md`.

## High-Value API Sections In Python_User_Interface

Look up these sections by heading with `section Python_User_Interface.md "<heading>"`. For one class, method, or function, `symbol <name>` returns just that entry.

- `Simulation`
- `Flux Spectra`
- `Mode Decomposition`
- `Near-to-Far-Field Spectra`
- `Run and Step Functions` (repeated heading: `--occurrence 1` is `Simulation.run` and the stop conditions, `--occurrence 2` is only an index of links)
- `Predefined Step Functions`
- `Step-Function Modifiers`
- `Array Slices` and `Array Metadata`
- `Medium` and susceptibility classes
- `PML` and `Absorber`
- `Source`, `ContinuousSource`, `GaussianSource`, `EigenModeSource`
- `Harminv`
- `Frequency-Domain Solver`
- `Frequency-Domain Eigensolver`
- `MaterialGrid`

`toc Python_User_Interface.md` marks every repeated heading with its `--occurrence` number. An ambiguous title fails with the numbered candidates; `"Parent > Child"` titles also select one.

## Fast Local Search

```bash
python scripts/meep_docs.py symbol load_minus_flux_data
python scripts/meep_docs.py symbol Simulation.run --max-lines 60
python scripts/meep_docs.py symbol OptimizationProblem --max-lines 80
python scripts/meep_docs.py symbol stop_when_fields_decayed --source
python scripts/meep_docs.py search "stop_when_fields_decayed" --max-results 8
python scripts/meep_docs.py search "tanh_projection" --in code --max-results 8
python scripts/meep_docs.py section Python_User_Interface.md "Flux Spectra" --max-lines 100
python scripts/meep_docs.py section Python_User_Interface.md "Run and Step Functions" --occurrence 1 --max-lines 100
python scripts/meep_docs.py code adjoint/filters.py --max-lines 80
```

- `symbol` prints the reference-page entry and, on a `source:` line, the signature found in the bundled package sources. The reference page is generated from a template separately from the code and can trail it: when the two disagree, or the page has no entry (the whole `meep.adjoint` module, `stop_when_flux_decayed`), `symbol <name> --source` prints the definition with its docstring.
- `search` covers the pages by default; `--in code` searches the bundled Python files and `--in all` both. A page search ends with a hint when the Python files also match.
- Output cut by `--max-lines` or `--max-results` ends with a `... truncated` notice that names the continuation command (`--offset N`) and, for API sections, the symbols not shown yet. Follow it before relying on the section: `load_minus_flux_data` sits past line 200 of `Flux Spectra`.

Plain-text tools work on the same files, for example `rg -n "add_flux|load_minus_flux_data" doc/docs/Python_User_Interface.md` or `rg -n "def conic_filter" doc/python/adjoint`.
