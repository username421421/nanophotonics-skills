# Meep Examples

Each row maps a request to a tutorial section and to the complete upstream script. Start from one of them, then adapt geometry, sources, and monitors one block at a time.

## Commands

Run from the skill directory:

```bash
python scripts/meep_docs.py compose Python_Tutorials/Basics.md --title "Transmittance Spectrum of a Waveguide Bend" --lang py
python scripts/meep_docs.py code examples/bend-flux.py
python scripts/meep_docs.py section Python_Tutorials/Basics.md "Transmittance Spectrum of a Waveguide Bend" --max-lines 100
python scripts/meep_docs.py snippets Python_Tutorials/Basics.md --title "Transmittance Spectrum of a Waveguide Bend" --lang py
python scripts/meep_docs.py snippet Python_Tutorials/Basics.md 1 --title "Transmittance Spectrum of a Waveguide Bend" --lang py
python scripts/meep_docs.py examples --max-results 300
python scripts/meep_docs.py list --code
```

- `compose` merges the Python blocks of one tutorial section in order; `section` gives the explanation around them.
- `code` prints the complete script from `doc/python/examples/`. Prefer it when a section shows only fragments.
- `snippets` lists the blocks of a section and `snippet` prints one.
- `examples` lists every tutorial section that has code. `list --code` lists every bundled Python file, including scripts no tutorial covers; search them with `search "<regex>" --in code`.

## Request to example

Use the page and the section title with `compose` or `section`, and the script name with `code`.

| Request | Tutorial page | Section title | Script |
|---|---|---|---|
| Minimal waveguide propagation setup | `Python_Tutorials/Basics.md` | `A Straight Waveguide` | `examples/straight-waveguide.py` |
| Bent waveguide field evolution | `Python_Tutorials/Basics.md` | `A 90` | `examples/bent-waveguide.py` |
| Reflectance/transmittance normalization workflow | `Python_Tutorials/Basics.md` | `Transmittance Spectrum of a Waveguide Bend` | `examples/bend-flux.py` |
| Ring resonator mode frequencies and Q (Harminv) | `Python_Tutorials/Basics.md` | `Modes of a Ring Resonator` | `examples/ring.py` |
| Angular reflectance vs incident angle | `Python_Tutorials/Basics.md` | `Angular Reflectance Spectrum of a Planar Interface` | `examples/refl-angular.py` |
| Mie scattering / scattering cross section | `Python_Tutorials/Basics.md` | `Mie Scattering of a Lossless Dielectric Sphere` | `examples/mie_scattering.py` |
| Absorbed power density maps | `Python_Tutorials/Basics.md` | `Absorbed Power Density Map of a Lossy Cylinder` | `examples/absorbed_power_density.py` |
| Eigenmode source launch in waveguides | `Python_Tutorials/Eigenmode_Source.md` | `Index-Guided Modes in a Ridge Waveguide` | `examples/oblique-source.py` |
| Planewave launch using eigenmode source | `Python_Tutorials/Eigenmode_Source.md` | `Planewaves in Homogeneous Media` | `examples/oblique-planewave.py` |
| Mode decomposition in guided structures | `Python_Tutorials/Mode_Decomposition.md` | `Reflectance of a Waveguide Taper` | `examples/mode-decomposition.py` |
| Grating diffraction at oblique incidence | `Python_Tutorials/Mode_Decomposition.md` | `Reflectance and Transmittance Spectra for Planewave at Oblique Incidence` | `examples/binary_grating_oblique.py` |
| Near-to-far radiation pattern extraction | `Python_Tutorials/Near_to_Far_Field_Spectra.md` | `Radiation Pattern of an Antenna` | `examples/antenna-radiation.py` |
| Finite grating near-to-far diffraction | `Python_Tutorials/Near_to_Far_Field_Spectra.md` | `Diffraction Spectrum of a Finite Binary Grating` | `examples/binary_grating_n2f.py` |
| Single-frequency steady-state solve | `Python_Tutorials/Frequency_Domain_Solver.md` | `Frequency Domain Solver` | `examples/solve-cw.py` |
| Dispersive material fitting/validation | `Python_Tutorials/Material_Dispersion.md` | `Reflectance Spectrum of Air-Silica Interface` | `examples/refl-quartz.py` |
| GDS-imported photonic layout and S-parameters | `Python_Tutorials/GDS_Import.md` | `S-Parameters of a Directional Coupler` | `examples/coupler.py` |
| Gradient-based inverse design (adjoint) | `Python_Tutorials/Adjoint_Solver.md` | `Broadband Waveguide Mode Converter with Minimum Feature Size` | `examples/adjoint_optimization/mode_converter.py` |
| LDOS calculations in resonant cavities | `Python_Tutorials/Local_Density_of_States.md` | `Planar Cavity with Lossless Metallic Walls` | `examples/planar_cavity_ldos.py` |
| Cylindrical-coordinate scattering problems | `Python_Tutorials/Cylindrical_Coordinates.md` | `Scattering Cross Section of a Finite Dielectric Cylinder` | `examples/cylinder_cross_section.py` |
| Gyrotropic/Faraday-rotation media setup | `Python_Tutorials/Gyrotropic_Media.md` | `Faraday Rotation` | `examples/faraday-rotation.py` |

## Accuracy notes for reuse

- The tutorials and scripts follow the snapshot's Meep. Check each call that the installed version may not have against the installed signature before running.
- Keep the extracted structure intact first; change one block at a time.
- Preserve normalization-vs-scattering two-run layouts whenever flux subtraction is used.
- Keep `is_integrated=True` for planewave sources that extend into PML regions.
- Re-run convergence checks (resolution, runtime/decay, PML thickness) after adapting any copied example.
- Several scripts end a run on a decay condition alone. Add a time ceiling before reusing them (`references/workflows.md`, Workflow 1).
