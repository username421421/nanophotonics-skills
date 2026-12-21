# Nanophotonics skills for coding agents

Four general agent skills for computational photonics and scientific figures: Ansys Lumerical FDTD, FDTDX, Meep, and a Matplotlib house style. Each one is a plain skill folder with a `SKILL.md`, so it is not tied to one agent: Claude Code, Codex and any other agent that loads skills can use it.

The skills are general syntax and workflow helpers. Each one helps an agent write correct code for a tool and check it against the version you have installed. Project-specific run rules and parameters belong in the workspace that uses a skill, not here.

## Skills

| Skill | Covers | Where its facts come from |
| --- | --- | --- |
| [`lumerical-fdtd`](skills/lumerical-fdtd/SKILL.md) | Lumerical FDTD projects and automation with `lumapi`, `lumopt` or PyLumerical: solver setup, sources, monitors, boundaries, running, sweeps, results and far fields. | Your Lumerical installation. The helpers read its command reference, Python binding and example library in place, so lookups match the release you run. Needs Lumerical installed. |
| [`fdtdx`](skills/fdtdx/SKILL.md) | FDTDX simulations and inverse design in Python and JAX: object placement, detectors, gradients, backend checks and validation. | The installed package first. A bundled copy of the upstream source, examples, tests and tutorial notebooks answers lookups offline. |
| [`meep`](skills/meep/SKILL.md) | Meep/PyMeep simulations: spectra, resonances, mode decomposition, near-to-far fields and adjoint optimisation. | The installed Meep for signatures, plus a bundled copy of the upstream manual pages, Python tutorials, package sources and example scripts. |
| [`scientific-plotting`](skills/scientific-plotting/SKILL.md) | A compact Matplotlib house style for manuscript figures: one stylesheet, a helper module, layout references and an export check. A preferred look, not a journal-compliance tool. | Self-contained. Needs Matplotlib and NumPy. |

## Install

```bash
git clone https://github.com/username421421/nanophotonics-skills.git
cd nanophotonics-skills
python install_skills.py
```

The installer needs Python 3.9 or newer and nothing else. With no destination flag it installs into each of these skills homes that exists: `~/.codex/skills` (or `$CODEX_HOME/skills`) and `~/.claude/skills` (or `$CLAUDE_CONFIG_DIR/skills`). For any other agent, pass its skills folder with `--dest`.

| Option | Effect |
| --- | --- |
| `--check` | Compare installed copies with this checkout. Changes nothing and exits 1 when a copy is out of date. |
| `--dry-run` | List what an install would change. |
| `--codex`, `--claude`, `--dest DIR` | Choose the destination. `--dest` takes any skills directory, such as `.agents/skills`. |
| `--skill NAME` | Handle one skill. |
| `--prune` | Also delete files that this bundle installed and has since dropped. |
| `--force` | Overwrite files that were edited in the installed copy. |

The installer only replaces or removes a file it recognises as its own: one that matches what the last install recorded for that path, or a version this repository has tracked at that path. Everything else is kept and reported.

| Report | Meaning | What happens |
| --- | --- | --- |
| add, update | Missing, or a recognised earlier version | Written by a plain install |
| conflict | Differs from the source and is not recognised, for example a local edit | Kept. Overwritten only with `--force` |
| stale | A recognised file that the repository has dropped | Kept. Deleted only with `--prune` |
| unmanaged | Any other extra file in the destination | Never deleted |
| unsafe | The path leaves the skill directory through a link | Never written |

An installed skill that is a link, or that is its own git checkout, is skipped unless `--allow-nested-git` is given. Each installed skill gets a `.skills-bundle-manifest.json` that records what was written. Install from a clone rather than a ZIP download, because recognising earlier versions uses the git history.

A copy installed by hand, or from a version older than this repository's first commit, is not recognised: its changed files are reported as conflicts and its extra files as unmanaged, and both are kept. Save any local edits, delete that skill folder, and install again.

To use one skill without the installer, copy its folder. Keep `SKILL.md` beside its `references/`, `scripts/`, `doc/`, `assets/` and `agents/` directories; the instructions use relative paths into them. `agents/openai.yaml` only gives the Codex app a display name and a starter prompt; other agents ignore it.

## Keep it current

```bash
git pull --ff-only
python install_skills.py --prune
```

The bundled FDTDX and Meep material is a copy of upstream as of the last refresh, and each copy records its source commit in `doc/snapshot-manifest.json`. To pull the newest upstream yourself, run one command per skill and reinstall:

```bash
python skills/fdtdx/scripts/refresh_snapshot.py
python skills/meep/scripts/refresh_snapshot.py
python install_skills.py --prune
```

Both need `git`. The FDTDX refresh also needs Python 3.11 or newer and `uv` (or `--api-python` pointing at an interpreter that has FDTDX's dependencies), because it rebuilds the API index from the package source. Neither skill uses the network during normal work.

`lumerical-fdtd` has nothing to refresh: it reads the installation you select. Its name lists under `references/generated/` were read from one installation, and the linter says so when yours is a different build. `scripts/lum_introspect.py` regenerates them; it opens a Lumerical session.

## Tests

The tests do not open a solver, run a simulation or need a Lumerical license. Run them from the repository root with Python 3.11 or newer:

```bash
python -m unittest discover -s tests
python -m unittest discover -s skills/lumerical-fdtd/tests
python -m unittest discover -s skills/fdtdx/tests
python -m unittest discover -s skills/meep/tests
python -m unittest discover -s skills/scientific-plotting/tests
```

| Suite | Needs besides the standard library |
| --- | --- |
| `tests` | `git` on the path for the history-based cases (skipped without it) |
| `skills/lumerical-fdtd/tests` | NumPy. No Lumerical installation |
| `skills/fdtdx/tests` | `git` for the refresh cases. FDTDX and JAX are not imported |
| `skills/meep/tests` | `git` for the refresh cases, NumPy for the cases that execute workflow code. Meep is not imported |
| `skills/scientific-plotting/tests` | NumPy and Matplotlib |

`evals/skill_selection.json` lists prompts with the skill that should be selected, the first actions expected and actions that must not happen. Use it to spot-check an agent after changing a description or an entry point.

## Add a skill

Add a self-contained directory at `skills/<skill-name>/` with a `SKILL.md` and any references or scripts it uses. Keep paths relative to that directory. The installer picks up every directory under `skills/` that has a `SKILL.md`.

## Third-party material

This repository is not affiliated with or endorsed by Ansys, the FDTDX project, the Meep project or Matplotlib. `skills/fdtdx/doc/` and `skills/meep/doc/` hold copies of material from the FDTDX and Meep projects, which remain the work of their authors; the source repository and commit of each copy are in its `snapshot-manifest.json`. No Ansys documentation text is included: the Lumerical skill reads it from your own installation.
