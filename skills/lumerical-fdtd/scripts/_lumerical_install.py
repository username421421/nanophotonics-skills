"""Locate the installed Lumerical application on any machine.

Every helper in this skill needs the same thing: the install root, the directory
that contains `api/python`. This module is the single place that knows how to
find it, so a new install layout is fixed once rather than in five scripts.

Each invocation resolves ONE installation with `resolve_install()` and takes
every artefact (docs.json, lumapi.py, the object library) from that object.

Resolution order, first hit wins:

  1. an explicit selector the caller passes (``--install``, ``--docs``, ``--lumapi``)
  2. ``LUMERICAL_HOME``
  3. ``AWP_ROOT<ver>``, which Ansys installers set (e.g. ``AWP_ROOT261``),
     newest release first
  4. a platform search of the usual install locations, newest version first

Steps 1 and 2 are selections. A selection that does not point at an installation
raises `InstallError`; it never falls through to a different install, because a
helper that answers from one release after being told to use another is worse
than one that stops. Steps 3 and 4 are automatic discovery and run only when
nothing was selected; finding nothing there raises `InstallNotFound`.

Search notes:

* Windows drives are enumerated from the OS rather than hardcoded, so an install
  on any letter is found. Only fixed and removable volumes are probed, because
  globbing a disconnected network drive can block for a long time.
* Versions are compared numerically, by the ``v<number>`` directory. Sorting
  the full paths would let the drive letter outrank the version.

The release and build an installation reports about itself are read from the
plain-text ``VERSION`` file in its root, when it has one (`Install.release`).
No session is needed for that, so a helper can tell whether a name list that
was generated from one build is being used against another.

Run this file directly to see what is selected and what else is installed:

    python scripts/_lumerical_install.py
    python scripts/_lumerical_install.py --install "<install root>"
"""

from __future__ import annotations

import glob
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Path from an install root to each artefact the helpers ask for.
DOCS_RELATIVE = Path("api") / "python" / "docs.json"
LUMAPI_RELATIVE = Path("api") / "python" / "lumapi.py"
LIBRARY_RELATIVE = Path("Resources") / "fdtd-library"
VERSION_RELATIVE = Path("VERSION")

# KEY=value lines of the VERSION file -> the names this module reports.
_VERSION_KEYS = {"MAJORRELEASE": "release", "MINORRELEASE": "minor", "BUILDNUMBER": "build"}

# kind -> (path below the install root, name used in messages)
ARTEFACTS = {
    "docs": (DOCS_RELATIVE, "docs.json"),
    "lumapi": (LUMAPI_RELATIVE, "lumapi.py"),
    "library": (LIBRARY_RELATIVE, "fdtd-library"),
}

# Install-root shapes, relative to a drive root or a POSIX prefix.
_WINDOWS_SHAPES = (
    r"Program Files\ANSYS Inc\v*\Lumerical",
    r"Program Files\Lumerical\v*",
    r"Program Files (x86)\ANSYS Inc\v*\Lumerical",
    r"Program Files (x86)\Lumerical\v*",
    r"ANSYS Inc\v*\Lumerical",
    r"Lumerical\v*",
)
_POSIX_ROOTS = (
    "/opt/lumerical/v*",
    "/opt/ansys_inc/v*/Lumerical",
    "/opt/ansys/v*/Lumerical",
    "/usr/local/lumerical/v*",
    "/usr/local/ansys_inc/v*/Lumerical",
)
_MAC_ROOTS = (
    "/Applications/Lumerical/v*",
    "/Applications/Lumerical*/v*",
    "/Applications/ANSYS Inc/v*/Lumerical",
)
_HOME_SHAPES = (
    "lumerical/v*",
    "ansys_inc/v*/Lumerical",
    "Applications/Lumerical/v*",
    "Applications/ANSYS Inc/v*/Lumerical",
)


class InstallError(FileNotFoundError):
    """A selected installation or artefact is missing. Callers must not recover
    by looking somewhere else."""


class InstallNotFound(InstallError):
    """Nothing was selected and automatic discovery found no installation."""


def version_key(path):
    """Numeric sort key from the ``v###`` components of a path.

    A higher number sorts above a lower one regardless of the drive each is on.
    """
    numbers = [int(value) for value in re.findall(r"[/\\]v(\d+)", str(path))]
    return (max(numbers) if numbers else 0, str(path))


def read_release(root):
    """What an installation records about itself in ``<root>/VERSION``.

    Returns a dict with whichever of ``release`` (for example ``"2026R1"``),
    ``minor`` and ``build`` the file states, all as strings. An installation
    without the file, or with one in another format, gives an empty dict:
    callers treat that as "unknown", never as a mismatch.
    """
    try:
        text = (Path(root) / VERSION_RELATIVE).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    found = {}
    for line in text.splitlines():
        key, separator, value = line.partition("=")
        name = _VERSION_KEYS.get(key.strip().upper())
        if separator and name and value.strip():
            found[name] = value.strip()
    return found


def release_label(release):
    """``"2026R1 build 4413"`` from a `read_release` dict; ``""`` when it is empty."""
    name = release.get("release", "")
    if name and release.get("minor") not in (None, "", "0"):
        name += "." + release["minor"]
    build = "build " + release["build"] if release.get("build") else ""
    return " ".join(part for part in (name, build) if part)


def dictionary_build(meta):
    """Build number of the installation a generated name list came from.

    `meta` is the ``meta`` block `lum_introspect.py` writes. It holds the build
    read from that installation's VERSION file; for an installation without
    the file, the last component of the version string the session reported is
    used, which is the build number on the releases checked (2026 R1:
    version 8.35.4413, BUILDNUMBER 4413).
    """
    build = str(meta.get("build") or "").strip()
    if build:
        return build
    tail = str(meta.get("version") or "").strip().rpartition(".")[2]
    return tail if tail.isdigit() else None


def dictionary_match(meta, install):
    """Was a generated name list made from the build `install` is?

    True or False when both sides state a build number. None when either does
    not - no installation, a standalone file, no VERSION file - which means
    "not compared", never "same".
    """
    recorded = dictionary_build(meta)
    installed = install.release.get("build") if install is not None else None
    if not recorded or not installed:
        return None
    return recorded == installed


def dictionary_note(meta, install):
    """One line a helper prints on how the generated name lists relate to `install`."""
    origin = "%s %s" % (meta.get("product", "?"), meta.get("version", "?"))
    match = dictionary_match(meta, install)
    if match is True:
        return "generated from this build (%s, build %s)" % (origin, dictionary_build(meta))
    if match is False:
        return ("generated from %s (build %s), but this installation is %s. Property, result "
                "and material names can differ between builds; regenerate them with "
                "python scripts/lum_introspect.py"
                % (origin, dictionary_build(meta), release_label(install.release)))
    if install is None or install.root is None:
        return "generated from %s; no installation to compare them with" % origin
    return ("generated from %s; not compared, because %s states no build number"
            % (origin, install.root / VERSION_RELATIVE))


@dataclass(frozen=True)
class Install:
    """One resolved installation. Every artefact a helper uses comes from here."""

    root: Path | None   # None when only standalone artefact files were selected
    selected_by: str    # "--docs", "LUMERICAL_HOME", "AWP_ROOT261", "search", ...
    overrides: dict = field(default_factory=dict)  # kind -> explicitly selected path

    def path(self, kind):
        """Path to one artefact, or InstallError. Never looks outside this install."""
        relative, label = ARTEFACTS[kind]
        if kind in self.overrides:
            return self.overrides[kind]
        if self.root is None:
            raise InstallError(
                f"no {label}: the path given with {self.selected_by} is a standalone file, "
                f"not part of a Lumerical installation. Select the install root to use its {label}.")
        candidate = self.root / relative
        if not candidate.exists():
            raise InstallError(
                f"installation {self.root} (selected by {self.selected_by}) has no {label} "
                f"at {candidate}")
        return candidate

    def optional(self, kind):
        """Like path(), but None when this install does not have the artefact."""
        try:
            return self.path(kind)
        except InstallError:
            return None

    @property
    def docs_json(self):
        return self.path("docs")

    @property
    def lumapi(self):
        return self.path("lumapi")

    @property
    def library(self):
        return self.path("library")

    @property
    def version(self):
        return version_key(self.root)[0] if self.root is not None else 0

    @property
    def release(self):
        """`read_release` of this installation; empty for standalone files."""
        return read_release(self.root) if self.root is not None else {}

    def describe(self):
        """One line for a helper to print, so the selected install is never implicit."""
        if self.root is None:
            files = ", ".join(str(path) for path in self.overrides.values())
            return f"standalone file(s) {files} (selected by {self.selected_by})"
        facts = [f"v{self.version}"] if self.version else []
        if self.release:
            facts.append(release_label(self.release))
        facts.append(f"selected by {self.selected_by}")
        return f"{self.root} ({', '.join(facts)})"


def _windows_drives():
    """Drive roots worth probing, without touching dead network mappings."""
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        mask = kernel32.GetLogicalDrives()
        drives = []
        for index in range(26):
            if not mask >> index & 1:
                continue
            root = f"{chr(ord('A') + index)}:\\"
            # 2 = DRIVE_REMOVABLE, 3 = DRIVE_FIXED. Skip 4 (remote) and 5 (cdrom).
            if kernel32.GetDriveTypeW(ctypes.c_wchar_p(root)) in (2, 3):
                drives.append(root)
        return drives
    except Exception:
        return [f"{letter}:\\" for letter in "CDEFG"]


def _search_patterns():
    if os.name == "nt":
        return [os.path.join(drive, shape)
                for drive in _windows_drives() for shape in _WINDOWS_SHAPES]
    patterns = list(_POSIX_ROOTS)
    if sys.platform == "darwin":
        patterns = list(_MAC_ROOTS) + patterns
    home = Path.home()
    patterns += [str(home / shape) for shape in _HOME_SHAPES]
    return patterns


def _is_install(root):
    root = Path(root)
    return (root / DOCS_RELATIVE).is_file() or (root / LUMAPI_RELATIVE).is_file()


def _root_containing(path):
    """The install root at or above `path`, or None."""
    path = Path(path)
    for candidate in (path, *path.parents):
        if _is_install(candidate):
            return candidate
    return None


def _same(path_a, path_b):
    def norm(path):
        return os.path.normcase(os.path.realpath(str(path)))
    return norm(path_a) == norm(path_b)


def _awp_roots(environ):
    """(variable name, install root) for each valid AWP_ROOT<ver>, newest first.

    Ansys installers export AWP_ROOT<ver> pointing at the release directory,
    which holds Lumerical alongside the other products.
    """
    found = []
    for name, value in environ.items():
        match = re.fullmatch(r"AWP_ROOT(\d+)", name, re.IGNORECASE)
        if not match or not value:
            continue
        for root in (Path(value) / "Lumerical", Path(value)):
            if _is_install(root):
                found.append((int(match.group(1)), name, root))
                break
    found.sort(key=lambda item: item[0], reverse=True)
    return [(name, root) for _, name, root in found]


def _searched_roots():
    hits, seen = [], set()
    for pattern in _search_patterns():
        for hit in glob.glob(pattern):
            key = os.path.normcase(hit)
            if key not in seen and _is_install(hit):
                seen.add(key)
                hits.append(Path(hit))
    return sorted(hits, key=version_key, reverse=True)


def iter_installs(environ=None):
    """Every install automatic discovery can see: AWP_ROOT<ver> first, then the
    platform search, each newest first, de-duplicated."""
    environ = os.environ if environ is None else environ
    found = []
    for root in [root for _, root in _awp_roots(environ)] + _searched_roots():
        if not any(_same(root, known) for known in found):
            found.append(root)
    return found


def _resolve_selectors(selectors):
    """Explicit selectors -> Install. Each must exist; all must agree on the root."""
    roots, overrides, labels = [], {}, []
    for label, kind, value in selectors:
        path = Path(value).expanduser()
        if not path.exists():
            raise InstallError(f"{label} {path}: no such path")
        root = _root_containing(path)
        labels.append(label)
        if kind is None or path.is_dir() and kind != "library":
            # --install, or a directory handed to --docs/--lumapi: it must be
            # (inside) an installation, whose own artefacts are then used.
            if root is None:
                raise InstallError(
                    f"{label} {path}: not a Lumerical installation (no {DOCS_RELATIVE.as_posix()} "
                    f"or {LUMAPI_RELATIVE.as_posix()} at or above it)")
        elif root is None or not _same(path, root / ARTEFACTS[kind][0]):
            # A copy that lives outside an install tree, or a non-default file
            # inside one: use exactly this file for this artefact.
            overrides[kind] = path
        if root is not None:
            roots.append((label, root))
    for label, root in roots[1:]:
        if not _same(root, roots[0][1]):
            raise InstallError(
                "selectors point at different installations: "
                f"{roots[0][0]} -> {roots[0][1]}, {label} -> {root}. "
                "One invocation uses one installation.")
    return Install(roots[0][1] if roots else None, ", ".join(labels), overrides)


def resolve_install(install=None, *, docs=None, lumapi=None, library=None, environ=None):
    """Resolve the one installation this invocation uses.

    `install`, `docs`, `lumapi` and `library` are the values of explicit
    selectors (``--install``, ``--docs``, ``--lumapi``); pass None for those the
    user did not give. Raises InstallError for an invalid selection and
    InstallNotFound when nothing was selected and nothing is installed.
    """
    environ = os.environ if environ is None else environ
    selectors = [(label, kind, value) for label, kind, value in (
        ("--install", None, install),
        ("--docs", "docs", docs),
        ("--lumapi", "lumapi", lumapi),
        ("--library", "library", library),
    ) if value]
    if selectors:
        return _resolve_selectors(selectors)

    home = (environ.get("LUMERICAL_HOME") or "").strip()
    if home:
        root = _root_containing(home) if Path(home).exists() else None
        if root is None:
            raise InstallError(
                f"LUMERICAL_HOME={home} is set but is not a Lumerical installation "
                f"(no {DOCS_RELATIVE.as_posix()} or {LUMAPI_RELATIVE.as_posix()} there). "
                "Fix or unset it; it is never ignored in favour of another install.")
        return Install(root, "LUMERICAL_HOME")

    for name, root in _awp_roots(environ):
        return Install(root, name)
    for root in _searched_roots():
        return Install(root, "search")
    raise InstallNotFound(
        "cannot find a Lumerical installation. Set LUMERICAL_HOME to the directory "
        "containing api/python, or pass an explicit path.")


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(
        description="Show which Lumerical installation the skill helpers will use.")
    parser.add_argument("--install", metavar="ROOT",
                        help="install root (the directory containing api/python)")
    args = parser.parse_args(argv)

    status = 0
    try:
        selected = resolve_install(install=args.install)
        print(f"selected: {selected.describe()}")
    except InstallError as error:
        print(f"error: {error}")
        status = 1
    installs = iter_installs()
    if not installs:
        print("automatic discovery found no installation; searched:")
        for pattern in _search_patterns():
            print("  " + pattern)
        return status
    print("discovered:")
    for root in installs:
        marks = "".join(
            flag for flag, rel in (("d", DOCS_RELATIVE), ("a", LUMAPI_RELATIVE),
                                   ("l", LIBRARY_RELATIVE)) if (root / rel).exists())
        release = read_release(root)
        build = f"  build {release['build']}" if release.get("build") else ""
        print(f"  [{marks or '-':3s}] v{version_key(root)[0]}{build}  {root}")
    print("\nflags: d=docs.json  a=lumapi.py  l=fdtd-library")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
