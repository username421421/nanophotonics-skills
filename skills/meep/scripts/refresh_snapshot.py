#!/usr/bin/env python3
"""Refresh the bundled Meep snapshot in this skill's `doc/` directory from upstream.

    python scripts/refresh_snapshot.py                 # newest commit of the upstream default branch
    python scripts/refresh_snapshot.py --ref v1.36.0   # a branch, tag or commit instead
    python scripts/refresh_snapshot.py --dry-run       # report what would change, write nothing

Needs the `git` command and network access to the upstream repository. Nothing
else in the skill uses the network.

What is bundled (what an agent writing PyMeep reads), from the upstream tree:

    doc/docs/*.md                   -> doc/docs/                  manual pages, minus EXCLUDED_PAGES
    doc/docs/Python_Tutorials/*.md  -> doc/docs/Python_Tutorials/
    python/*.py, python/adjoint/*.py -> doc/python/               the `meep` package sources: the
                                                                  reference page trails them and has
                                                                  no entry for `meep.adjoint`
    python/examples/**/*.py         -> doc/python/examples/       the scripts the tutorials link to
    NEWS.md                         -> doc/NEWS.md                release notes, for comparing an
                                                                  installed version with the snapshot

Left out: figures, the Scheme and C++ interfaces, pages about developing Meep
itself or about the project rather than its use (licence, acknowledgements),
notebooks and data files, the SWIG and C++ parts of the Python package, its
tests, and the documentation build files.

The refresh stops before writing anything when the upstream commit lacks one of
ESSENTIAL_FILES or has nothing for one of the bundled directories: the upstream
layout has changed and the rules below need updating.

The new tree is built in a temporary work directory, copied into a staging
directory that the run creates next to `doc/` (`.doc-swap-*`), and swapped in
with renames. The previous snapshot is moved into the staging directory and
deleted only once `doc/` holds the new manifest; if the new tree cannot go in,
the previous one is moved back. `doc/` is
replaced as a whole: files that are gone upstream or outside the list above
disappear. The run is recorded in `doc/snapshot-manifest.json`, which names the
repository without credentials, and a local repository only as such.

After a refresh, run the skill's tests (`python -m unittest discover -s tests`
from the skill directory): they check that every command and heading named in
`SKILL.md` and `references/` still resolves in the new pages.

Exit codes: 0 refreshed, already current, or dry run finished; 1 the refresh
failed: the previous snapshot is in place, or, when it could not be moved back,
kept in the directory the error names; 2 it could not start (no git, `doc/` is
a link, or leftovers from an interrupted run).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath

UPSTREAM = "https://github.com/NanoComp/meep.git"
TOOL = "skills/meep/scripts/refresh_snapshot.py"
MANIFEST = "snapshot-manifest.json"
SKILL_ROOT = Path(__file__).resolve().parents[1]
GIT_TIMEOUT_S = 900

# (upstream directory, directory under doc/, include subdirectories, file suffix)
RULES = (
    ("doc/docs/", "docs/", False, ".md"),
    ("doc/docs/Python_Tutorials/", "docs/Python_Tutorials/", False, ".md"),
    ("python/", "python/", False, ".py"),
    ("python/adjoint/", "python/adjoint/", False, ".py"),
    ("python/examples/", "python/examples/", True, ".py"),
)
SINGLE_FILES = {"NEWS.md": "NEWS.md"}
# Top-level manual pages for other interfaces, for developing Meep itself, or about
# the project rather than its use.
EXCLUDED_PAGES = frozenset(
    {
        "Scheme_User_Interface.md",
        "Guile_and_Scheme_Information.md",
        "C++_Tutorial.md",
        "C++_Developer_Information.md",
        "Python_Developer_Information.md",
        "License_and_Copyright.md",
        "Acknowledgements.md",
    }
)
# Snapshot files the skill's guidance and tools rely on.
ESSENTIAL_FILES = (
    "docs/Python_User_Interface.md",
    "python/simulation.py",
    "python/adjoint/optimization_problem.py",
    "NEWS.md",
)
# What git downloads; `snapshot_path` then applies the exact rules.
SPARSE_PATTERNS = (
    "/doc/docs/*.md",
    "/doc/docs/Python_Tutorials/*.md",
    "/python/*.py",
    "/python/adjoint/*.py",
    "/python/examples/*.py",
    "/python/examples/**/*.py",
    "/NEWS.md",
)
REGULAR_FILE_MODES = ("100644", "100755")


class RefreshError(Exception):
    """The refresh failed; the previous snapshot, if there was one, is in place."""


class Stranded(Exception):
    """The previous snapshot was moved aside and could not be moved back; the message says where it is."""


class CannotStart(Exception):
    """The environment is not safe or not complete enough to begin."""


URL_IN_TEXT = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)(\S*)")
CLOSING = re.compile(r"['\")\],;:]*$")
URL_PARTS = re.compile(r"(?i)([a-z][a-z0-9+.-]*)://([^/?#]*)([^?#]*)(.*)", re.DOTALL)
HOST = re.compile(r"(?i)(?:[a-z0-9_-]+(?:\.[a-z0-9_-]+)*|\[[0-9a-f:.]+\])(?::\d+)?")


def repository_label(repository: str) -> str:
    """How the manifest and the output name a repository: no credentials, query, fragment or local path.

    A URL whose parts cannot be told apart for certain (an "@" after the host, or a
    host that does not look like one) is recorded as "remote repository".
    """
    text = repository.strip()
    url = URL_PARTS.fullmatch(text)
    if url:
        scheme, authority, path, rest = url.groups()
        if scheme.lower() == "file":
            return "local repository"
        host = authority.rpartition("@")[2]  # everything up to the last "@" is a user or password
        if not HOST.fullmatch(host) or "@" in path or "@" in rest:
            return "remote repository"  # the parts cannot be told apart for certain
        return f"{scheme.lower()}://{host}{path}"
    # git's scp-like form, [user@]host:path; a one-letter host is a Windows drive.
    scp = re.fullmatch(r"(?:[^@/\\]+@)?([^@/\\:]+):(.+)", text, re.DOTALL)
    if scp and len(scp.group(1)) > 1:
        return f"{scp.group(1)}:{scp.group(2)}"
    return "local repository"


def _scrubbed_url(match: re.Match) -> str:
    # Conservative: a URL in a message runs to the next space, so a quote inside a
    # password does not end it early.
    scheme, rest = match.groups()
    closing = CLOSING.search(rest).group(0)  # the quotes and punctuation the message put after it
    at = rest.rfind("@")
    if at >= 0 and re.search(r"[?#]", rest[:at]):
        # An "@" after a "?" or "#": a query or a password; the parts cannot be told apart.
        return f"{scheme}(address hidden){closing}"
    tail = rest[at + 1:]  # everything up to the last "@" is a user or password
    kept = re.split(r"[?#]", tail, maxsplit=1)[0]
    return scheme + (kept if kept == tail else kept + closing)


def scrub(text: str) -> str:
    """Drop the user, password, query, and fragment from URLs that git quotes in its messages."""
    return URL_IN_TEXT.sub(_scrubbed_url, text)


def snapshot_path(upstream_path: str) -> str | None:
    """Path under `doc/` for one upstream file, or None when it is not bundled."""
    parts = PurePosixPath(upstream_path).parts
    if not parts or any(part in ("", ".", "..") for part in parts) or upstream_path.startswith("/"):
        return None
    if "\\" in upstream_path or ":" in upstream_path:
        return None
    if upstream_path in SINGLE_FILES:
        return SINGLE_FILES[upstream_path]
    for source, target, recursive, suffix in RULES:
        if not upstream_path.startswith(source) or not upstream_path.endswith(suffix):
            continue
        rest = upstream_path[len(source):]
        if not rest or ("/" in rest and not recursive):
            continue
        if source == "doc/docs/" and rest in EXCLUDED_PAGES:
            return None
        return target + rest
    return None


def is_link(path: Path) -> bool:
    """True for a symbolic link or a Windows junction (neither is followed)."""
    if path.is_symlink():
        return True
    try:
        attributes = os.lstat(path).st_file_attributes  # Windows only
    except (AttributeError, OSError):
        return False
    return bool(attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def remove_tree(path: Path) -> None:
    """Delete a directory made by this script. Git marks its pack files read-only."""

    def retry(function, target, _info):
        try:
            os.chmod(target, stat.S_IWRITE)
            function(target)
        except OSError:
            pass

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=retry)
    else:
        shutil.rmtree(path, onerror=retry)


def git(args: list[str], cwd: Path | None = None, stdin: bytes | None = None) -> bytes:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    command = ["git", "-c", "core.autocrlf=false", "-c", "core.symlinks=false", *args]
    try:
        proc = subprocess.run(
            command, cwd=cwd, input=stdin, capture_output=True, env=env, timeout=GIT_TIMEOUT_S
        )
    except subprocess.TimeoutExpired:
        raise RefreshError(f"git {args[0]} did not finish within {GIT_TIMEOUT_S} s") from None
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        raise RefreshError(f"git {args[0]} failed: {scrub(detail[-1]) if detail else 'no message'}")
    return proc.stdout


def resolve_ref(repo: Path, ref: str | None) -> tuple[str, str, bool]:
    """Return (commit, ref name to record, whether it is the default branch)."""
    if ref is None:
        try:
            name = git(["symbolic-ref", "--short", "refs/remotes/origin/HEAD"], repo).decode().strip()
        except RefreshError:
            raise RefreshError("the repository does not name a default branch; pass --ref") from None
        commit = git(["rev-parse", "--verify", f"{name}^{{commit}}"], repo).decode().strip()
        return commit, name.split("/", 1)[1], True
    for candidate in (f"refs/remotes/origin/{ref}", f"refs/tags/{ref}", ref):
        try:
            commit = git(["rev-parse", "--verify", "--quiet", f"{candidate}^{{commit}}"], repo)
        except RefreshError:
            continue
        return commit.decode().strip(), ref, False
    raise RefreshError(f"'{ref}' is not a branch, tag or commit of the repository")


def check_repository(spec: str) -> None:
    """Refuse an address with a space or a control character before git sees it.

    git and its messages would cut such a URL at the space, and the part before the
    cut could carry a password into an error. The address is not repeated here.
    """
    if re.search(r"[\s\x00-\x1f\x7f-\x9f]", spec) and not Path(spec).exists():
        raise RefreshError(
            "the repository address contains a space or a control character; give a URL "
            "percent-encoded (a space is %20), or a local repository as an existing path"
        )


def fetch_lean_set(repository: str, ref: str | None, work: Path) -> tuple[dict[str, bytes], dict]:
    """Clone without file contents, download only the bundled files, return them with the manifest."""
    check_repository(repository)
    repo = work / "repo"
    git(["clone", "--quiet", "--no-checkout", "--filter=blob:none", "--", repository, str(repo)])
    commit, ref_name, is_default = resolve_ref(repo, ref)

    # A sparse checkout makes git download the wanted blobs in one batch.
    git(["config", "core.sparseCheckout", "true"], repo)
    (repo / ".git" / "info").mkdir(exist_ok=True)
    (repo / ".git" / "info" / "sparse-checkout").write_text(
        "\n".join(SPARSE_PATTERNS) + "\n", encoding="utf-8", newline="\n"
    )
    git(["checkout", "--quiet", "--detach", commit], repo)

    wanted: dict[str, str] = {}  # snapshot path -> blob id
    for entry in git(["ls-tree", "-r", "-z", commit], repo).split(b"\0"):
        if not entry:
            continue
        meta, _, raw_path = entry.partition(b"\t")
        mode, kind, blob = meta.decode("ascii").split()
        if kind != "blob" or mode not in REGULAR_FILE_MODES:  # skips links and submodules
            continue
        target = snapshot_path(raw_path.decode("utf-8", "replace"))
        if target is not None:
            wanted[target] = blob
    check_layout(wanted, commit)

    # Read the blobs themselves, so no checkout filter or line-ending rule can alter them.
    order = sorted(wanted)
    stream = git(["cat-file", "--batch"], repo, "".join(wanted[p] + "\n" for p in order).encode())
    files: dict[str, bytes] = {}
    position = 0
    for path in order:
        end = stream.index(b"\n", position)
        header = stream[position:end].decode("ascii").split()
        if len(header) != 3 or header[1] != "blob":
            raise RefreshError(f"could not read {path} from the repository")
        size = int(header[2])
        files[path] = stream[end + 1:end + 1 + size]
        position = end + 1 + size + 1

    try:
        describe = git(["describe", "--tags", "--long", commit], repo).decode().strip()
    except RefreshError:
        describe = ""
    manifest = {
        "tool": TOOL,
        "repository": repository_label(repository),
        "ref": ref_name,
        "ref_is_default_branch": is_default,
        "commit": commit,
        "commit_date": git(["show", "-s", "--format=%cI", commit], repo).decode().strip(),
        "describe": describe,
        "files": len(files),
        "files_by_directory": {target.rstrip("/"): count_under(files, target, recursive) for _, target, recursive, _ in RULES},
    }
    return files, manifest


def count_under(files, directory: str, recursive: bool) -> int:
    """How many of the snapshot paths in `files` the rule for `directory` covers."""
    inside = [path[len(directory):] for path in files if path.startswith(directory)]
    return sum(1 for rest in inside if recursive or "/" not in rest)


def check_layout(paths, commit: str) -> None:
    """Stop before writing anything when the commit lacks what the skill relies on."""
    problems = [f"no {path}" for path in ESSENTIAL_FILES if path not in paths]
    problems += [f"nothing for {target}" for _, target, recursive, _ in RULES
                 if count_under(paths, target, recursive) == 0]
    if problems:
        raise RefreshError(
            f"commit {commit[:12]} does not have the layout this script expects ({'; '.join(problems)}); "
            "if upstream has moved these files, the rules in the script need updating"
        )


def manifest_bytes(manifest: dict) -> bytes:
    return (json.dumps(manifest, indent=2) + "\n").encode("utf-8")


def current_files(dest: Path) -> dict[str, bytes]:
    found: dict[str, bytes] = {}
    if not dest.is_dir():
        return found
    for path in sorted(dest.rglob("*")):
        if path.is_file() and not is_link(path):
            found[path.relative_to(dest).as_posix()] = path.read_bytes()
    return found


def same_text(a: bytes, b: bytes) -> bool:
    """Equal apart from line endings (a Windows checkout may hold CRLF copies)."""
    return a.replace(b"\r\n", b"\n") == b.replace(b"\r\n", b"\n")


def compare(old: dict[str, bytes], new: dict[str, bytes]) -> tuple[list[str], list[str], list[str]]:
    added = sorted(p for p in new if p not in old)
    removed = sorted(p for p in old if p not in new)
    changed = sorted(p for p in new if p in old and not same_text(old[p], new[p]))
    return added, changed, removed


def write_tree(root: Path, files: dict[str, bytes]) -> None:
    root.mkdir()
    for relative, data in files.items():
        target = root.joinpath(*PurePosixPath(relative).parts)
        if root.resolve() not in target.resolve().parents:
            raise RefreshError(f"refusing to write outside the snapshot: {relative}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def holds(dest: Path, manifest: bytes) -> bool:
    """True when `dest` is a real directory whose manifest has exactly these bytes."""
    path = dest / MANIFEST
    try:
        return (not is_link(dest) and dest.is_dir() and not is_link(path) and path.is_file()
                and path.read_bytes() == manifest)
    except OSError:
        return False


def swap_in(new_tree: Path, dest: Path, manifest: bytes) -> Path | None:
    """Put `new_tree` at `dest`; return a leftover directory that could not be removed, if any.

    The work happens in a staging directory that this call creates for itself next to
    `dest` (so the renames stay on one volume): the new tree is copied to `new` in it,
    and the previous snapshot is moved to `old` in it. The previous snapshot is
    deleted only once the new tree has left `new` and `dest` holds `manifest`. If the
    new tree does not get there, the previous one is moved back when `dest` is still
    free (RefreshError); otherwise it stays in the staging directory and Stranded
    names it. Something that turns up at `new` after the rename is left alone.
    """
    try:
        staging = Path(tempfile.mkdtemp(prefix=f".{dest.name}-swap-", dir=dest.parent))
    except OSError as exc:
        raise RefreshError(f"could not create a staging directory next to {dest}: {exc}") from None
    incoming, outgoing = staging / "new", staging / "old"
    try:
        shutil.copytree(new_tree, incoming)
    except OSError as exc:
        remove_tree(staging)  # created by this call, so nothing in it belongs to anyone else
        raise RefreshError(f"could not write the new snapshot next to {dest}: {exc}") from None
    had_old = dest.exists()
    if had_old:
        try:
            os.rename(dest, outgoing)
        except OSError as exc:
            remove_tree(staging)
            raise RefreshError(f"could not move {dest} aside: {exc}") from None
    renamed = False
    try:
        os.rename(incoming, dest)
        renamed = True
        if os.path.lexists(incoming):
            problem = f"{incoming} exists again after the swap and was left alone"
        elif not holds(dest, manifest):
            problem = "it does not hold the new snapshot after the swap"
        else:
            problem = None
    except OSError as exc:
        problem = str(exc)
    if problem is None:
        if had_old:
            remove_tree(outgoing)  # the previous snapshot
        remove_if_empty(staging)  # anything else in it was not put there by this call
        return staging if staging.exists() else None
    if not renamed:
        remove_tree(incoming)  # still the copy this call wrote
    if not had_old:
        remove_if_empty(staging)
        raise RefreshError(f"could not put the new snapshot at {dest}: {problem}")
    if not os.path.lexists(dest):
        try:
            os.rename(outgoing, dest)
        except OSError:
            pass
        else:
            remove_if_empty(staging)
            raise RefreshError(f"could not replace {dest}: {problem}")
    raise Stranded(
        f"could not replace {dest} ({problem}), and the previous snapshot could not be moved back: "
        f"it is kept in {outgoing}. Check what is at {dest}, move it away, move {outgoing} "
        f"back to {dest}, and delete {staging}"
    )


def remove_if_empty(path: Path) -> None:
    try:
        path.rmdir()
    except OSError:
        pass  # something is still in it; the message names it


def check_start(dest: Path) -> None:
    if shutil.which("git") is None:
        raise CannotStart("the git command was not found on PATH")
    if is_link(dest):
        raise CannotStart(f"{dest} is a link; refresh the real directory instead")
    if dest.exists() and not dest.is_dir():
        raise CannotStart(f"{dest} exists and is not a directory")
    leftovers = sorted(dest.parent.glob(f".{dest.name}-swap-*"))
    if leftovers:
        names = ", ".join(p.name for p in leftovers)
        raise CannotStart(
            f"an earlier run was interrupted and left {names} in {dest.parent}. "
            f"If {dest.name}/ is missing or does not hold a snapshot, move it away and move the "
            f"'old' directory inside the leftover back to {dest.name}; then delete the leftovers and run again"
        )


def show(label: str, paths: list[str], limit: int = 12) -> None:
    if not paths:
        return
    print(f"  {label} ({len(paths)}):")
    for path in paths[:limit]:
        print(f"    {path}")
    if len(paths) > limit:
        print(f"    ... {len(paths) - limit} more")


def refresh(repository: str, ref: str | None, dest: Path, work_parent: Path | None, dry_run: bool) -> int:
    check_start(dest)
    work = Path(tempfile.mkdtemp(prefix="meep-snapshot-", dir=work_parent))
    try:
        files, manifest = fetch_lean_set(repository, ref, work)
        new = dict(files)
        new[MANIFEST] = manifest_bytes(manifest)
        added, changed, removed = compare(current_files(dest), new)

        name = manifest["describe"] or manifest["commit"][:12]
        print(f"upstream: {manifest['repository']} {manifest['ref']} at {name} ({manifest['commit_date']})")
        print(f"snapshot: {manifest['files']} files, {sum(len(d) for d in files.values()) / 1e6:.1f} MB")
        if not (added or changed or removed):
            print("already current: nothing to change")
            return 0
        show("new", added)
        show("changed", changed)
        show("removed", removed)
        if dry_run:
            print(f"dry run: nothing written to {dest}")
            return 0

        write_tree(work / "new", new)
        leftover = swap_in(work / "new", dest, new[MANIFEST])
        print(f"refreshed {dest}")
        if leftover is not None:
            print(f"note: {leftover} could not be removed completely; look at what is left in it and delete it",
                  file=sys.stderr)
        print("next: run the skill tests; they check the commands and headings named in SKILL.md and references/")
        return 0
    finally:
        remove_tree(work)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Replace this skill's doc/ directory with the lean set from upstream Meep."
    )
    parser.add_argument("--ref", help="Branch, tag or commit to take (default: the upstream default branch).")
    parser.add_argument("--repo", default=UPSTREAM, help=f"Repository to read (default: {UPSTREAM}).")
    parser.add_argument("--dry-run", action="store_true", help="Report what would change and write nothing.")
    parser.add_argument(
        "--work-dir",
        type=Path,
        help="Existing directory in which to create the temporary work directory (default: the system one).",
    )
    args = parser.parse_args(argv)
    if args.work_dir is not None and not args.work_dir.is_dir():
        parser.error(f"--work-dir {args.work_dir} is not an existing directory")

    try:
        return refresh(args.repo, args.ref, SKILL_ROOT / "doc", args.work_dir, args.dry_run)
    except CannotStart as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Stranded as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except RefreshError as exc:
        print(f"error: {exc}. The previous snapshot is unchanged.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
