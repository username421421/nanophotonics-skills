#!/usr/bin/env python3
"""Install the skills in this repository into local skill homes, or check them.

    python install_skills.py --check        compare only, change nothing
    python install_skills.py --dry-run      show what an install would do
    python install_skills.py                install into every skill home found
    python install_skills.py --claude --skill meep
    python install_skills.py --dest ~/.agents/skills

Files are compared by content with line endings normalised, so a CRLF checkout
and an LF checkout count as equal.

The installer only replaces or removes a destination file it can recognise as
this bundle's own: one whose content matches what the previous install recorded
for that path, or one identical to a version this repository tracked at that
path in the past. Everything else is left alone and reported:

  conflict   differs from the source and is not a recognised version (a local
             edit, or someone else's file at the same path); overwritten only
             with --force
  stale      a recognised file the source no longer has; deleted only with --prune
  unmanaged  any other extra file; never deleted
  unsafe     the path leaves the skill directory through a link; never written

A destination skill that is itself a link, or that has its own .git directory,
is skipped. --allow-nested-git updates the working files of such a checkout;
the .git directory is never touched.

Every path is checked again immediately before it is changed: if a file was
edited, or a link appeared, after the comparison, it is left alone and the
command exits 1. New content is written beside the old file and swapped in.

Standard library only. Python 3.9+. Recognising old versions needs git and the
repository history; without them more files are reported as conflicts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

MANIFEST_NAME = ".skills-bundle-manifest.json"
SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".ipynb_checkpoints",
    ".venv",
    "venv",
}
SKIP_SUFFIXES = {".pyc", ".pyo"}
LIST_LIMIT = 12


def is_skipped(rel: Path) -> bool:
    """True for caches, nested repositories and this installer's own manifest."""
    return (
        any(part in SKIP_DIRS for part in rel.parts)
        or rel.suffix in SKIP_SUFFIXES
        or rel.name == MANIFEST_NAME
    )


def real(path: Path) -> str:
    """Case-normalised path with every link and junction resolved."""
    return os.path.normcase(os.path.realpath(path))


def is_within(path: Path, base: Path) -> bool:
    """True when path, after resolving links, is base or lies under it."""
    try:
        return os.path.commonpath([real(path), real(base)]) == real(base)
    except ValueError:  # different drives
        return False


def is_plain(path: Path, base: Path) -> bool:
    """True when path is base or lies under it with no link anywhere on the way."""
    return real(path) == os.path.normcase(os.path.abspath(path)) and is_within(path, base)


def enclosing_work_tree(path: Path) -> Path | None:
    """The nearest directory at or above path that holds a .git entry."""
    for candidate in (path, *path.parents):
        if os.path.lexists(candidate / ".git"):
            return candidate
    return None


def walk_files(root: Path) -> list[str]:
    """Relative POSIX paths of the files under root, without following links out of it."""
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        dirnames[:] = [
            name for name in dirnames if name not in SKIP_DIRS and is_within(here / name, root)
        ]
        for name in filenames:
            rel = (here / name).relative_to(root)
            if not is_skipped(rel):
                found.append(rel.as_posix())
    return sorted(found)


def run_git(directory: Path, *args: str) -> str | None:
    """stdout of a git command, or None when git is missing or the command fails."""
    try:
        proc = subprocess.run(["git", "-C", str(directory), *args], capture_output=True, check=False)
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.decode("utf-8", "surrogateescape")


def git_files(skill_dir: Path) -> list[str] | None:
    """Tracked plus untracked-but-not-ignored files, or None when git cannot say."""
    listing = run_git(skill_dir, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    if listing is None:
        return None
    names = [name for name in listing.split("\0") if name]
    kept = sorted({name for name in names if (skill_dir / name).is_file() and not is_skipped(Path(name))})
    return kept or None


def source_files(skill_dir: Path) -> list[str]:
    return git_files(skill_dir) or walk_files(skill_dir)


def normalised(path: Path) -> bytes:
    """File content; text files have CRLF folded to LF."""
    data = path.read_bytes()
    if b"\0" not in data[:8192]:
        data = data.replace(b"\r\n", b"\n")
    return data


def digest(path: Path) -> str:
    return hashlib.sha256(normalised(path)).hexdigest()


def git_blob_id(path: Path) -> str:
    """The git blob id this file would have, with text line endings folded to LF."""
    data = normalised(path)
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def shipped_blobs(skill_dir: Path) -> dict[str, set[str]]:
    """Blob ids of every file this repository has ever tracked under skill_dir.

    Lets a destination file be recognised as an old version of ours even when
    no manifest exists yet. Empty when git or the history is unavailable.
    """
    # One raw diff record per change, so identical content at two paths is
    # recorded under both (rev-list --objects would name each blob only once).
    listing = run_git(
        skill_dir, "log", "--all", "--root", "-m", "--no-renames", "--raw", "--no-abbrev",
        "-z", "--format=", "--relative", "--", ".",
    )
    if listing is None:
        return {}
    history: dict[str, set[str]] = {}
    tokens = listing.split("\0")
    index = 0
    while index < len(tokens) - 1:
        fields = tokens[index].lstrip("\n").split()
        if len(fields) >= 5 and fields[0].startswith(":"):
            # :old_mode new_mode old_blob new_blob status, then the path
            key = os.path.normcase(tokens[index + 1])
            for blob in fields[2:4]:
                if blob.strip("0"):
                    history.setdefault(key, set()).add(blob)
            index += 2
        else:
            index += 1
    return history


def load_manifest(dest_skill: Path) -> dict:
    path = dest_skill / MANIFEST_NAME
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def recorded_digests(manifest: dict) -> dict[str, str]:
    """Path -> content hash for everything a previous install wrote or carried as stale."""
    recorded: dict[str, str] = {}
    for section in ("stale", "files"):
        entries = manifest.get(section)
        if isinstance(entries, dict):
            recorded.update({os.path.normcase(name): value for name, value in entries.items()})
    return recorded


@dataclass
class Plan:
    skill: str
    source: Path
    dest: Path
    add: list[str] = field(default_factory=list)
    update: list[str] = field(default_factory=list)
    same: list[str] = field(default_factory=list)
    conflict: list[str] = field(default_factory=list)
    stale: list[str] = field(default_factory=list)
    unmanaged: list[str] = field(default_factory=list)
    unsafe: list[str] = field(default_factory=list)
    digests: dict[str, str] = field(default_factory=dict)
    seen: dict[str, str] = field(default_factory=dict)  # destination content when it was checked
    stale_digests: dict[str, str] = field(default_factory=dict)
    nested_git: bool = False
    linked: bool = False
    blocked: str = ""

    @property
    def in_sync(self) -> bool:
        if self.linked:
            return True
        if self.blocked and not self.digests:
            return False  # skipped before anything could be compared
        return not (self.add or self.update or self.conflict or self.stale or self.unsafe)


def make_plan(skill_src: Path, dest_skill: Path, allow_nested_git: bool = False) -> Plan:
    """Compare one source skill with one destination. Reads only; never writes."""
    plan = Plan(skill_src.name, skill_src, dest_skill)
    if os.path.lexists(dest_skill):
        if real(dest_skill) == real(skill_src):
            plan.linked = True
            return plan
        if real(dest_skill) != os.path.normcase(os.path.abspath(dest_skill)):
            plan.blocked = f"destination is a link to {os.path.realpath(dest_skill)}; not touched"
            return plan
        if not dest_skill.is_dir():
            plan.blocked = "destination exists and is not a directory; not touched"
            return plan

    plan.nested_git = os.path.lexists(dest_skill / ".git")
    if plan.nested_git and not allow_nested_git:
        plan.blocked = (
            "destination is an independent checkout (it has its own .git); "
            "pass --allow-nested-git to update its working files"
        )

    files = source_files(skill_src)
    recorded = recorded_digests(load_manifest(dest_skill))
    history: dict[str, set[str]] | None = None
    safe_parents: dict[Path, bool] = {}

    def inside(target: Path) -> bool:
        parent = target.parent
        if parent not in safe_parents:
            safe_parents[parent] = is_plain(parent, dest_skill)
        return safe_parents[parent] and not target.is_symlink()

    def ours(rel: str, target: Path, current: str) -> bool:
        nonlocal history
        key = os.path.normcase(rel)
        if recorded.get(key) == current:
            return True
        if history is None:
            history = shipped_blobs(skill_src)
        return git_blob_id(target) in history.get(key, ())

    for rel in files:
        wanted = digest(skill_src / rel)
        plan.digests[rel] = wanted
        target = dest_skill / rel
        if not inside(target):
            plan.unsafe.append(rel)
        elif not os.path.lexists(target):
            plan.add.append(rel)
        elif not target.is_file():
            plan.conflict.append(rel)
        else:
            current = digest(target)
            if current == wanted:
                plan.same.append(rel)
                continue
            plan.seen[rel] = current
            (plan.update if ours(rel, target, current) else plan.conflict).append(rel)

    if dest_skill.is_dir():
        wanted_names = {os.path.normcase(name) for name in files}
        for rel in walk_files(dest_skill):
            if os.path.normcase(rel) in wanted_names:
                continue
            target = dest_skill / rel
            current = digest(target) if inside(target) and target.is_file() else ""
            if current and ours(rel, target, current):
                plan.stale.append(rel)
                plan.stale_digests[rel] = current
            else:
                plan.unmanaged.append(rel)
    return plan


def source_state(source: Path) -> dict:
    head = run_git(source, "rev-parse", "HEAD")
    if head is None:
        return {"commit": None, "dirty": None}
    return {"commit": head.strip(), "dirty": bool((run_git(source, "status", "--porcelain", "--", ".") or "").strip())}


@dataclass
class Outcome:
    written: int = 0
    forced: int = 0
    removed: int = 0
    skipped: list[str] = field(default_factory=list)  # changed, or became unsafe, after it was checked
    manifest_written: bool = False


def destination_guard(plan: Plan, allow_nested_git: bool) -> str:
    """Why this destination must not be touched right now, or an empty string."""
    dest = plan.dest
    if not os.path.lexists(dest):
        return ""
    if real(dest) != os.path.normcase(os.path.abspath(dest)):
        return "destination is a link"
    if not dest.is_dir():
        return "destination is not a directory"
    if os.path.lexists(dest / ".git") and not allow_nested_git:
        return "destination has its own .git"
    return ""


def unchanged_since_plan(plan: Plan, rel: str, expected: str | None) -> bool:
    """Re-check one destination path immediately before it is changed.

    expected is the content hash seen while planning, or None when the path
    must still be absent.
    """
    target = plan.dest / rel
    if target.is_symlink() or not is_plain(target.parent, plan.dest):
        return False
    if expected is None:
        return not os.path.lexists(target)
    return target.is_file() and digest(target) == expected


def swap_in(target: Path, write, mode_from: Path | None = None) -> None:
    """Fill a new file beside target and swap it in.

    The new file is created exclusively under an unpredictable name, so a link
    or file planted at that name cannot redirect the write, and only the file
    created here is ever removed. Nothing is truncated in place, and a hard
    link that shares the old content with a file elsewhere is replaced rather
    than written through.
    """
    fd, name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".skills-tmp")
    try:
        try:
            handle = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with handle:
            write(handle)
        if mode_from is not None:
            shutil.copymode(mode_from, name)
        else:
            os.chmod(name, 0o644)
        os.replace(name, target)
    finally:
        if os.path.lexists(name):  # still present only when the swap did not happen
            os.unlink(name)


def replace_file(source: Path, target: Path) -> None:
    """Replace target with a copy of source."""

    def write(handle) -> None:
        with open(source, "rb") as stream:
            shutil.copyfileobj(stream, handle)

    swap_in(target, write, mode_from=source)


def apply_plan(plan: Plan, prune: bool, force: bool, state: dict, allow_nested_git: bool = False) -> Outcome:
    """Carry out a plan, re-checking every path just before it is changed."""
    outcome = Outcome()
    reason = destination_guard(plan, allow_nested_git)
    if reason:
        outcome.skipped.append(f"(whole skill) {reason}")
        return outcome

    in_sync = set(plan.same)
    jobs = [(rel, None, False) for rel in plan.add]
    jobs += [(rel, plan.seen[rel], False) for rel in plan.update]
    if force:
        jobs += [(rel, plan.seen.get(rel, ""), True) for rel in plan.conflict]
    for rel, expected, forced in jobs:
        target = plan.dest / rel
        try:
            if expected == "" or not is_plain(target.parent, plan.dest):
                outcome.skipped.append(rel)  # not a regular file, or the path now crosses a link
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if not unchanged_since_plan(plan, rel, expected):
                outcome.skipped.append(rel)
                continue
            replace_file(plan.source / rel, target)
        except OSError as exc:
            outcome.skipped.append(f"{rel} ({exc.__class__.__name__})")
            continue
        in_sync.add(rel)
        if forced:
            outcome.forced += 1
        else:
            outcome.written += 1

    still_stale: dict[str, str] = {}
    for rel in plan.stale:
        expected = plan.stale_digests[rel]
        if not prune:
            still_stale[rel] = expected
            continue
        target = plan.dest / rel
        try:
            if not unchanged_since_plan(plan, rel, expected):
                outcome.skipped.append(rel)
                continue
            target.unlink()
        except OSError as exc:
            outcome.skipped.append(f"{rel} ({exc.__class__.__name__})")
            continue
        outcome.removed += 1
        parent = target.parent
        while parent != plan.dest and is_plain(parent, plan.dest) and parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
            parent = parent.parent

    manifest = {
        "skill": plan.skill,
        "source_commit": state.get("commit"),
        "source_dirty": state.get("dirty"),
        "installed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": {rel: plan.digests[rel] for rel in sorted(in_sync)},
        "stale": dict(sorted(still_stale.items())),
    }
    manifest_path = plan.dest / MANIFEST_NAME
    try:
        plan.dest.mkdir(parents=True, exist_ok=True)
        if destination_guard(plan, allow_nested_git) or manifest_path.is_symlink():
            raise OSError("the manifest path is not a plain file inside the skill directory")
        if os.path.lexists(manifest_path) and not manifest_path.is_file():
            raise OSError("the manifest path is not a regular file")
        body = (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode("utf-8")
        swap_in(manifest_path, lambda handle: handle.write(body))
        outcome.manifest_written = True
    except OSError:
        outcome.skipped.append(f"{MANIFEST_NAME} (not written)")
    return outcome


def default_homes() -> dict[str, Path]:
    home = Path.home()
    return {
        "codex": Path(os.environ.get("CODEX_HOME") or home / ".codex") / "skills",
        "claude": Path(os.environ.get("CLAUDE_CONFIG_DIR") or home / ".claude") / "skills",
    }


def describe(plan: Plan, verbose: bool) -> list[str]:
    if plan.linked:
        return [f"  {plan.skill}: destination is the source directory itself, nothing to do"]
    total = len(plan.digests)
    if plan.blocked and not total:
        return [f"  {plan.skill}: skipped - {plan.blocked}"]
    if plan.in_sync and not plan.unmanaged:
        lines = [f"  {plan.skill}: in sync ({total} files)"]
    else:
        lines = [
            f"  {plan.skill}: {len(plan.add)} to add, {len(plan.update)} to update, "
            f"{len(plan.conflict)} conflicts, {len(plan.stale)} stale, "
            f"{len(plan.unmanaged)} unmanaged ({total} files in source)"
        ]
    if plan.blocked and plan.in_sync:
        lines.append("    note: destination has its own .git directory; nothing needs changing")
    elif plan.blocked:
        lines.append(f"    skipped - {plan.blocked}")
    elif plan.nested_git:
        lines.append("    note: destination has its own .git directory; only its working files are touched")
    groups = (
        ("+", "add", plan.add),
        ("~", "update", plan.update),
        ("!", "conflict, kept unless --force (not a version this bundle shipped)", plan.conflict),
        ("-", "stale, removed only with --prune", plan.stale),
        ("?", "unmanaged, never removed", plan.unmanaged),
        ("x", "unsafe, never written (path leaves the skill directory through a link)", plan.unsafe),
    )
    for mark, label, names in groups:
        if not names:
            continue
        shown = names if verbose else names[:LIST_LIMIT]
        lines.append(f"    {label}:")
        lines.extend(f"      {mark} {name}" for name in shown)
        if len(shown) < len(names):
            lines.append(f"      ... {len(names) - len(shown)} more (use --verbose)")
    return lines


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Install the bundled skills into local skill homes, or check installed copies.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="compare only; exit 1 when a copy is out of date")
    mode.add_argument("--dry-run", action="store_true", help="show what an install would change; write nothing")
    parser.add_argument("--codex", action="store_true", help="target $CODEX_HOME/skills or ~/.codex/skills")
    parser.add_argument("--claude", action="store_true", help="target $CLAUDE_CONFIG_DIR/skills or ~/.claude/skills")
    parser.add_argument("--dest", action="append", default=[], metavar="DIR", help="another skills directory (repeatable)")
    parser.add_argument("--skill", action="append", default=[], metavar="NAME", help="limit to this skill (repeatable)")
    parser.add_argument("--source", metavar="DIR", help="skills directory to install from (default: ./skills beside this script)")
    parser.add_argument("--prune", action="store_true", help="delete stale files: recognised files of this bundle that the source no longer has")
    parser.add_argument("--force", action="store_true", help="overwrite conflicts: destination files that differ and are not a recognised version")
    parser.add_argument("--allow-nested-git", action="store_true", help="update the working files of a destination skill that has its own .git")
    parser.add_argument("--verbose", action="store_true", help="list every file instead of the first few")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    source = Path(args.source).expanduser() if args.source else Path(__file__).resolve().parent / "skills"
    if not source.is_dir():
        print(f"error: skills directory not found: {source}", file=sys.stderr)
        return 2
    available = {path.name: path for path in sorted(source.iterdir()) if (path / "SKILL.md").is_file()}
    unknown = [name for name in args.skill if name not in available]
    if unknown:
        print(f"error: unknown skill(s): {', '.join(unknown)}; available: {', '.join(available)}", file=sys.stderr)
        return 2
    selected = [available[name] for name in (args.skill or available)]
    if not selected:
        print(f"error: no skills with a SKILL.md under {source}", file=sys.stderr)
        return 2

    homes = default_homes()
    destinations: list[tuple[str, Path]] = []
    if args.codex:
        destinations.append(("codex", homes["codex"]))
    if args.claude:
        destinations.append(("claude", homes["claude"]))
    destinations.extend(("dest", Path(item).expanduser()) for item in args.dest)
    if not destinations:
        destinations = [(label, path) for label, path in homes.items() if path.parent.is_dir()]
    if not destinations:
        print("error: no skill home found; pass --codex, --claude or --dest DIR", file=sys.stderr)
        return 2

    state = source_state(source)
    out_of_date = False
    incomplete = False
    for label, dest_root in destinations:
        # The home itself may be reached through a link; resolve it once so that
        # only links below it count as leaving the destination.
        real_root = Path(os.path.realpath(dest_root))
        shown = str(dest_root) if real(dest_root) == os.path.normcase(os.path.abspath(dest_root)) else f"{dest_root} -> {real_root}"
        print(f"== {label}: {shown}")
        if os.path.lexists(real_root) and not real_root.is_dir():
            print("  skipped - destination is not a directory")
            out_of_date = incomplete = True
            continue
        work_tree = enclosing_work_tree(real_root)
        if work_tree is not None:
            print(f"  note: this destination is inside the git work tree at {work_tree}")
        for skill_src in selected:
            plan = make_plan(skill_src, real_root / skill_src.name, args.allow_nested_git)
            for line in describe(plan, args.verbose):
                print(line)
            out_of_date = out_of_date or not plan.in_sync
            if plan.linked or plan.blocked or args.check or args.dry_run:
                continue
            outcome = apply_plan(plan, args.prune, args.force, state, args.allow_nested_git)
            kept = 0 if args.force else len(plan.conflict)
            print(
                f"    installed: {outcome.written} written, {outcome.forced} conflicts overwritten, "
                f"{outcome.removed} removed" + (f"; {kept} conflicts kept" if kept else "")
            )
            if outcome.skipped:
                incomplete = True
                print("    left alone because they changed or became unsafe after being checked:")
                for name in outcome.skipped if args.verbose else outcome.skipped[:LIST_LIMIT]:
                    print(f"      * {name}")
                if not args.verbose and len(outcome.skipped) > LIST_LIMIT:
                    print(f"      ... {len(outcome.skipped) - LIST_LIMIT} more (use --verbose)")

    if args.check:
        print("result: out of date" if out_of_date else "result: all checked copies are in sync")
        return 1 if out_of_date else 0
    return 1 if incomplete and not args.dry_run else 0


if __name__ == "__main__":
    sys.exit(main())
