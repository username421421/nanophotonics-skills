#!/usr/bin/env python3
"""Rebuild the bundled FDTDX snapshot in ``doc/`` from the newest upstream.

    python scripts/refresh_snapshot.py

clones upstream, exports one commit of the package and one of the tutorial
notebooks, and replaces ``doc/`` with:

    package-src/fdtdx/      package source
    examples/               official example scripts
    tests/                  upstream tests (usage evidence; they are not run)
    notebooks/              tutorial notebooks as Markdown: prose, code, short text outputs
    sphinx/                 documentation pages (*.rst)
    api-index.json          public API: signatures, docstrings, fields, members
    README.md, pyproject.toml
    snapshot-manifest.json  repositories, requested refs, resolved commits, file counts

Everything except the notebooks comes from one commit of the FDTDX repository
(``--commit``: a branch, tag or commit, default ``main``). The notebooks come
from the separate notebook repository and can lag the package.

Needs Python 3.11 or newer, ``git``, and for the API index either ``uv`` (a
throwaway CPU-only environment is built from PyPI) or ``--api-python`` naming an
interpreter that already has the FDTDX dependencies. Network: the two
repositories and, with ``uv``, PyPI. No simulation runs.

What it touches: the new snapshot is built in a ``.refresh-*`` directory beside
``doc/`` and swapped in only when it is complete, so a failed run leaves the old
snapshot as it was. Clones, the export and the environment live in a temporary
work directory (``--work-dir`` chooses its parent). Both directories are created
by the run and removed when it ends. A repository given as a local path is
cloned like a URL and never modified, and its path is not written to the
manifest; a URL is written without its user, password, query or fragment.

The old snapshot is deleted only after the new one is confirmed in ``doc/``: the
staged copy has moved there and its manifest is a regular file with the bytes
this run wrote. If
the swap fails and the old snapshot cannot be put back (for example because
something else created ``doc/`` meanwhile), it stays in ``.refresh-*/old``, the
error names that path, and later runs refuse to start until it is moved back or
deleted.

Exit status: 0 refreshed; 1 failed, with the old snapshot in ``doc/`` or kept at
the path printed.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

SKILL_ROOT = Path(__file__).resolve().parents[1]
DOC_ROOT = SKILL_ROOT / "doc"
BUILD_API_INDEX = Path(__file__).resolve().with_name("build_api_index.py")
TOOL = "skills/fdtdx/scripts/refresh_snapshot.py"

FDTDX_URL = "https://github.com/ymahlau/fdtdx"
NOTEBOOKS_URL = "https://github.com/ymahlau/fdtdx-notebooks"

MANIFEST_NAME = "snapshot-manifest.json"
API_INDEX_NAME = "api-index.json"
STAGING_PREFIX = ".refresh-"
ROOT_FILES = ("README.md", "pyproject.toml")
#: Longest text output kept per notebook cell.
MAX_OUTPUT_LINES = 40
#: Reprs of display objects say nothing without the figure or video they stand for.
DISPLAY_REPR_RE = re.compile(r"^<[^<>\n]*(?: object| size [^<>\n]*)>$")


class RefreshError(RuntimeError):
    pass


def log(message: str) -> None:
    print(message, flush=True)


URL_IN_TEXT = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)(\S*)")
CLOSING = re.compile(r"['\")\],;:]*$")
URL_PARTS = re.compile(r"(?i)([a-z][a-z0-9+.-]*)://([^/?#]*)([^?#]*)(.*)", re.DOTALL)
HOST = re.compile(r"(?i)(?:[a-z0-9_-]+(?:\.[a-z0-9_-]+)*|\[[0-9a-f:.]+\])(?::\d+)?")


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
    """Drop the user, password, query, and fragment from URLs quoted in a message."""
    return URL_IN_TEXT.sub(_scrubbed_url, text)


def run(cmd: list[str], *, env: dict[str, str] | None = None) -> bytes:
    try:
        done = subprocess.run(cmd, capture_output=True, env=env, check=False)
    except FileNotFoundError as exc:
        raise RefreshError(f"required program not found: {cmd[0]}") from exc
    if done.returncode != 0:
        # git quotes the URLs it was given; scrub before cutting, so no URL loses its start.
        tail = scrub(done.stderr.decode("utf-8", errors="replace")).strip()[-2000:]
        raise RefreshError(f"command failed ({done.returncode}): {scrub(' '.join(cmd[:6]))} ...\n{tail}")
    return done.stdout


def git(repo: Path, *args: str) -> str:
    # autocrlf off so `git archive` emits the committed bytes on Windows too.
    out = run(["git", "-C", str(repo), "-c", "core.autocrlf=false", "-c", "core.eol=lf", *args])
    return out.decode("utf-8", errors="replace").strip()


def is_link(path: Path) -> bool:
    """True for a symbolic link or a Windows junction; the path itself is not followed."""
    try:
        info = os.lstat(path)
    except OSError:
        return False
    reparse = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & reparse)


def remove_tree(path: Path) -> None:
    """Remove a directory this run created, including read-only git pack files on Windows."""

    def retry(func: Callable[..., Any], target: str, _exc: Any) -> None:
        try:
            os.chmod(target, stat.S_IWRITE)
            func(target)
        except OSError:
            pass

    if not path.exists():
        return
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=retry)
    else:
        shutil.rmtree(path, onerror=retry)


def rename(src: Path, dst: Path) -> None:
    """``os.replace`` with a short wait for a scanner or indexer to let go on Windows."""
    for attempt in range(5):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.4)


# --------------------------------------------------------------------------
# Repositories
# --------------------------------------------------------------------------


def repository_label(spec: str) -> str:
    """How the manifest names a repository: its URL without credentials, query or fragment; never a local path.

    A URL whose parts cannot be told apart for certain (an "@" after the host, or a
    host that does not look like one) is recorded as "remote repository".
    """
    text = spec.strip()
    url = URL_PARTS.fullmatch(text)
    if url:
        scheme, authority, path, rest = url.groups()
        if scheme.lower() == "file":
            return "local repository"
        host = authority.rpartition("@")[2]  # everything up to the last "@" is a user or password
        if not HOST.fullmatch(host) or "@" in path or "@" in rest:
            return "remote repository"  # the parts cannot be told apart for certain
        path = path.rstrip("/").removesuffix(".git").rstrip("/")
        return f"{scheme.lower()}://{host}{path}"
    # git's scp-like form, [user@]host:path; a one-letter host is a Windows drive.
    scp = re.fullmatch(r"(?:[^@/\\]+@)?([^@/\\:]+):(.+)", text, re.DOTALL)
    if scp and len(scp.group(1)) > 1:
        path = scp.group(2).rstrip("/").removesuffix(".git").rstrip("/")
        return f"{scp.group(1)}:{path}"
    return "local repository"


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


def clone(spec: str, dest: Path) -> Path:
    """Clone ``spec`` (a URL or a local path) into ``dest``, which this run owns."""
    check_repository(spec)
    log(f"cloning {repository_label(spec)}")
    # --no-hardlinks: a local source repository shares no files with the clone.
    run(["git", "clone", "--quiet", "--no-checkout", "--no-hardlinks", "--", spec, str(dest)])
    return dest


def resolve_commit(repo: Path, rev: str) -> dict[str, str]:
    """Resolve a branch, tag or commit in a fresh clone; a branch means the remote branch."""
    for candidate in (f"origin/{rev}", rev):
        try:
            sha = git(repo, "rev-parse", "--verify", "--quiet", f"{candidate}^{{commit}}")
        except RefreshError:
            continue
        if sha:
            break
    else:
        raise RefreshError(f"cannot resolve {rev!r} in {repository_label(git(repo, 'config', '--get', 'remote.origin.url'))}")
    try:
        describe = git(repo, "describe", "--tags", "--long", sha)
    except RefreshError:
        describe = ""  # no tag reachable
    return {
        "requested": rev,
        "commit": sha,
        "commit_date": git(repo, "log", "-1", "--format=%cI", sha),
        "describe": describe,
    }


def export_tree(repo: Path, sha: str, dest: Path) -> Path:
    """Write the regular files of commit ``sha`` into the new directory ``dest``."""
    dest.mkdir(parents=True)
    data = run(["git", "-C", str(repo), "-c", "core.autocrlf=false", "archive", "--format=tar", sha])
    extract_regular_files(data, dest)
    return dest


def member_target(dest: Path, name: str) -> Path:
    """Where archive member ``name`` goes inside ``dest``; refuse a name that could land anywhere else.

    Archive names use ``/``. A backslash or a drive colon would become a path
    separator or a drive when joined onto a Windows path, so both are refused
    outright, and the joined path must still resolve inside ``dest``.
    """
    parts = name.split("/")
    if "\\" in name or ":" in name or any(part in {"", ".", ".."} for part in parts):
        raise RefreshError(f"unsafe path in git archive: {name!r}")
    target = dest.joinpath(*parts)
    root = dest.resolve()
    resolved = target.resolve()
    if resolved == root or root not in resolved.parents:
        raise RefreshError(f"unsafe path in git archive: {name!r}")
    return target


def extract_regular_files(data: bytes, dest: Path) -> None:
    """Write the regular files of a tar archive into ``dest``; directories are implied, links skipped."""
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        for member in archive:
            if not member.isfile():
                continue
            target = member_target(dest, member.name)
            extracted = archive.extractfile(member)
            if extracted is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(extracted.read())


# --------------------------------------------------------------------------
# Building the new snapshot
# --------------------------------------------------------------------------


def copy_files(src: Path, dst: Path, pattern: str, recursive: bool = True) -> int:
    """Copy the regular files of ``src`` that match ``pattern`` into ``dst``; return their number."""
    if not src.is_dir():
        raise RefreshError(f"upstream has no {src.name}/ directory where one was expected")
    copied = 0
    for item in sorted(src.rglob(pattern) if recursive else src.glob(pattern)):
        if item.is_file() and not is_link(item):
            target = dst / item.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(item.read_bytes())
            copied += 1
    return copied


def output_text(output: dict[str, Any]) -> str:
    """Printed text of one notebook cell output; empty for figures, errors and stderr."""
    kind = output.get("output_type")
    if kind == "stream" and output.get("name", "stdout") == "stdout":
        text = output.get("text", "")
    elif kind == "execute_result":
        text = output.get("data", {}).get("text/plain", "")
    else:
        return ""
    if isinstance(text, list):
        text = "".join(text)
    lines = [line.rstrip() for line in text.strip("\n").splitlines()]
    if not lines or all(DISPLAY_REPR_RE.match(line.strip()) for line in lines):
        return ""
    if len(lines) > MAX_OUTPUT_LINES:
        lines = lines[:MAX_OUTPUT_LINES] + [f"... ({len(lines) - MAX_OUTPUT_LINES} more lines)"]
    return "\n".join(lines)


def notebook_to_markdown(path: Path) -> str:
    """Markdown cells verbatim, code cells fenced, printed text kept, figures dropped."""
    notebook = json.loads(path.read_text(encoding="utf-8"))
    metadata = notebook.get("metadata", {})
    language = (
        metadata.get("kernelspec", {}).get("language") or metadata.get("language_info", {}).get("name") or "python"
    )
    parts: list[str] = []
    for cell in notebook.get("cells", []):
        source = cell.get("source", "")
        if isinstance(source, list):
            source = "".join(source)
        if cell.get("cell_type") != "code":
            parts.append(source + "\n")
            continue
        parts.append(f"\n```{language}\n{source}\n```\n")
        printed = "\n".join(filter(None, (output_text(item) for item in cell.get("outputs", []))))
        if printed:
            parts.append(f"Output:\n\n```text\n{printed}\n```\n")
    return "\n".join(parts)


def convert_notebooks(export: Path, dst: Path) -> int:
    notebooks = sorted(path for path in export.rglob("*.ipynb") if ".ipynb_checkpoints" not in path.parts)
    for notebook in notebooks:
        target = (dst / notebook.relative_to(export)).with_suffix(".md")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(notebook_to_markdown(notebook), encoding="utf-8", newline="\n")
    return len(notebooks)


def build_api_index(export: Path, sha: str, version: str, output: Path, work: Path, api_python: str | None) -> int:
    """Index the public API of the exported commit and return the number of exports."""
    source_root = export / "src"
    if api_python:
        python = api_python
    else:
        venv = work / "api-venv"
        uv_env = dict(os.environ)
        uv_env.setdefault("UV_CACHE_DIR", str(work / "uv-cache"))
        log("api index: building a throwaway CPU-only environment with uv")
        run(["uv", "venv", "--quiet", "--python", sys.executable, str(venv)], env=uv_env)
        python = str(venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
        run(["uv", "pip", "install", "--quiet", "--python", python, str(export)], env=uv_env)
    env = dict(os.environ)
    env.update({"JAX_PLATFORMS": "cpu", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(source_root)})
    run(
        [
            python,
            str(BUILD_API_INDEX),
            "--source-root",
            str(source_root),
            "--source-commit",
            sha,
            "--package-version",
            version,
            "--output",
            str(output),
        ],
        env=env,
    )
    index = json.loads(output.read_text(encoding="utf-8"))
    entries = index.get("entries", [])
    if not entries:
        raise RefreshError("the API index is empty: the package exported nothing through __all__")
    if not any(entry.get("fields") for entry in entries if entry.get("kind") == "class"):
        raise RefreshError("the API index has no class fields; the field reader does not match this version of the package")
    return len(entries)


def count_files(path: Path) -> int:
    return sum(1 for item in path.rglob("*") if item.is_file()) if path.is_dir() else 0


def build_snapshot(args: argparse.Namespace, work: Path, new_doc: Path) -> dict[str, Any]:
    """Fill the empty directory ``new_doc`` with a complete snapshot and return its manifest."""
    repo = clone(args.repo, work / "fdtdx")
    commit = resolve_commit(repo, args.commit)
    log(f"fdtdx: {commit['commit']} ({commit['commit_date']}) {commit['describe']}")
    export = export_tree(repo, commit["commit"], work / "export-fdtdx")
    try:
        version = str(tomllib.loads((export / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"])
    except (OSError, KeyError, ValueError) as exc:
        raise RefreshError(f"cannot read the package version from upstream pyproject.toml: {exc}") from exc

    nb_repo = clone(args.notebooks_repo, work / "fdtdx-notebooks")
    nb_commit = resolve_commit(nb_repo, args.notebooks_commit)
    log(f"notebooks: {nb_commit['commit']} ({nb_commit['commit_date']})")
    nb_export = export_tree(nb_repo, nb_commit["commit"], work / "export-notebooks")

    files = {
        "package-src": copy_files(export / "src" / "fdtdx", new_doc / "package-src" / "fdtdx", "*.py"),
        "examples": copy_files(export / "examples", new_doc / "examples", "*.py"),
        "tests": copy_files(export / "tests", new_doc / "tests", "*.py"),
        "sphinx": copy_files(export / "docs" / "source", new_doc / "sphinx", "*.rst", recursive=False),
        "notebooks": convert_notebooks(nb_export, new_doc / "notebooks"),
    }
    for name in ROOT_FILES:
        if (export / name).is_file():
            (new_doc / name).write_bytes((export / name).read_bytes())
    exports = build_api_index(export, commit["commit"], version, new_doc / API_INDEX_NAME, work, args.api_python)
    log(f"api index: {exports} public exports")

    manifest = {
        "tool": TOOL,
        "refreshed_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "fdtdx": {"repository": repository_label(args.repo), **commit, "version": version},
        "notebooks": {"repository": repository_label(args.notebooks_repo), **nb_commit},
        "api_exports": exports,
        # The manifest itself is one of the files.
        "files": {**files, "total": count_files(new_doc) + 1},
    }
    (new_doc / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


# --------------------------------------------------------------------------
# Replacing the old snapshot
# --------------------------------------------------------------------------


def check_destination() -> None:
    """Refuse to replace anything that is not this skill's own snapshot directory."""
    if is_link(DOC_ROOT):
        raise RefreshError(f"{DOC_ROOT} is a link; refusing to replace what it points to")
    if not DOC_ROOT.exists():
        return
    if not DOC_ROOT.is_dir():
        raise RefreshError(f"{DOC_ROOT} is not a directory")
    if any(DOC_ROOT.iterdir()) and not ((DOC_ROOT / MANIFEST_NAME).is_file() or (DOC_ROOT / API_INDEX_NAME).is_file()):
        raise RefreshError(
            f"{DOC_ROOT} has content but neither {MANIFEST_NAME} nor {API_INDEX_NAME}; "
            "it does not look like a snapshot, so it was left alone"
        )


def swap_in(new_doc: Path, staging: Path) -> None:
    """Move the old snapshot into ``staging`` and the finished one into place.

    When the second move fails the old snapshot waits in ``staging/old``;
    ``settle`` decides what happens to it.
    """
    try:
        if DOC_ROOT.exists():
            rename(DOC_ROOT, staging / "old")
        rename(new_doc, DOC_ROOT)
    except OSError as exc:
        raise RefreshError(
            f"could not replace {DOC_ROOT} ({exc}). "
            "Close programs that hold files in it and run again."
        ) from exc


def holds_snapshot(manifest_bytes: bytes | None, staged: Path) -> bool:
    """True when ``doc/`` is the snapshot this run wrote.

    The staged copy must have moved (nothing is left at ``staged``), ``doc/`` must be
    a real directory, and its manifest a regular file with exactly these bytes.
    """
    if manifest_bytes is None or os.path.lexists(staged):
        return False
    if is_link(DOC_ROOT) or not DOC_ROOT.is_dir():
        return False
    manifest = DOC_ROOT / MANIFEST_NAME
    try:
        return not is_link(manifest) and manifest.is_file() and manifest.read_bytes() == manifest_bytes
    except OSError:
        return False


def settle(staging: Path, manifest_bytes: bytes | None) -> bool:
    """Deal with a moved-aside old snapshot. True when ``staging`` holds nothing that must be kept.

    The old snapshot may be deleted only when the new one is confirmed in place.
    Otherwise it goes back to ``doc/``, or, when that is impossible, it is kept
    where it is and the path is reported.
    """
    old_doc = staging / "old"
    if not os.path.lexists(old_doc):
        return True  # the old snapshot never moved
    if holds_snapshot(manifest_bytes, staging / "doc"):
        return True  # the new snapshot is in place
    if not os.path.lexists(DOC_ROOT):
        try:
            rename(old_doc, DOC_ROOT)
        except OSError as exc:
            print(
                f"error: the old snapshot is in {old_doc} and could not be moved back ({exc}); "
                f"move it to {DOC_ROOT} by hand",
                file=sys.stderr,
            )
            return False
        print(f"the old snapshot is back in {DOC_ROOT}", file=sys.stderr)
        return True
    print(
        f"error: {DOC_ROOT} was created by something else while the refresh ran, so the old snapshot "
        f"was not put back; it is kept in {old_doc}. Compare the two, move the one to keep to "
        f"{DOC_ROOT} by hand and delete the rest",
        file=sys.stderr,
    )
    return False


def stranded_snapshots() -> list[Path]:
    """Old snapshots that an interrupted run left in a staging directory."""
    return [path / "old" for path in sorted(SKILL_ROOT.glob(STAGING_PREFIX + "*")) if os.path.lexists(path / "old")]


def previous_commit() -> str:
    try:
        return json.loads((DOC_ROOT / MANIFEST_NAME).read_text(encoding="utf-8"))["fdtdx"]["commit"]
    except (OSError, ValueError, KeyError, TypeError):
        return ""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--commit", default="main", help="FDTDX branch, tag or commit (default: main)")
    parser.add_argument("--repo", default=FDTDX_URL, help="FDTDX repository: a URL or a local clone")
    parser.add_argument("--notebooks-commit", default="HEAD", help="notebook revision (default: the default branch)")
    parser.add_argument("--notebooks-repo", default=NOTEBOOKS_URL, help="notebook repository: a URL or a local clone")
    parser.add_argument(
        "--api-python",
        help="interpreter that already has the FDTDX dependencies; builds the API index without uv or PyPI",
    )
    parser.add_argument("--work-dir", type=Path, help="parent for the temporary work directory (default: the system's)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    work: Path | None = None
    staging: Path | None = None
    manifest: dict[str, Any] | None = None
    manifest_bytes: bytes | None = None
    code = 1
    try:
        stranded = stranded_snapshots()
        if stranded:
            raise RefreshError(
                "an interrupted run left an old snapshot in "
                + ", ".join(str(path) for path in stranded)
                + f". Compare it with {DOC_ROOT}, move the one to keep to {DOC_ROOT}, delete the rest, and run again"
            )
        check_destination()
        for leftover in sorted(SKILL_ROOT.glob(STAGING_PREFIX + "*")):
            log(f"note: {leftover} is left from an interrupted run and holds no snapshot; remove it when convenient")
        before = previous_commit()
        if args.work_dir is not None:
            args.work_dir.mkdir(parents=True, exist_ok=True)
        # mkdtemp never reuses a directory, so cleanup below removes only what this run made.
        work = Path(tempfile.mkdtemp(prefix="fdtdx-skill-refresh-", dir=args.work_dir))
        staging = Path(tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=SKILL_ROOT))
        new_doc = staging / "doc"
        new_doc.mkdir()
        manifest = build_snapshot(args, work, new_doc)
        manifest_bytes = (new_doc / MANIFEST_NAME).read_bytes()
        swap_in(new_doc, staging)
        if not holds_snapshot(manifest_bytes, new_doc):
            raise RefreshError(f"{DOC_ROOT} does not hold the new snapshot after the swap")
        code = 0
    except RefreshError as exc:
        print(f"error: {exc}", file=sys.stderr)
    finally:
        # Also reached on Ctrl-C between the two moves of the swap.
        if staging is not None and not settle(staging, manifest_bytes):
            staging = None  # it holds the only copy of the old snapshot
            code = 1
        for path in (staging, work):
            if path is not None:
                remove_tree(path)
                if path.exists():
                    log(f"note: could not remove {path}; remove it when convenient")
    if code != 0 or manifest is None:
        return 1
    after = manifest["fdtdx"]["commit"]
    moved = "unchanged" if before == after else f"was {before[:12] or 'not recorded'}"
    log(f"snapshot: fdtdx {after[:12]} {manifest['fdtdx']['describe']} ({moved}), {manifest['files']['total']} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
