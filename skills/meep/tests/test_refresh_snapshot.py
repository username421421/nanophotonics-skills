"""Tests for scripts/refresh_snapshot.py against a local git repository (no network).

A small repository with upstream Meep's layout is built in a temporary
directory and read through a `file://` URL. The script is copied into a
temporary skill directory, so it replaces that directory's `doc/` and never
the bundled snapshot.

Run from the repository root:
    python -m unittest discover -s skills/meep/tests -v
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SKILL_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = SKILL_ROOT / "scripts" / "refresh_snapshot.py"
HAVE_GIT = shutil.which("git") is not None
COMMIT_DATE = "2030-01-02T03:04:05+02:00"

# Upstream path -> content of the first commit (tag v1.0.0). True marks what the lean set takes.
FIRST_COMMIT = {
    "NEWS.md": (b"# Notes\n\n## Meep 1.0.0\n", True),
    "README.md": (b"# Upstream\n", False),
    "LICENSE": (b"licence text\n", False),
    "doc/mkdocs.yml": (b"site_name: x\n", False),
    "doc/bfast/notes.md": (b"# Derivation\n", False),
    "doc/docs/index.md": (b"# Index\n", True),
    "doc/docs/Python_User_Interface.md": (b"# API\n\n\xcf\x89 is the angular frequency.\n", True),
    "doc/docs/Windows_Lines.md": (b"one\r\ntwo\r\n", True),
    "doc/docs/Old_Page.md": (b"# Old\n", True),
    "doc/docs/Scheme_User_Interface.md": (b"# Scheme\n", False),
    "doc/docs/C++_Tutorial.md": (b"# C++\n", False),
    "doc/docs/Python_Developer_Information.md": (b"# Developing\n", False),
    "doc/docs/License_and_Copyright.md": (b"# Licence\n", False),
    "doc/docs/Acknowledgements.md": (b"# Thanks\n", False),
    "doc/docs/Python_User_Interface.md.in": (b"# Template\n", False),
    "doc/docs/images/figure.png": (b"\x89PNG\r\n\x1a\n" + bytes(64), False),
    "doc/docs/Python_Tutorials/Basics.md": (b"# Basics\n", True),
    "doc/docs/Python_Tutorials/extra/Deep.md": (b"# Deep\n", False),
    "doc/docs/Scheme_Tutorials/Basics.md": (b"# Scheme basics\n", False),
    "python/simulation.py": (b"def run():\n    return 1\n", True),
    "python/meep.i": (b"%module meep\n", False),
    "python/Makefile.am": (b"all:\n", False),
    "python/tests/test_simulation.py": (b"assert True\n", False),
    "python/adjoint/__init__.py": (b"", True),
    "python/adjoint/filters.py": (b"def conic_filter():\n    pass\n", True),
    "python/adjoint/optimization_problem.py": (b"class OptimizationProblem:\n    pass\n", True),
    "python/adjoint/nested/more.py": (b"x = 1\n", False),
    "python/examples/demo.py": (b"import meep as mp\n", True),
    "python/examples/with space.py": (b"y = 2\n", True),
    "python/examples/notebook.ipynb": (b"{}\n", False),
    "python/examples/adjoint_optimization/opt.py": (b"z = 3\n", True),
    "src/meep.cpp": (b"int main() {}\n", False),
}
NEWS_SECOND = b"# Notes\n\n## Meep 1.1.0\n\n## Meep 1.0.0\n"
NEW_PAGE = b"# New\n"
SIDE_PAGE = b"# Side\n"
COUNTS = {"docs": 4, "docs/Python_Tutorials": 1, "python": 1, "python/adjoint": 3, "python/examples": 3}


def to_snapshot(upstream_path: str) -> str:
    return upstream_path[len("doc/"):] if upstream_path.startswith("doc/") else upstream_path


def expected_snapshot(ref: str) -> dict[str, bytes]:
    """Snapshot path -> bytes that a refresh at `ref` ("v1.0.0", "trunk" or "side") must write."""
    files = {to_snapshot(path): data for path, (data, bundled) in FIRST_COMMIT.items() if bundled}
    if ref == "trunk":
        files["NEWS.md"] = NEWS_SECOND
        files["docs/New_Page.md"] = NEW_PAGE
        del files["docs/Old_Page.md"]
    if ref == "side":
        files["docs/Side.md"] = SIDE_PAGE
    return files


def force_remove(path: Path) -> None:
    """Remove a tree that holds git's read-only object files."""

    def retry(function, target, _info):
        os.chmod(target, stat.S_IWRITE)
        function(target)

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=retry)
    else:
        shutil.rmtree(path, onerror=retry)


def tree_bytes(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def load_script():
    """Import the script as a module without leaving bytecode next to it."""
    spec = importlib.util.spec_from_file_location("refresh_snapshot_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    previous, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


class LeanSetRuleTests(unittest.TestCase):
    """Which upstream paths are bundled, without git."""

    @classmethod
    def setUpClass(cls):
        cls.script = load_script()

    def test_bundled_paths(self):
        for upstream, expected in (
            ("NEWS.md", "NEWS.md"),
            ("doc/docs/index.md", "docs/index.md"),
            ("doc/docs/Python_Tutorials/Basics.md", "docs/Python_Tutorials/Basics.md"),
            ("python/simulation.py", "python/simulation.py"),
            ("python/adjoint/filters.py", "python/adjoint/filters.py"),
            ("python/examples/ring.py", "python/examples/ring.py"),
            ("python/examples/adjoint_optimization/mode_converter.py",
             "python/examples/adjoint_optimization/mode_converter.py"),
        ):
            self.assertEqual(self.script.snapshot_path(upstream), expected, upstream)

    def test_paths_left_out(self):
        for upstream in (
            "README.md", "LICENSE", "COPYRIGHT", "doc/NEWS.md", "doc/README.md", "doc/mkdocs.yml",
            "doc/bfast/notes.md", "doc/docs/images/figure.png", "doc/docs/Python_User_Interface.md.in",
            "doc/docs/Scheme_Tutorials/Basics.md", "doc/docs/Python_Tutorials/extra/Deep.md",
            "doc/docs/Developer_Codes/Makefile.manual", "python/meep.i", "python/Makefile.am",
            "python/tests/test_simulation.py", "python/adjoint/nested/more.py",
            "python/examples/notebook.ipynb", "python/examples/data.h5", "src/meep.cpp", "scheme/meep.scm.in",
            *(f"doc/docs/{page}" for page in self.script.EXCLUDED_PAGES),
        ):
            self.assertIsNone(self.script.snapshot_path(upstream), upstream)
        self.assertEqual(len(self.script.EXCLUDED_PAGES), 7)
        self.assertLessEqual({"License_and_Copyright.md", "Acknowledgements.md"}, self.script.EXCLUDED_PAGES)

    def test_essential_files_are_bundled_by_the_rules(self):
        for path in self.script.ESSENTIAL_FILES:
            upstream = path if path == "NEWS.md" else ("doc/" + path if path.startswith("docs/") else path)
            self.assertEqual(self.script.snapshot_path(upstream), path, path)

    def test_repository_is_named_without_credentials_or_local_paths(self):
        label = self.script.repository_label
        for given, expected in (
            ("https://github.com/NanoComp/meep.git", "https://github.com/NanoComp/meep.git"),
            ("https://user:token@github.com/NanoComp/meep.git?private=1#top", "https://github.com/NanoComp/meep.git"),
            ("https://token@example.org:8443/meep.git", "https://example.org:8443/meep.git"),
            ("https://us#er:pa?ss@example.org/meep.git", "remote repository"),
            ("https://user:pa'ss@host.invalid/meep.git", "https://host.invalid/meep.git"),
            ("https://user:pa/ss@host.invalid/meep.git", "remote repository"),
            ("https://host.invalid?token=prefix@EXAMPLE", "remote repository"),
            ("https://example.org?token=EXAMPLE", "https://example.org"),
            ("https://[::1]:8443/meep.git", "https://[::1]:8443/meep.git"),
            ("ssh://git@github.com/NanoComp/meep.git", "ssh://github.com/NanoComp/meep.git"),
            ("git@github.com:NanoComp/meep.git", "github.com:NanoComp/meep.git"),
            ("file:///C:/Users/someone/meep", "local repository"),
            ("file:///home/someone/meep", "local repository"),
            ("C:\\Users\\someone\\meep", "local repository"),
            ("C:/Users/someone/meep", "local repository"),
            ("/home/someone/meep", "local repository"),
            ("../meep", "local repository"),
        ):
            self.assertEqual(label(given), expected, given)

    def test_git_messages_lose_url_credentials(self):
        scrub = self.script.scrub
        for given, expected in (
            ("fatal: unable to access 'https://user:p@ss@example.org/repo.git/': Could not resolve host",
             "fatal: unable to access 'https://example.org/repo.git/': Could not resolve host"),
            ("fatal: unable to access 'https://user:pa'ss@host.invalid/repo/': Could not resolve host",
             "fatal: unable to access 'https://host.invalid/repo/': Could not resolve host"),
            ("fatal: repository 'https://example.org/repo.git?token=EXAMPLE' not found",
             "fatal: repository 'https://example.org/repo.git' not found"),
            ("fatal: unable to access 'https://example.org/repo.git#token=EXAMPLE': error",
             "fatal: unable to access 'https://example.org/repo.git': error"),
            ("fatal: unable to access 'https://example.org?token=EXAMPLE': error",
             "fatal: unable to access 'https://example.org': error"),
            ("fatal: repository 'https://host.invalid?token=prefix@EXAMPLE' not found",
             "fatal: repository 'https://(address hidden)' not found"),
            ("fatal: could not read from https://us#er:pa?ss@example.org/repo.git",
             "fatal: could not read from https://(address hidden)"),
            ("fatal: repository not found", "fatal: repository not found"),
        ):
            self.assertEqual(scrub(given), expected, given)
            for secret in ("EXAMPLE", "pa'ss", "p@ss", "user"):
                self.assertNotIn(secret, scrub(given), given)

    def test_paths_that_could_leave_the_snapshot_are_rejected(self):
        for upstream in ("", "/NEWS.md", "../NEWS.md", "python/../NEWS.md", "python/examples/../../evil.py",
                         "python/examples/..", "python\\evil.py", "python/examples\\..\\evil.py",
                         "C:/evil.py", "python/examples/C:evil.py", "/python/evil.py"):
            self.assertIsNone(self.script.snapshot_path(upstream), upstream)

    def test_write_tree_refuses_a_path_outside_its_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "new"
            with self.assertRaises(self.script.RefreshError):
                self.script.write_tree(root, {"../evil.txt": b"x"})
            self.assertFalse((Path(tmp) / "evil.txt").exists())

    def test_comparison_ignores_line_endings_only(self):
        old = {"a.md": b"one\r\ntwo\r\n", "b.md": b"same\n", "gone.md": b"x"}
        new = {"a.md": b"one\ntwo\n", "b.md": b"changed\n", "new.md": b"y"}
        self.assertEqual(self.script.compare(old, new), (["new.md"], ["b.md"], ["gone.md"]))

    def test_sparse_patterns_cover_every_rule(self):
        """Each bundled directory is downloaded in the one batch that the sparse checkout makes."""
        patterns = set(self.script.SPARSE_PATTERNS)
        for source, _target, recursive, suffix in self.script.RULES:
            self.assertIn(f"/{source}*{suffix}", patterns)
            if recursive:
                self.assertIn(f"/{source}**/*{suffix}", patterns)
        for single in self.script.SINGLE_FILES:
            self.assertIn(f"/{single}", patterns)


@unittest.skipUnless(HAVE_GIT, "git is needed to build the fixture repository")
class RefreshTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = Path(tempfile.mkdtemp(prefix="meep-refresh-test-"))
        cls.addClassCleanup(force_remove, cls.base)
        empty_config = cls.base / "gitconfig"
        empty_config.write_bytes(b"")
        # No user or system git configuration: no signing, hooks, templates or identity from the machine.
        cls.env = dict(
            os.environ,
            GIT_CONFIG_GLOBAL=str(empty_config),
            GIT_CONFIG_NOSYSTEM="1",
            GIT_TERMINAL_PROMPT="0",
            GIT_AUTHOR_DATE=COMMIT_DATE,
            GIT_COMMITTER_DATE=COMMIT_DATE,
            PYTHONDONTWRITEBYTECODE="1",
        )
        cls.upstream = cls.base / "upstream"
        cls.build_upstream()
        cls.url = cls.upstream.as_uri()

    @classmethod
    def git(cls, *args: str, stdin: bytes | None = None) -> str:
        command = ["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                   "-c", "commit.gpgsign=false", "-c", "core.autocrlf=false", *args]
        proc = subprocess.run(command, cwd=cls.upstream, env=cls.env, input=stdin, capture_output=True, check=True)
        return proc.stdout.decode("utf-8").strip()

    @classmethod
    def write(cls, files: dict[str, bytes]) -> None:
        for relative, data in files.items():
            target = cls.upstream / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    @classmethod
    def build_upstream(cls) -> None:
        cls.upstream.mkdir()
        cls.git("init", "--quiet")
        cls.git("symbolic-ref", "HEAD", "refs/heads/trunk")  # neither master nor main
        cls.git("config", "core.autocrlf", "false")
        cls.git("config", "uploadpack.allowFilter", "true")  # serve partial clones, as the real host does
        cls.git("config", "uploadpack.allowAnySHA1InWant", "true")

        cls.write({path: data for path, (data, _) in FIRST_COMMIT.items()})
        cls.git("add", "--all")
        cls.git("commit", "--quiet", "-m", "first")
        cls.git("tag", "v1.0.0")
        cls.first = cls.git("rev-parse", "HEAD")

        cls.git("checkout", "--quiet", "-b", "side")
        cls.write({"doc/docs/Side.md": SIDE_PAGE})
        cls.git("add", "--all")
        cls.git("commit", "--quiet", "-m", "side")

        cls.git("checkout", "--quiet", "-b", "noexamples", "v1.0.0")  # upstream moved the examples away
        cls.git("rm", "--quiet", "-r", "python/examples")
        cls.git("commit", "--quiet", "-m", "no examples")

        cls.git("checkout", "--quiet", "--orphan", "nodocs")  # a commit with no manual pages
        cls.git("rm", "--quiet", "-r", "--force", ".")
        cls.write({"README.md": b"# Upstream\n"})
        cls.git("add", "--all")
        cls.git("commit", "--quiet", "-m", "no docs")

        cls.git("checkout", "--quiet", "--force", "trunk")
        assert not cls.git("status", "--porcelain"), "the fixture work tree is not clean"
        cls.write({"NEWS.md": NEWS_SECOND, "doc/docs/New_Page.md": NEW_PAGE})
        (cls.upstream / "doc" / "docs" / "Old_Page.md").unlink()
        cls.git("add", "--all")
        cls.git("update-index", "--chmod=+x", "python/examples/demo.py")
        # A symbolic link in the tree, pointing at a file that is not bundled.
        link = cls.git("hash-object", "-w", "--stdin", stdin=b"../../LICENSE")
        cls.git("update-index", "--add", "--cacheinfo", f"120000,{link},doc/docs/Linked.md")
        cls.git("update-index", "--add", "--cacheinfo", f"120000,{link},python/examples/linked.py")
        cls.git("commit", "--quiet", "-m", "second")
        cls.head = cls.git("rev-parse", "HEAD")
        modes = cls.git("ls-tree", "-r", "HEAD")
        assert "120000 blob" in modes and "100755 blob" in modes, modes

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="skill-", dir=self.base))
        self.skill = self.tmp / "skill"
        self.doc = self.skill / "doc"
        self.work = self.tmp / "work"
        self.work.mkdir()
        (self.skill / "scripts").mkdir(parents=True)
        self.script = self.skill / "scripts" / "refresh_snapshot.py"
        shutil.copy(SCRIPT, self.script)
        (self.skill / "SKILL.md").write_bytes(b"# skill\n")
        # A previous snapshot: paperwork, a figure, a page that upstream no longer has.
        self.previous = {
            "LICENSE": b"old licence\n",
            "PROVENANCE.md": b"old note\n",
            "docs/images/old.png": b"\x89PNG old",
            "docs/Stale.md": b"# Stale\n",
            "docs/index.md": b"# Old index\n",
            "docs/Windows_Lines.md": b"one\ntwo\n",  # the same text with other line endings
        }
        for relative, data in self.previous.items():
            target = self.doc / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    def refresh(self, *args: str, repo: str | None = None, env: dict | None = None) -> subprocess.CompletedProcess:
        command = [sys.executable, str(self.script), "--repo", repo or self.url, "--work-dir", str(self.work), *args]
        proc = subprocess.run(command, cwd=self.tmp, env=env or self.env, capture_output=True, timeout=600)
        proc.stdout = proc.stdout.decode("utf-8", "replace")
        proc.stderr = proc.stderr.decode("utf-8", "replace")
        return proc

    def assert_untouched(self) -> None:
        self.assertEqual(tree_bytes(self.doc), self.previous)
        self.assert_clean()

    def assert_clean(self) -> None:
        """Nothing is left behind: no work directory, no half-swapped snapshot, no other change."""
        self.assertEqual(list(self.work.iterdir()), [])
        self.assertEqual(sorted(p.name for p in self.skill.iterdir()), ["SKILL.md", "doc", "scripts"])
        self.assertEqual(sorted(p.name for p in (self.skill / "scripts").iterdir()), ["refresh_snapshot.py"])
        self.assertEqual((self.skill / "SKILL.md").read_bytes(), b"# skill\n")

    def manifest(self) -> dict:
        return json.loads((self.doc / "snapshot-manifest.json").read_text(encoding="utf-8"))

    @staticmethod
    def reported(stdout: str) -> dict[str, list[str]]:
        """The paths the script listed under "new", "changed" and "removed"."""
        found: dict[str, list[str]] = {}
        label = None
        for line in stdout.splitlines():
            if line.startswith("    ") and label:
                found[label].append(line.strip())
            elif line.startswith("  ") and line.rstrip().endswith("):"):
                label = line.split("(", 1)[0].strip()
                found[label] = []
            else:
                label = None
        return found

    def test_default_takes_the_newest_commit_of_the_default_branch(self):
        proc = self.refresh()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        files = tree_bytes(self.doc)
        manifest_text = files.pop("snapshot-manifest.json")
        self.assertEqual(files, expected_snapshot("trunk"))  # exact bytes, CRLF page included
        self.assertEqual(json.loads(manifest_text), {
            "tool": "skills/meep/scripts/refresh_snapshot.py",
            "repository": "local repository",  # a local path is not recorded
            "ref": "trunk",
            "ref_is_default_branch": True,
            "commit": self.head,
            "commit_date": COMMIT_DATE,
            "describe": f"v1.0.0-1-g{self.head[:7]}",
            "files": 13,
            "files_by_directory": COUNTS,
        })
        self.assertTrue(manifest_text.endswith(b"}\n") and b"\r" not in manifest_text)
        self.assertIn("upstream: local repository trunk at", proc.stdout)
        self.assertNotIn(self.url, proc.stdout + proc.stderr)
        self.assertNotIn(str(self.upstream), proc.stdout + proc.stderr)
        self.assertIn(f"refreshed {self.doc}", proc.stdout)
        self.assertIn("run the skill tests", proc.stdout)
        self.assert_clean()

    def test_previous_files_outside_the_lean_set_are_removed(self):
        proc = self.refresh()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for gone in ("LICENSE", "PROVENANCE.md", "docs/images", "docs/Stale.md"):
            self.assertFalse((self.doc / gone).exists(), gone)
        self.assertEqual((self.doc / "docs" / "index.md").read_bytes(), b"# Index\n")
        reported = self.reported(proc.stdout)
        self.assertEqual(reported["removed"], ["LICENSE", "PROVENANCE.md", "docs/Stale.md", "docs/images/old.png"])
        # Only the line endings of docs/Windows_Lines.md differed, so it is not reported as changed.
        self.assertEqual(reported["changed"], ["docs/index.md"])
        self.assertEqual(sorted(reported["new"]),
                         sorted(set(expected_snapshot("trunk")) - set(self.previous) | {"snapshot-manifest.json"}))

    def test_links_in_the_upstream_tree_are_not_bundled(self):
        proc = self.refresh()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse((self.doc / "docs" / "Linked.md").exists())
        self.assertFalse((self.doc / "python" / "examples" / "linked.py").exists())
        self.assertNotIn(b"../../LICENSE", b"".join(tree_bytes(self.doc).values()))  # the link's own content

    def test_ref_takes_a_tag_a_branch_or_a_commit(self):
        for ref, expected, commit, describe in (
            ("v1.0.0", "v1.0.0", self.first, f"v1.0.0-0-g{self.first[:7]}"),
            ("side", "side", None, None),
            (self.first, "v1.0.0", self.first, f"v1.0.0-0-g{self.first[:7]}"),
            (self.first[:10], "v1.0.0", self.first, f"v1.0.0-0-g{self.first[:7]}"),
        ):
            with self.subTest(ref=ref):
                proc = self.refresh("--ref", ref)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                files = tree_bytes(self.doc)
                manifest = json.loads(files.pop("snapshot-manifest.json"))
                self.assertEqual(files, expected_snapshot(expected))
                self.assertEqual(manifest["ref"], ref)
                self.assertFalse(manifest["ref_is_default_branch"])
                if commit:
                    self.assertEqual((manifest["commit"], manifest["describe"]), (commit, describe))
                self.assert_clean()

    def test_second_run_changes_nothing(self):
        self.assertEqual(self.refresh().returncode, 0)
        first = tree_bytes(self.doc)
        marker = self.doc / "docs" / "index.md"
        before = marker.stat().st_mtime_ns
        proc = self.refresh()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("already current: nothing to change", proc.stdout)
        self.assertNotIn("refreshed", proc.stdout)
        self.assertEqual(tree_bytes(self.doc), first)
        self.assertEqual(marker.stat().st_mtime_ns, before, "the snapshot was rewritten")
        self.assert_clean()

    def test_an_address_with_a_space_is_refused_without_being_repeated(self):
        proc = self.refresh(repo="https://someone:two words@host.invalid/meep.git")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("contains a space", proc.stderr)
        for secret in ("someone", "two words", "words@"):
            self.assertNotIn(secret, proc.stdout + proc.stderr)
        self.assert_untouched()
        module = load_script()
        for character in ("\t", "\x00", "\x1b", "\x7f", "\x85", "\x9b", "\u00a0", "\u2028"):
            with self.subTest(character=repr(character)), self.assertRaises(module.RefreshError):
                module.check_repository(f"https://someone:two{character}words@host.invalid/meep.git")
        module.check_repository(str(self.tmp))  # an existing local path may hold anything

    def test_dry_run_reports_and_writes_nothing(self):
        proc = self.refresh("--dry-run")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn(f"dry run: nothing written to {self.doc}", proc.stdout)
        self.assertIn(f"v1.0.0-1-g{self.head[:7]}", proc.stdout)
        reported = self.reported(proc.stdout)
        self.assertIn("docs/New_Page.md", reported["new"])
        self.assertIn("LICENSE", reported["removed"])
        self.assertNotIn("refreshed", proc.stdout)
        self.assert_untouched()

    def test_first_refresh_creates_the_directory(self):
        force_remove(self.doc)
        proc = self.refresh()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.manifest()["commit"], self.head)
        self.assert_clean()

    def test_failures_leave_the_previous_snapshot(self):
        missing = (self.base / "no-such-repository").as_uri()
        for label, args, repo, message in (
            ("unknown ref", ("--ref", "no-such-ref"), None, "is not a branch, tag or commit"),
            ("unreachable repository", (), missing, "git clone failed"),
            ("commit without manual pages", ("--ref", "nodocs"), None, "no docs/Python_User_Interface.md"),
            ("commit without examples", ("--ref", "noexamples"), None, "nothing for python/examples/"),
        ):
            with self.subTest(case=label):
                proc = self.refresh(*args, repo=repo)
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                self.assertIn(message, proc.stderr)
                self.assertIn("The previous snapshot is unchanged.", proc.stderr)
                self.assert_untouched()

    def test_refuses_to_start_when_doc_is_a_link(self):
        real = self.tmp / "real-doc"
        self.doc.rename(real)
        try:
            os.symlink(real, self.doc, target_is_directory=True)
        except (OSError, NotImplementedError):
            if os.name != "nt":
                self.skipTest("cannot create a symbolic link here")
            import _winapi

            _winapi.CreateJunction(str(real), str(self.doc))  # needs no privilege
        self.addCleanup(lambda: os.path.lexists(self.doc) and (os.rmdir if os.name == "nt" else os.unlink)(self.doc))
        proc = self.refresh()
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn("is a link", proc.stderr)
        self.assertEqual(tree_bytes(real), self.previous)
        self.assertTrue(os.path.lexists(self.doc))
        self.assertEqual(list(self.work.iterdir()), [])

    def test_refuses_to_start_on_leftovers_of_an_interrupted_run(self):
        leftover = self.skill / ".doc-swap-1a2b3c4d"
        (leftover / "old").mkdir(parents=True)
        proc = self.refresh()
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn(leftover.name, proc.stderr)
        self.assertIn("delete the leftovers and run again", proc.stderr)
        self.assertEqual(tree_bytes(self.doc), self.previous)
        self.assertEqual(list(self.work.iterdir()), [])
        force_remove(leftover)

    def test_refuses_to_start_when_doc_is_a_file_or_git_is_missing(self):
        no_git = dict(self.env, PATH=str(self.work))  # an empty directory: `git` cannot be found
        proc = self.refresh(env=no_git)
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn("git command was not found", proc.stderr)
        self.assert_untouched()

        force_remove(self.doc)
        self.doc.write_bytes(b"not a directory")
        proc = self.refresh()
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn("is not a directory", proc.stderr)
        self.assertEqual(self.doc.read_bytes(), b"not a directory")

    def test_work_dir_must_exist(self):
        command = [sys.executable, str(self.script), "--repo", self.url, "--work-dir", str(self.tmp / "absent")]
        proc = subprocess.run(command, cwd=self.tmp, env=self.env, capture_output=True, timeout=600)
        self.assertEqual(proc.returncode, 2)
        self.assertIn(b"is not an existing directory", proc.stderr)
        self.assertEqual(tree_bytes(self.doc), self.previous)

    def test_destination_cannot_be_chosen(self):
        """The script only ever replaces the doc/ directory of the skill it sits in."""
        command = [sys.executable, str(self.script), "--repo", self.url, "--dest", str(self.tmp / "elsewhere")]
        proc = subprocess.run(command, cwd=self.tmp, env=self.env, capture_output=True, timeout=600)
        self.assertEqual(proc.returncode, 2)
        self.assertFalse((self.tmp / "elsewhere").exists())
        self.assertEqual(tree_bytes(self.doc), self.previous)


class SwapTests(unittest.TestCase):
    """The swap itself, in-process: the previous snapshot survives every failure."""

    OLD = {"docs/old.md": b"# old\n", "snapshot-manifest.json": b'{"commit": "old"}\n'}
    NEW = {"docs/new.md": b"# new\n", "snapshot-manifest.json": b'{"commit": "new"}\n'}

    def setUp(self):
        self.script = load_script()
        self.tmp = Path(tempfile.mkdtemp(prefix="meep-swap-test-"))
        self.addCleanup(force_remove, self.tmp)
        self.skill = self.tmp / "skill"
        self.dest = self.skill / "doc"
        self.new_tree = self.tmp / "work" / "new"
        for root, files in ((self.dest, self.OLD), (self.new_tree, self.NEW)):
            for relative, data in files.items():
                (root / relative).parent.mkdir(parents=True, exist_ok=True)
                (root / relative).write_bytes(data)
        self.real_rename = os.rename

    def swap(self):
        return self.script.swap_in(self.new_tree, self.dest, self.NEW["snapshot-manifest.json"])

    def staged(self, kind: str) -> list[Path]:
        """`new` or `old` inside the staging directories the swap left next to doc/."""
        return sorted(self.skill.glob(f".doc-swap-*/{kind}"))

    def leftovers(self) -> list[Path]:
        return sorted(self.skill.glob(".doc-swap-*"))

    @staticmethod
    def is_staged_copy(path) -> bool:
        return Path(path).name == "new" and Path(path).parent.name.startswith(".doc-swap-")

    def test_swap_replaces_the_snapshot_and_removes_the_previous_one(self):
        self.assertIsNone(self.swap())
        self.assertEqual(tree_bytes(self.dest), self.NEW)
        self.assertEqual(self.leftovers(), [])

    def test_failed_swap_into_a_free_place_moves_the_previous_snapshot_back(self):
        def rename(src, dst):
            if self.is_staged_copy(src):
                raise PermissionError("denied")
            return self.real_rename(src, dst)

        with mock.patch.object(self.script.os, "rename", side_effect=rename):
            with self.assertRaises(self.script.RefreshError):
                self.swap()
        self.assertEqual(tree_bytes(self.dest), self.OLD)
        self.assertEqual(self.leftovers(), [])

    def test_doc_created_by_something_else_during_the_swap_keeps_the_previous_snapshot(self):
        def rename(src, dst):
            if self.is_staged_copy(src):  # something else takes the place first
                self.dest.mkdir()
                (self.dest / "other.txt").write_bytes(b"not ours\n")
            return self.real_rename(src, dst)

        with mock.patch.object(self.script.os, "rename", side_effect=rename):
            with self.assertRaises(self.script.Stranded) as caught:
                self.swap()
        (kept,) = self.staged("old")
        self.assertEqual(tree_bytes(kept), self.OLD)
        self.assertIn(str(kept), str(caught.exception))
        self.assertEqual(tree_bytes(self.dest), {"other.txt": b"not ours\n"})
        self.assertEqual(self.staged("new"), [])
        # A later run refuses to start until the kept snapshot has been dealt with.
        with self.assertRaises(self.script.CannotStart) as refused:
            self.script.check_start(self.dest)
        if HAVE_GIT:
            self.assertIn(kept.parent.name, str(refused.exception))

    def test_previous_snapshot_is_deleted_only_after_the_new_one_is_confirmed(self):
        def rename(src, dst):
            result = self.real_rename(src, dst)
            if Path(dst) == self.dest and self.is_staged_copy(src):
                (self.dest / "snapshot-manifest.json").write_bytes(b'{"commit": "someone else"}\n')
            return result

        with mock.patch.object(self.script.os, "rename", side_effect=rename):
            with self.assertRaises(self.script.Stranded) as caught:
                self.swap()
        (kept,) = self.staged("old")
        self.assertEqual(tree_bytes(kept), self.OLD)
        self.assertIn("does not hold the new snapshot", str(caught.exception))

    def test_previous_snapshot_is_kept_when_the_staged_copy_did_not_move(self):
        def rename(src, dst):
            if self.is_staged_copy(src):  # a "rename" that leaves the source behind
                shutil.copytree(src, dst)
                return None
            return self.real_rename(src, dst)

        with mock.patch.object(self.script.os, "rename", side_effect=rename):
            with self.assertRaises(self.script.Stranded) as caught:
                self.swap()
        (kept,) = self.staged("old")
        self.assertEqual(tree_bytes(kept), self.OLD)
        (left,) = self.staged("new")
        self.assertIn(f"{left} exists again after the swap", str(caught.exception))

    def test_a_staging_path_that_reappears_after_the_rename_is_not_deleted(self):
        def rename(src, dst):
            result = self.real_rename(src, dst)
            if self.is_staged_copy(src):  # something turns up at the old path at once
                Path(src).mkdir()
                (Path(src) / "theirs.txt").write_bytes(b"not ours\n")
            return result

        with mock.patch.object(self.script.os, "rename", side_effect=rename):
            with self.assertRaises(self.script.Stranded):
                self.swap()
        (left,) = self.staged("new")
        self.assertEqual(tree_bytes(left), {"theirs.txt": b"not ours\n"})
        (kept,) = self.staged("old")
        self.assertEqual(tree_bytes(kept), self.OLD)

    def test_something_that_turns_up_in_the_staging_directory_is_kept(self):
        real_holds = self.script.holds

        def holds(dest, manifest):  # meanwhile something writes into the staging directory
            (left,) = self.leftovers()
            (left / "new").mkdir()
            (left / "new" / "theirs.txt").write_bytes(b"not ours\n")
            return real_holds(dest, manifest)

        with mock.patch.object(self.script, "holds", side_effect=holds):
            leftover = self.swap()
        self.assertEqual(tree_bytes(self.dest), self.NEW)
        self.assertEqual(leftover, self.leftovers()[0])
        self.assertEqual(tree_bytes(leftover), {"new/theirs.txt": b"not ours\n"})

    def test_no_staging_directory_is_an_error_not_a_crash(self):
        with mock.patch.object(self.script.tempfile, "mkdtemp", side_effect=PermissionError("denied")):
            with self.assertRaises(self.script.RefreshError) as caught:
                self.swap()
        self.assertIn("could not create a staging directory", str(caught.exception))
        self.assertEqual(tree_bytes(self.dest), self.OLD)

    def test_a_failed_copy_removes_only_the_staging_directory_this_call_made(self):
        others = {self.skill / ".doc-new-12345678": b"theirs\n", self.skill / ".doc-swap-theirs": b"also theirs\n"}
        for folder, data in others.items():
            folder.mkdir()
            (folder / "file.txt").write_bytes(data)
        with mock.patch.object(self.script.shutil, "copytree", side_effect=OSError("disk full")):
            with self.assertRaises(self.script.RefreshError):
                self.swap()
        self.assertEqual(tree_bytes(self.dest), self.OLD)
        for folder, data in others.items():
            self.assertEqual(tree_bytes(folder), {"file.txt": data})
        self.assertEqual(self.leftovers(), [self.skill / ".doc-swap-theirs"])

    def test_stranded_snapshot_exits_with_1_and_names_the_directory(self):
        stranded = self.script.Stranded("could not replace doc: it is kept in .doc-swap-1a2b3c4d/old")
        stderr = io.StringIO()
        with mock.patch.object(self.script, "refresh", side_effect=stranded), contextlib.redirect_stderr(stderr):
            code = self.script.main([])
        self.assertEqual(code, 1)
        self.assertIn(".doc-swap-1a2b3c4d/old", stderr.getvalue())
        self.assertNotIn("unchanged", stderr.getvalue())


class DefaultsTests(unittest.TestCase):
    def test_script_targets_upstream_meep_and_its_own_skill(self):
        script = load_script()
        self.assertEqual(script.UPSTREAM, "https://github.com/NanoComp/meep.git")
        self.assertEqual(script.SKILL_ROOT, SKILL_ROOT)
        self.assertEqual(script.MANIFEST, "snapshot-manifest.json")
        self.assertEqual(script.TOOL, "skills/meep/scripts/refresh_snapshot.py")

    def test_script_uses_only_the_standard_library(self):
        import ast

        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add((node.module or "").split(".")[0])
        allowed = {"__future__", "argparse", "json", "os", "re", "shutil", "stat", "subprocess", "sys",
                   "tempfile", "pathlib", "urllib"}
        self.assertLessEqual(imported, allowed)


if __name__ == "__main__":
    unittest.main()
