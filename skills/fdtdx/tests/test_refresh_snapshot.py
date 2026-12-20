"""refresh_snapshot.py: what it bundles, what it leaves out, and what a failed run leaves behind.

Nothing here touches the real snapshot, the network or uv. The script's paths are
redirected into a temporary skill folder and the "upstream" repositories are
throwaway local git repositories; the API index is built from a tiny stand-in
package with the interpreter that runs the tests. The last class only reads the
committed snapshot.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SKILL_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = SKILL_ROOT / "scripts" / "refresh_snapshot.py"
HAVE_GIT = shutil.which("git") is not None
NEEDS_311 = "refresh_snapshot.py needs Python 3.11 or newer"

PACKAGE = '''"""Stand-in package."""

__all__ = ["Config", "Child", "run"]


class Config:
    """A configuration."""

    #: Step size in metres.
    spacing: float
    backend: str = "cpu"

    def describe(self, verbose=False):
        """Describe the configuration."""
        return self.backend


class Child(Config):
    """A subclass that inherits describe()."""

    extra: int = 0


def run(config, steps=1):
    """Run nothing."""
    return steps
'''

UPSTREAM_FILES = {
    "pyproject.toml": '[project]\nname = "fdtdx"\nversion = "9.9.9"\nrequires-python = ">=3.11"\n',
    "uv.lock": "version = 1\n",
    "README.md": "# fake upstream\n",
    "LICENSE": "MIT\n",
    "src/fdtdx/__init__.py": PACKAGE,
    "src/fdtdx/data/table.bin": "not python\n",
    "tests/unit/test_a.py": "def test_a():\n    pass\n",
    "tests/simulation/test_b.py": "def test_b():\n    pass\n",
    "tests/conftest.py": "import os\n",
    "tests/data/reference.npy": "binary stand-in\n",
    "examples/demo.py": "print('demo')\n",
    "docs/source/index.rst": "Guide\n=====\n",
    "docs/source/06_faq.rst": "FAQ\n===\n",
    "docs/source/conf.py": "project = 'fake'\n",
    "docs/source/_static/logo.png": "png stand-in\n",
    "docs/source/_templates/class.rst": "template\n",
}

NOTEBOOK = {
    "metadata": {"kernelspec": {"language": "python"}},
    "cells": [
        {"cell_type": "markdown", "source": ["# Intro\n", "\n", "Some prose."]},
        {
            "cell_type": "code",
            "source": "print(config.backend)",
            "outputs": [
                {"output_type": "stream", "name": "stdout", "text": ["cpu\n", "done\n"]},
                {"output_type": "stream", "name": "stderr", "text": "a warning\n"},
                {"output_type": "display_data", "data": {"image/png": "AAAA", "text/plain": "<Figure size 640x480 with 1 Axes>"}},
                {"output_type": "execute_result", "data": {"text/plain": "<IPython.core.display.Video object>"}},
                {"output_type": "execute_result", "data": {"text/plain": ["0.985381"]}},
                {"output_type": "error", "ename": "ValueError", "evalue": "boom", "traceback": ["trace"]},
            ],
        },
    ],
}


def load_module():
    spec = importlib.util.spec_from_file_location("refresh_snapshot_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def git(repo: Path, *args: str, stdin: str | None = None) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
         "-c", "core.autocrlf=false", "-c", "commit.gpgsign=false", *args],
        check=True, capture_output=True, text=True, input=stdin,
    )
    return done.stdout.strip()


def make_repo(path: Path, files: dict[str, str]) -> str:
    """A local repository holding ``files`` on branch main; returns its commit."""
    for rel, text in files.items():
        target = path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
    subprocess.run(["git", "init", "-q", str(path)], check=True, capture_output=True)
    git(path, "symbolic-ref", "HEAD", "refs/heads/main")
    git(path, "add", "-A")
    git(path, "commit", "-q", "-m", "first")
    return git(path, "rev-parse", "HEAD")


def add_commit(path: Path, rel: str, text: str) -> str:
    (path / rel).write_text(text, encoding="utf-8", newline="\n")
    git(path, "add", "-A")
    git(path, "commit", "-q", "-m", "next")
    return git(path, "rev-parse", "HEAD")


def tree(path: Path) -> dict[str, bytes]:
    return {item.relative_to(path).as_posix(): item.read_bytes() for item in sorted(path.rglob("*")) if item.is_file()}


@unittest.skipUnless(sys.version_info >= (3, 11), NEEDS_311)
@unittest.skipUnless(HAVE_GIT, "git is not installed")
class Base(unittest.TestCase):
    def setUp(self):
        self.module = load_module()
        temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temporary.cleanup)
        self.tmp = Path(temporary.name).resolve()
        self.skill = self.tmp / "skill"
        self.doc = self.skill / "doc"
        self.skill.mkdir()
        self.work = self.tmp / "work"
        self.upstream = self.tmp / "upstream"
        self.notebooks = self.tmp / "notebooks"
        self.first = make_repo(self.upstream, UPSTREAM_FILES)
        self.nb_first = make_repo(
            self.notebooks,
            {"quickstart/01_intro.ipynb": json.dumps(NOTEBOOK), "README.md": "notebooks\n", "LICENSE": "MIT\n"},
        )
        for name, value in (("SKILL_ROOT", self.skill), ("DOC_ROOT", self.doc)):
            patcher = mock.patch.object(self.module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def refresh(self, *extra: str) -> tuple[int, str, str]:
        argv = ["--repo", str(self.upstream), "--notebooks-repo", str(self.notebooks),
                "--api-python", sys.executable, "--work-dir", str(self.work), *extra]
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = self.module.main(argv)
        return code, out.getvalue(), err.getvalue()

    def manifest(self) -> dict:
        return json.loads((self.doc / "snapshot-manifest.json").read_text(encoding="utf-8"))

    def old_snapshot(self) -> dict[str, bytes]:
        """Put a recognisable earlier snapshot in place and return its content."""
        (self.doc / "dropped-upstream").mkdir(parents=True)
        (self.doc / "dropped-upstream" / "page.html").write_text("<html>old</html>", encoding="utf-8")
        (self.doc / "snapshot-manifest.json").write_text('{"fdtdx": {"commit": "' + "0" * 40 + '"}}', encoding="utf-8")
        return tree(self.doc)

    def assert_nothing_left_behind(self):
        self.assertEqual([item.name for item in self.skill.iterdir() if item.name != "doc"], [])
        self.assertEqual(list(self.work.iterdir()) if self.work.exists() else [], [])


class LayoutTests(Base):
    def setUp(self):
        super().setUp()
        code, self.out, err = self.refresh()
        self.assertEqual(code, 0, err)

    def test_snapshot_holds_what_an_agent_reads_and_nothing_else(self):
        self.assertEqual(
            sorted(tree(self.doc)),
            sorted([
                "README.md", "api-index.json", "pyproject.toml", "snapshot-manifest.json",
                "examples/demo.py", "notebooks/quickstart/01_intro.md", "package-src/fdtdx/__init__.py",
                "sphinx/06_faq.rst", "sphinx/index.rst",
                "tests/conftest.py", "tests/simulation/test_b.py", "tests/unit/test_a.py",
            ]),
        )

    def test_manifest_names_commits_and_counts_without_local_paths(self):
        text = (self.doc / "snapshot-manifest.json").read_text(encoding="utf-8")
        manifest = json.loads(text)
        self.assertEqual(manifest["tool"], "skills/fdtdx/scripts/refresh_snapshot.py")
        self.assertRegex(manifest["refreshed_utc"], r"^\d{4}-\d\d-\d\dT")
        self.assertEqual(manifest["fdtdx"]["requested"], "main")
        self.assertEqual(manifest["fdtdx"]["commit"], self.first)
        self.assertEqual(manifest["fdtdx"]["version"], "9.9.9")
        self.assertEqual(manifest["notebooks"]["requested"], "HEAD")
        self.assertEqual(manifest["notebooks"]["commit"], self.nb_first)
        self.assertEqual(manifest["api_exports"], 3)
        self.assertEqual(
            manifest["files"],
            {"package-src": 1, "examples": 1, "tests": 3, "sphinx": 2, "notebooks": 1, "total": len(tree(self.doc))},
        )
        for part in ("fdtdx", "notebooks"):
            self.assertEqual(manifest[part]["repository"], "local repository")
        self.assertNotIn(self.tmp.name, text)

    def test_api_index_stores_an_inherited_member_once(self):
        index = json.loads((self.doc / "api-index.json").read_text(encoding="utf-8"))
        self.assertEqual(index["metadata"]["source_commit"], self.first)
        self.assertEqual(index["metadata"]["version"], "9.9.9")
        self.assertNotIn("generated_utc", index["metadata"])
        entries = {entry["name"]: entry for entry in index["entries"]}
        self.assertEqual(sorted(entries), ["Child", "Config", "run"])
        self.assertEqual(entries["Config"]["members"], [{"name": "describe", "ref": "fdtdx:Config.describe"}])
        self.assertEqual(entries["Child"]["members"], entries["Config"]["members"])
        self.assertEqual(list(index["members"]), ["fdtdx:Config.describe"])
        record = index["members"]["fdtdx:Config.describe"]
        self.assertEqual(record["doc"], "Describe the configuration.")
        self.assertEqual(record["source"], "fdtdx/__init__.py")
        fields = {field["name"]: field for field in entries["Child"]["fields"]}
        self.assertTrue(fields["spacing"]["required"])
        self.assertEqual(fields["backend"]["default"], "'cpu'")
        self.assertEqual(fields["extra"]["defined_in"], "fdtdx.Child")
        self.assertNotIn(self.tmp.name, json.dumps(index))

    def test_notebook_markdown_keeps_prose_code_and_printed_text(self):
        text = (self.doc / "notebooks" / "quickstart" / "01_intro.md").read_text(encoding="utf-8")
        self.assertIn("# Intro", text)
        self.assertIn("```python\nprint(config.backend)\n```", text)
        self.assertIn("Output:\n\n```text\ncpu\ndone\n0.985381\n```", text)
        for dropped in ("a warning", "AAAA", "Figure size", "Video object", "boom"):
            self.assertNotIn(dropped, text)

    def test_run_removes_its_work_and_staging_directories(self):
        self.assert_nothing_left_behind()

    def test_source_repository_is_left_exactly_as_it_was(self):
        refs_before = git(self.upstream, "for-each-ref")
        status_before = git(self.upstream, "status", "--porcelain")
        code, _, err = self.refresh()
        self.assertEqual(code, 0, err)
        self.assertEqual(git(self.upstream, "for-each-ref"), refs_before)
        self.assertEqual(git(self.upstream, "status", "--porcelain"), status_before)
        self.assertEqual(git(self.upstream, "rev-parse", "HEAD"), self.first)

    def test_second_run_follows_the_branch_and_reports_the_move(self):
        second = add_commit(self.upstream, "src/fdtdx/__init__.py", PACKAGE.replace("steps=1", "steps=2"))
        code, out, err = self.refresh()
        self.assertEqual(code, 0, err)
        self.assertEqual(self.manifest()["fdtdx"]["commit"], second)
        self.assertIn(f"was {self.first[:12]}", out)
        self.assertIn("steps=2", (self.doc / "package-src" / "fdtdx" / "__init__.py").read_text(encoding="utf-8"))
        self.assertIn("(unchanged)", self.refresh()[1])

    def test_tag_and_commit_names_resolve(self):
        git(self.upstream, "tag", "v9.9.9", self.first)
        add_commit(self.upstream, "examples/demo.py", "print('newer')\n")
        for rev in ("v9.9.9", self.first):
            with self.subTest(rev=rev):
                code, _, err = self.refresh("--commit", rev)
                self.assertEqual(code, 0, err)
                recorded = self.manifest()["fdtdx"]
                self.assertEqual(recorded["commit"], self.first)
                self.assertEqual(recorded["requested"], rev)
                self.assertTrue(recorded["describe"].startswith("v9.9.9-0-g"), recorded["describe"])
                self.assertIn("demo", (self.doc / "examples" / "demo.py").read_text(encoding="utf-8"))


class ReplacementTests(Base):
    def test_files_of_the_old_snapshot_do_not_survive(self):
        self.old_snapshot()
        code, _, err = self.refresh()
        self.assertEqual(code, 0, err)
        self.assertFalse((self.doc / "dropped-upstream").exists())
        self.assertTrue((self.doc / "api-index.json").is_file())
        self.assert_nothing_left_behind()

    def test_unresolvable_commit_leaves_the_old_snapshot_untouched(self):
        before = self.old_snapshot()
        code, _, err = self.refresh("--commit", "no-such-branch")
        self.assertEqual(code, 1)
        self.assertIn("cannot resolve 'no-such-branch'", err)
        self.assertEqual(tree(self.doc), before)
        self.assert_nothing_left_behind()

    def test_missing_api_interpreter_leaves_the_old_snapshot_untouched(self):
        before = self.old_snapshot()
        code, _, err = self.refresh("--api-python", str(self.tmp / "no-such-python"))
        self.assertEqual(code, 1)
        self.assertIn("required program not found", err)
        self.assertEqual(tree(self.doc), before)
        self.assert_nothing_left_behind()

    def test_package_that_does_not_import_leaves_the_old_snapshot_untouched(self):
        before = self.old_snapshot()
        add_commit(self.upstream, "src/fdtdx/__init__.py", "raise RuntimeError('broken upstream')\n")
        code, _, err = self.refresh()
        self.assertEqual(code, 1)
        self.assertIn("broken upstream", err)
        self.assertEqual(tree(self.doc), before)
        self.assert_nothing_left_behind()

    def test_package_that_exports_nothing_is_an_error_not_a_snapshot(self):
        before = self.old_snapshot()
        add_commit(self.upstream, "src/fdtdx/__init__.py", "__all__ = []\n")
        code, _, err = self.refresh()
        self.assertEqual(code, 1)
        self.assertIn("API index is empty", err)
        self.assertEqual(tree(self.doc), before)

    def test_directory_that_is_not_a_snapshot_is_refused(self):
        self.doc.mkdir()
        (self.doc / "notes.txt").write_text("mine", encoding="utf-8")
        code, _, err = self.refresh()
        self.assertEqual(code, 1)
        self.assertIn("does not look like a snapshot", err)
        self.assertEqual(tree(self.doc), {"notes.txt": b"mine"})
        self.assert_nothing_left_behind()

    def test_linked_snapshot_directory_is_refused(self):
        target = self.tmp / "elsewhere"
        target.mkdir()
        (target / "snapshot-manifest.json").write_text("{}", encoding="utf-8")
        (target / "keep.txt").write_text("keep", encoding="utf-8")
        try:
            if os.name == "nt":
                subprocess.run(["cmd", "/c", "mklink", "/J", str(self.doc), str(target)], check=True, capture_output=True)
            else:
                os.symlink(target, self.doc, target_is_directory=True)
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("cannot create a directory link here")
        self.addCleanup(lambda: os.rmdir(self.doc) if os.name == "nt" else os.unlink(self.doc))
        code, _, err = self.refresh()
        self.assertEqual(code, 1)
        self.assertIn("is a link", err)
        self.assertEqual(sorted(tree(target)), ["keep.txt", "snapshot-manifest.json"])

    def test_failed_swap_puts_the_old_snapshot_back(self):
        before = self.old_snapshot()
        real, calls = self.module.rename, []

        def second_move_fails(src, dst):
            calls.append((Path(src).name, Path(dst).name))
            if len(calls) == 2:
                raise PermissionError("a file is open")
            real(src, dst)

        with mock.patch.object(self.module, "rename", second_move_fails):
            code, _, err = self.refresh()
        self.assertEqual(code, 1)
        self.assertIn("could not replace", err)
        self.assertEqual(calls, [("doc", "old"), ("doc", "doc"), ("old", "doc")])
        self.assertEqual(tree(self.doc), before)
        self.assert_nothing_left_behind()

    def test_interrupt_between_the_two_moves_puts_the_old_snapshot_back(self):
        before = self.old_snapshot()
        real, calls = self.module.rename, []

        def interrupted(src, dst):
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt
            real(src, dst)

        with mock.patch.object(self.module, "rename", interrupted), self.assertRaises(KeyboardInterrupt):
            self.refresh()
        self.assertEqual(tree(self.doc), before)
        self.assert_nothing_left_behind()

    def test_old_snapshot_that_cannot_be_moved_back_is_kept_not_deleted(self):
        before = self.old_snapshot()
        real, calls = self.module.rename, []

        def only_first_move_works(src, dst):
            calls.append(1)
            if len(calls) > 1:
                raise PermissionError("locked")
            real(src, dst)

        with mock.patch.object(self.module, "rename", only_first_move_works):
            code, _, err = self.refresh()
        self.assertEqual(code, 1)
        self.assertFalse(self.doc.exists())
        stranded = [item for item in self.skill.iterdir() if item.name.startswith(".refresh-")]
        self.assertEqual(len(stranded), 1)
        self.assertEqual(tree(stranded[0] / "old"), before)
        self.assertIn(str(stranded[0] / "old"), err)
        self.assertIn("by hand", err)


    def test_doc_created_by_something_else_during_the_swap_keeps_the_old_snapshot(self):
        before = self.old_snapshot()
        real, calls = self.module.rename, []

        def another_program_creates_doc(src, dst):
            calls.append((Path(src).name, Path(dst).name))
            if len(calls) == 2:
                self.doc.mkdir()
                (self.doc / "someone-else.txt").write_text("not a snapshot", encoding="utf-8")
                raise PermissionError("the destination exists")
            real(src, dst)

        with mock.patch.object(self.module, "rename", another_program_creates_doc):
            code, _, err = self.refresh()
        self.assertEqual(code, 1)
        self.assertEqual(calls, [("doc", "old"), ("doc", "doc")])
        self.assertEqual(sorted(tree(self.doc)), ["someone-else.txt"])
        stranded = [item for item in self.skill.iterdir() if item.name.startswith(".refresh-")]
        self.assertEqual(len(stranded), 1)
        self.assertEqual(tree(stranded[0] / "old"), before)
        self.assertIn(str(stranded[0] / "old"), err)
        self.assertIn("by hand", err)

        # A later run refuses to start until the old snapshot has been dealt with.
        code, _, err = self.refresh()
        self.assertEqual(code, 1)
        self.assertIn("interrupted run left an old snapshot", err)
        self.assertIn(str(stranded[0] / "old"), err)
        self.assertEqual(tree(stranded[0] / "old"), before)
        self.assertEqual(sorted(tree(self.doc)), ["someone-else.txt"])

    def test_old_snapshot_is_deleted_only_after_the_new_one_is_confirmed(self):
        self.old_snapshot()
        with mock.patch.object(self.module, "holds_snapshot", return_value=False):
            code, _, err = self.refresh()
        self.assertEqual(code, 1)
        self.assertIn("does not hold the new snapshot", err)
        stranded = [item for item in self.skill.iterdir() if item.name.startswith(".refresh-")]
        self.assertEqual(len(stranded), 1)
        self.assertTrue((stranded[0] / "old" / "dropped-upstream" / "page.html").is_file())

    def assert_old_snapshot_kept(self, before: dict[str, bytes], err: str) -> None:
        self.assertIn("does not hold the new snapshot", err)
        stranded = [item for item in self.skill.iterdir() if item.name.startswith(".refresh-")]
        self.assertEqual(len(stranded), 1)
        self.assertEqual(tree(stranded[0] / "old"), before)
        self.assertIn(str(stranded[0] / "old"), err)

    def test_staged_copy_that_did_not_move_is_not_confirmation(self):
        before = self.old_snapshot()
        real = self.module.rename

        def copies_instead(src, dst):
            if Path(src).parent.name.startswith(".refresh-"):  # the finished snapshot
                shutil.copytree(src, dst)  # equal bytes in doc/, but the staged copy is still there
                return
            real(src, dst)

        with mock.patch.object(self.module, "rename", copies_instead):
            code, _, err = self.refresh()
        self.assertEqual(code, 1)
        self.assert_old_snapshot_kept(before, err)

    def test_linked_manifest_is_not_confirmation(self):
        before = self.old_snapshot()
        real = self.module.is_link

        def manifest_is_a_link(path):
            return Path(path).name == "snapshot-manifest.json" or real(path)

        with mock.patch.object(self.module, "is_link", manifest_is_a_link):
            code, _, err = self.refresh()
        self.assertEqual(code, 1)
        self.assert_old_snapshot_kept(before, err)


class HelperTests(Base):
    def test_archive_names_that_could_leave_the_export_are_refused(self):
        import tarfile

        def archive(name: str) -> bytes:
            buffer = io.BytesIO()
            with tarfile.open(fileobj=buffer, mode="w") as tar:
                info = tarfile.TarInfo(name)
                payload = b"escaped\n"
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
            return buffer.getvalue()

        dest = self.tmp / "export"
        dest.mkdir()
        for name in ("a\\..\\..\\evil.py", "src\\..\\..\\evil.py", "C:evil.py", "C:/evil.py",
                     "/evil.py", "../evil.py", "src/../../evil.py", "src/./evil.py"):
            with self.subTest(name=name), self.assertRaises(self.module.RefreshError):
                self.module.extract_regular_files(archive(name), dest)
        self.assertEqual(list(dest.rglob("*")), [])
        self.assertEqual(sorted(item.name for item in self.tmp.iterdir()),
                         sorted(["export", "notebooks", "skill", "upstream"]))
        self.module.extract_regular_files(archive("src/fdtdx/ok.py"), dest)
        self.assertEqual((dest / "src" / "fdtdx" / "ok.py").read_bytes(), b"escaped\n")


    def test_repository_label_never_records_credentials_or_paths(self):
        label = self.module.repository_label
        for given, expected in (
            ("https://github.com/ymahlau/fdtdx", "https://github.com/ymahlau/fdtdx"),
            ("https://user:token@github.com/ymahlau/fdtdx.git", "https://github.com/ymahlau/fdtdx"),
            ("https://user:p@ss@github.com/ymahlau/fdtdx.git?token=EXAMPLE#top", "https://github.com/ymahlau/fdtdx"),
            ("https://us#er:pa?ss@example.org/fdtdx", "remote repository"),
            ("https://user:pa'ss@host.invalid/fdtdx.git", "https://host.invalid/fdtdx"),
            ("https://user:pa/ss@host.invalid/fdtdx", "remote repository"),
            ("https://host.invalid?token=prefix@EXAMPLE", "remote repository"),
            ("https://github.com/ymahlau/fdtdx/", "https://github.com/ymahlau/fdtdx"),
            ("ssh://git@example.org:2222/fdtdx.git", "ssh://example.org:2222/fdtdx"),
            ("git@github.com:ymahlau/fdtdx.git", "github.com:ymahlau/fdtdx"),
            ("file:///home/someone/fdtdx", "local repository"),
            ("C:\\Users\\someone\\fdtdx", "local repository"),
            ("C:/Users/someone/fdtdx", "local repository"),
            (str(self.upstream), "local repository"),
            ("../fdtdx", "local repository"),
        ):
            self.assertEqual(label(given), expected, given)

    def test_messages_lose_url_credentials(self):
        scrub = self.module.scrub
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

    def test_an_address_with_a_space_is_refused_without_being_repeated(self):
        before = self.old_snapshot()
        for option in ("--repo", "--notebooks-repo"):
            with self.subTest(option=option):
                code, out, err = self.refresh(option, "https://someone:two words@host.invalid/fdtdx.git")
                self.assertEqual(code, 1)
                self.assertIn("contains a space", err)
                for secret in ("someone", "two words", "words@"):
                    self.assertNotIn(secret, out + err)
                self.assertEqual(tree(self.doc), before)
                self.assert_nothing_left_behind()
        for character in ("\t", "\x00", "\x1b", "\x7f", "\x85", "\x9b", "\u00a0", "\u2028"):
            with self.subTest(character=repr(character)), self.assertRaises(self.module.RefreshError):
                self.module.check_repository(f"https://someone:two{character}words@host.invalid/fdtdx.git")
        spaced = self.tmp / "local copy"  # a local repository whose path has a space is fine
        shutil.copytree(self.upstream, spaced)
        code, _, err = self.refresh("--repo", str(spaced))
        self.assertEqual(code, 0, err)

    def test_failed_commands_do_not_repeat_url_credentials(self):
        url = "https://someone:hunter2@example.org/fdtdx.git?token=EXAMPLE#frag"
        # So long that keeping only its last 2000 characters would cut the URL inside its credentials.
        text = url + "!" * (2000 + len("https://some") - len(url))
        script = f"import sys; sys.stderr.write({text!r}); sys.exit(1)"
        with self.assertRaises(self.module.RefreshError) as caught:
            self.module.run([sys.executable, "-c", script])
        message = str(caught.exception)
        self.assertIn("https://example.org/fdtdx.git", message)
        for secret in ("someone", "hunter2", "EXAMPLE", "frag"):
            self.assertNotIn(secret, message)

    def test_export_writes_regular_files_only(self):
        blob = git(self.upstream, "hash-object", "-w", "--stdin", stdin="../outside")
        git(self.upstream, "update-index", "--add", "--cacheinfo", f"120000,{blob},src/fdtdx/link.py")
        git(self.upstream, "commit", "-q", "-m", "add a link")
        sha = git(self.upstream, "rev-parse", "HEAD")
        export = self.module.export_tree(self.upstream, sha, self.tmp / "export")
        self.assertFalse((export / "src" / "fdtdx" / "link.py").exists())
        self.assertTrue((export / "src" / "fdtdx" / "__init__.py").is_file())

    def test_long_printed_output_is_cut_with_a_count(self):
        lines = [f"row {index}" for index in range(self.module.MAX_OUTPUT_LINES + 5)]
        text = self.module.output_text({"output_type": "stream", "name": "stdout", "text": "\n".join(lines)})
        self.assertEqual(len(text.splitlines()), self.module.MAX_OUTPUT_LINES + 1)
        self.assertTrue(text.endswith("... (5 more lines)"))


@unittest.skipUnless((SKILL_ROOT / "doc" / "snapshot-manifest.json").is_file(), "bundled snapshot is not present")
class CommittedSnapshotTests(unittest.TestCase):
    """The snapshot in the repository is what the script writes."""

    @classmethod
    def setUpClass(cls):
        cls.doc = SKILL_ROOT / "doc"
        cls.text = (cls.doc / "snapshot-manifest.json").read_text(encoding="utf-8")
        cls.manifest = json.loads(cls.text)
        cls.index_text = (cls.doc / "api-index.json").read_text(encoding="utf-8")
        cls.index = json.loads(cls.index_text)

    def test_layout_is_the_lean_one(self):
        self.assertEqual(
            sorted(item.name for item in self.doc.iterdir()),
            sorted(["README.md", "api-index.json", "pyproject.toml", "snapshot-manifest.json",
                    "examples", "notebooks", "package-src", "sphinx", "tests"]),
        )
        suffixes = {item.suffix.lower() for item in self.doc.rglob("*") if item.is_file()}
        self.assertLessEqual(suffixes, {"", ".py", ".md", ".rst", ".json", ".toml"}, suffixes)

    def test_manifest_matches_the_files(self):
        files = self.manifest["files"]
        self.assertEqual(files["total"], sum(1 for item in self.doc.rglob("*") if item.is_file()))
        for kind in ("package-src", "examples", "tests", "notebooks", "sphinx"):
            with self.subTest(kind=kind):
                self.assertEqual(files[kind], sum(1 for item in (self.doc / kind).rglob("*") if item.is_file()))
                self.assertGreater(files[kind], 0)

    def test_every_part_names_the_same_commit(self):
        self.assertRegex(self.manifest["fdtdx"]["commit"], r"^[0-9a-f]{40}$")
        self.assertRegex(self.manifest["notebooks"]["commit"], r"^[0-9a-f]{40}$")
        metadata = self.index["metadata"]
        self.assertEqual(metadata["source_commit"], self.manifest["fdtdx"]["commit"])
        self.assertEqual(metadata["version"], self.manifest["fdtdx"]["version"])
        self.assertEqual(metadata["export_count"], self.manifest["api_exports"])
        self.assertEqual(len(self.index["entries"]), self.manifest["api_exports"])

    def test_manifest_and_index_record_no_machine_paths(self):
        for text in (self.text, self.index_text):
            self.assertNotRegex(text, r"[A-Za-z]:[\\/]{1,2}Users|/home/|site-packages")
        self.assertEqual(self.manifest["fdtdx"]["repository"], "https://github.com/ymahlau/fdtdx")
        self.assertEqual(self.manifest["notebooks"]["repository"], "https://github.com/ymahlau/fdtdx-notebooks")

    def test_every_member_reference_resolves_and_none_is_unused(self):
        used = {item["ref"] for entry in self.index["entries"] for item in entry.get("members", [])}
        self.assertEqual(used, set(self.index["members"]))


if __name__ == "__main__":
    unittest.main()
