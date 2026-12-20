"""Solver-free tests for install_skills.py. Run from the repository root:

    python -m unittest discover -s tests -v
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

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("install_skills", REPO_ROOT / "install_skills.py")
install_skills = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = install_skills  # dataclasses resolve annotations through sys.modules
SPEC.loader.exec_module(install_skills)


def run(*argv: str) -> tuple[int, str]:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        code = install_skills.main(list(argv))
    return code, buffer.getvalue()


class InstallerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.source = root / "skills"
        self.home = root / "home" / "skills"
        skill = self.source / "demo"
        (skill / "references").mkdir(parents=True)
        (skill / "__pycache__").mkdir()
        (skill / "SKILL.md").write_bytes(b"---\nname: demo\n---\n\nBody line.\n")
        (skill / "references" / "notes.md").write_bytes(b"alpha\nbeta\n")
        (skill / "__pycache__" / "junk.pyc").write_bytes(b"\x00\x01")
        self.args = ("--source", str(self.source), "--dest", str(self.home))

    def test_install_then_check_is_in_sync(self) -> None:
        code, _ = run(*self.args)
        self.assertEqual(code, 0)
        dest = self.home / "demo"
        self.assertEqual((dest / "references" / "notes.md").read_bytes(), b"alpha\nbeta\n")
        self.assertFalse((dest / "__pycache__").exists())
        manifest = json.loads((dest / install_skills.MANIFEST_NAME).read_text(encoding="utf-8"))
        self.assertEqual(sorted(manifest["files"]), ["SKILL.md", "references/notes.md"])
        code, text = run(*self.args, "--check")
        self.assertEqual(code, 0, text)
        self.assertIn("in sync", text)

    def test_line_ending_difference_counts_as_equal(self) -> None:
        run(*self.args)
        target = self.home / "demo" / "references" / "notes.md"
        target.write_bytes(b"alpha\r\nbeta\r\n")
        code, text = run(*self.args, "--check")
        self.assertEqual(code, 0, text)
        run(*self.args)
        self.assertEqual(target.read_bytes(), b"alpha\r\nbeta\r\n")

    def test_check_and_dry_run_report_without_writing(self) -> None:
        run(*self.args)
        (self.source / "demo" / "references" / "notes.md").write_bytes(b"alpha\ngamma\n")
        (self.source / "demo" / "new.md").write_bytes(b"new\n")
        code, text = run(*self.args, "--check")
        self.assertEqual(code, 1, text)
        self.assertIn("~ references/notes.md", text)
        self.assertIn("+ new.md", text)
        code, _ = run(*self.args, "--dry-run")
        self.assertEqual(code, 0)
        self.assertEqual((self.home / "demo" / "references" / "notes.md").read_bytes(), b"alpha\nbeta\n")
        self.assertFalse((self.home / "demo" / "new.md").exists())
        run(*self.args)
        self.assertEqual((self.home / "demo" / "references" / "notes.md").read_bytes(), b"alpha\ngamma\n")
        self.assertTrue((self.home / "demo" / "new.md").is_file())

    def test_check_against_missing_destination_writes_nothing(self) -> None:
        code, text = run(*self.args, "--check")
        self.assertEqual(code, 1, text)
        self.assertFalse(self.home.exists())

    def test_unmanaged_files_are_reported_and_kept(self) -> None:
        run(*self.args)
        extra = self.home / "demo" / "scripts" / "legacy" / "old.py"
        extra.parent.mkdir(parents=True)
        extra.write_bytes(b"print('mine')\n")
        code, text = run(*self.args, "--check")
        self.assertEqual(code, 0, text)
        self.assertIn("? scripts/legacy/old.py", text)
        run(*self.args, "--prune")
        self.assertTrue(extra.is_file())

    def test_stale_files_need_prune(self) -> None:
        run(*self.args)
        (self.source / "demo" / "references" / "notes.md").unlink()
        stale = self.home / "demo" / "references" / "notes.md"
        code, text = run(*self.args, "--check")
        self.assertEqual(code, 1, text)
        self.assertIn("- references/notes.md", text)
        run(*self.args)
        self.assertTrue(stale.is_file(), "a plain install must not delete")
        code, text = run(*self.args, "--check")
        self.assertEqual(code, 1, "still stale after an install without --prune")
        run(*self.args, "--prune")
        self.assertFalse(stale.exists())
        self.assertFalse(stale.parent.exists(), "emptied directory is removed")
        code, text = run(*self.args, "--check")
        self.assertEqual(code, 0, text)

    def test_independent_checkout_is_skipped_unless_allowed(self) -> None:
        git_file = self.home / "demo" / ".git" / "config"
        git_file.parent.mkdir(parents=True)
        git_file.write_bytes(b"[core]\n")
        code, text = run(*self.args, "--prune", "--force")
        self.assertEqual(code, 0, text)
        self.assertIn("independent checkout", text)
        self.assertEqual(sorted(p.name for p in (self.home / "demo").iterdir()), [".git"], "nothing may be written")

        code, text = run(*self.args, "--allow-nested-git", "--prune")
        self.assertEqual(code, 0, text)
        self.assertTrue((self.home / "demo" / "SKILL.md").is_file())
        self.assertEqual(git_file.read_bytes(), b"[core]\n")
        self.assertNotIn(".git/config", text)
        code, text = run(*self.args, "--check")
        self.assertEqual(code, 0, text)

    def test_edit_after_install_is_a_conflict_and_is_kept(self) -> None:
        run(*self.args)
        edited = self.home / "demo" / "references" / "notes.md"
        edited.write_bytes(b"alpha\nbeta\nmy local note\n")
        (self.source / "demo" / "references" / "notes.md").write_bytes(b"alpha\ngamma\n")
        code, text = run(*self.args, "--check")
        self.assertEqual(code, 1, text)
        self.assertIn("! references/notes.md", text)
        code, text = run(*self.args, "--prune")
        self.assertEqual(code, 0, text)
        self.assertEqual(edited.read_bytes(), b"alpha\nbeta\nmy local note\n", "a local edit must survive")
        self.assertIn("1 conflicts kept", text)
        manifest = json.loads((self.home / "demo" / install_skills.MANIFEST_NAME).read_text(encoding="utf-8"))
        self.assertNotIn("references/notes.md", manifest["files"], "a kept conflict is not recorded as ours")
        code, text = run(*self.args, "--force")
        self.assertEqual(code, 0, text)
        self.assertEqual(edited.read_bytes(), b"alpha\ngamma\n")
        code, text = run(*self.args, "--check")
        self.assertEqual(code, 0, text)

    def test_foreign_file_without_manifest_is_a_conflict(self) -> None:
        foreign = self.home / "demo" / "SKILL.md"
        foreign.parent.mkdir(parents=True)
        foreign.write_bytes(b"someone else's skill with the same name\n")
        code, text = run(*self.args)
        self.assertEqual(code, 0, text)
        self.assertIn("! SKILL.md", text)
        self.assertEqual(foreign.read_bytes(), b"someone else's skill with the same name\n")

    def test_edited_managed_file_that_left_the_source_is_not_pruned(self) -> None:
        run(*self.args)
        (self.source / "demo" / "references" / "notes.md").unlink()
        edited = self.home / "demo" / "references" / "notes.md"
        edited.write_bytes(b"alpha\nbeta\nplus my notes\n")
        code, text = run(*self.args, "--prune")
        self.assertEqual(code, 0, text)
        self.assertIn("? references/notes.md", text)
        self.assertTrue(edited.is_file())

    def _link_directory(self, link: Path, target: Path) -> None:
        """Create a directory link without needing administrator rights."""
        if os.name == "nt":
            made = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
            if made.returncode != 0:
                self.skipTest("cannot create a junction here")
        else:
            os.symlink(target, link, target_is_directory=True)

    def test_destination_skill_that_is_a_link_is_not_touched(self) -> None:
        elsewhere = Path(self._tmp.name) / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "keep.txt").write_bytes(b"keep\n")
        self.home.mkdir(parents=True)
        self._link_directory(self.home / "demo", elsewhere)
        code, text = run(*self.args, "--force", "--prune")
        self.assertEqual(code, 0, text)
        self.assertIn("destination is a link", text)
        self.assertEqual(sorted(p.name for p in elsewhere.iterdir()), ["keep.txt"])
        code, text = run(*self.args, "--check")
        self.assertEqual(code, 1, "a skill that could not be compared is not reported as in sync")

    def test_link_inside_a_skill_is_never_written_through(self) -> None:
        elsewhere = Path(self._tmp.name) / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "notes.md").write_bytes(b"outside\n")
        (self.home / "demo").mkdir(parents=True)
        self._link_directory(self.home / "demo" / "references", elsewhere)
        code, text = run(*self.args, "--force", "--prune")
        self.assertEqual(code, 0, text)
        self.assertIn("x references/notes.md", text)
        self.assertEqual((elsewhere / "notes.md").read_bytes(), b"outside\n")
        self.assertEqual(sorted(p.name for p in elsewhere.iterdir()), ["notes.md"])
        self.assertTrue((self.home / "demo" / "SKILL.md").is_file(), "files outside the link still install")

    def test_link_to_another_folder_of_the_same_skill_is_not_written_through(self) -> None:
        dest = self.home / "demo"
        (dest / "other").mkdir(parents=True)
        (dest / "other" / "notes.md").write_bytes(b"mine\n")
        self._link_directory(dest / "references", dest / "other")
        code, text = run(*self.args, "--force", "--prune")
        self.assertIn("x references/notes.md", text)
        self.assertEqual((dest / "other" / "notes.md").read_bytes(), b"mine\n")

    def test_hard_link_to_the_old_content_is_not_written_through(self) -> None:
        run(*self.args)
        target = self.home / "demo" / "references" / "notes.md"
        outside = Path(self._tmp.name) / "outside.md"
        outside.write_bytes(target.read_bytes())
        target.unlink()
        try:
            os.link(outside, target)
        except OSError:
            self.skipTest("cannot create a hard link here")
        (self.source / "demo" / "references" / "notes.md").write_bytes(b"alpha\ngamma\n")
        code, text = run(*self.args)
        self.assertEqual(code, 0, text)
        self.assertEqual(target.read_bytes(), b"alpha\ngamma\n")
        self.assertEqual(outside.read_bytes(), b"alpha\nbeta\n", "the file sharing the old content is untouched")

    def _plan(self):
        return install_skills.make_plan(self.source / "demo", Path(os.path.realpath(self.home)) / "demo")

    def test_file_edited_after_the_comparison_is_left_alone(self) -> None:
        run(*self.args)
        (self.source / "demo" / "references" / "notes.md").write_bytes(b"alpha\ngamma\n")
        plan = self._plan()
        self.assertEqual(plan.update, ["references/notes.md"])
        edited = self.home / "demo" / "references" / "notes.md"
        edited.write_bytes(b"edited while the installer was running\n")
        outcome = install_skills.apply_plan(plan, prune=True, force=True, state={})
        self.assertEqual(edited.read_bytes(), b"edited while the installer was running\n")
        self.assertEqual(outcome.skipped, ["references/notes.md"])
        self.assertEqual(outcome.written, 0)
        manifest = json.loads((self.home / "demo" / install_skills.MANIFEST_NAME).read_text(encoding="utf-8"))
        self.assertNotIn("references/notes.md", manifest["files"])

    def test_stale_file_edited_after_the_comparison_is_not_deleted(self) -> None:
        run(*self.args)
        (self.source / "demo" / "references" / "notes.md").unlink()
        plan = self._plan()
        self.assertEqual(plan.stale, ["references/notes.md"])
        edited = self.home / "demo" / "references" / "notes.md"
        edited.write_bytes(b"now it holds my notes\n")
        outcome = install_skills.apply_plan(plan, prune=True, force=True, state={})
        self.assertEqual(edited.read_bytes(), b"now it holds my notes\n")
        self.assertEqual(outcome.removed, 0)
        self.assertIn("references/notes.md", outcome.skipped)

    def test_file_that_appears_where_one_was_to_be_added_is_kept(self) -> None:
        plan = self._plan()
        self.assertIn("SKILL.md", plan.add)
        appeared = self.home / "demo" / "SKILL.md"
        appeared.parent.mkdir(parents=True)
        appeared.write_bytes(b"created by something else meanwhile\n")
        outcome = install_skills.apply_plan(plan, prune=False, force=True, state={})
        self.assertEqual(appeared.read_bytes(), b"created by something else meanwhile\n")
        self.assertIn("SKILL.md", outcome.skipped)

    def test_link_that_appears_after_the_comparison_blocks_the_write(self) -> None:
        plan = self._plan()
        elsewhere = Path(self._tmp.name) / "elsewhere"
        elsewhere.mkdir()
        (self.home / "demo").mkdir(parents=True)
        self._link_directory(self.home / "demo" / "references", elsewhere)
        outcome = install_skills.apply_plan(plan, prune=False, force=True, state={})
        self.assertEqual(list(elsewhere.iterdir()), [], "nothing may be written through the new link")
        self.assertIn("references/notes.md", outcome.skipped)

    def test_checkout_that_appears_after_the_comparison_blocks_the_skill(self) -> None:
        plan = self._plan()
        (self.home / "demo" / ".git").mkdir(parents=True)
        outcome = install_skills.apply_plan(plan, prune=True, force=True, state={})
        self.assertEqual(sorted(p.name for p in (self.home / "demo").iterdir()), [".git"])
        self.assertFalse(outcome.manifest_written)
        self.assertTrue(outcome.skipped)

    def test_manifest_that_is_a_link_is_not_written(self) -> None:
        outside = Path(self._tmp.name) / "outside.json"
        outside.write_bytes(b"{}\n")
        (self.home / "demo").mkdir(parents=True)
        try:
            os.symlink(outside, self.home / "demo" / install_skills.MANIFEST_NAME)
        except (OSError, NotImplementedError):
            self.skipTest("cannot create a file symlink here")
        code, text = run(*self.args)
        self.assertEqual(code, 1, text)
        self.assertEqual(outside.read_bytes(), b"{}\n")
        self.assertIn("not written", text)

    def test_incomplete_install_exits_nonzero_and_names_the_file(self) -> None:
        run(*self.args)
        (self.source / "demo" / "references" / "notes.md").write_bytes(b"alpha\ngamma\n")
        real_apply = install_skills.apply_plan

        def edit_then_apply(plan, *rest, **kwargs):
            (plan.dest / "references" / "notes.md").write_bytes(b"raced\n")
            return real_apply(plan, *rest, **kwargs)

        install_skills.apply_plan = edit_then_apply
        try:
            code, text = run(*self.args)
        finally:
            install_skills.apply_plan = real_apply
        self.assertEqual(code, 1, text)
        self.assertIn("* references/notes.md", text)
        self.assertEqual((self.home / "demo" / "references" / "notes.md").read_bytes(), b"raced\n")

    def test_destination_inside_a_git_work_tree_is_announced(self) -> None:
        project = Path(self._tmp.name) / "project"
        (project / ".git").mkdir(parents=True)
        code, text = run("--source", str(self.source), "--dest", str(project / ".agents" / "skills"))
        self.assertEqual(code, 0, text)
        self.assertIn("inside the git work tree", text)
        self.assertTrue((project / ".agents" / "skills" / "demo" / "SKILL.md").is_file())

    def test_home_reached_through_a_link_still_installs(self) -> None:
        real_home = Path(self._tmp.name) / "real-home"
        real_home.mkdir()
        link_home = Path(self._tmp.name) / "link-home"
        self._link_directory(link_home, real_home)
        code, text = run("--source", str(self.source), "--dest", str(link_home))
        self.assertEqual(code, 0, text)
        self.assertTrue((real_home / "demo" / "SKILL.md").is_file())

    @unittest.skipUnless(shutil.which("git"), "git is not installed")
    def test_copy_of_an_older_tracked_version_updates_without_a_manifest(self) -> None:
        def git(*args: str) -> None:
            subprocess.run(
                ["git", "-C", str(self.source), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                 "-c", "core.autocrlf=false", *args],
                check=True, capture_output=True,
            )

        notes = self.source / "demo" / "references" / "notes.md"
        git("init", "-q")
        git("add", "-A")
        git("commit", "-q", "-m", "first")
        notes.write_bytes(b"alpha\ngamma\n")          # newer version, not committed yet

        old_copy = self.home / "demo" / "references" / "notes.md"
        old_copy.parent.mkdir(parents=True)
        old_copy.write_bytes(b"alpha\r\nbeta\r\n")      # the committed version, Windows line endings
        code, text = run(*self.args)
        self.assertEqual(code, 0, text)
        self.assertIn("~ references/notes.md", text)
        self.assertEqual(old_copy.read_bytes(), b"alpha\ngamma\n")

    @unittest.skipUnless(shutil.which("git"), "git is not installed")
    def test_leftover_from_repository_history_is_stale_without_a_manifest(self) -> None:
        def git(*args: str) -> None:
            subprocess.run(
                ["git", "-C", str(self.source), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                 "-c", "core.autocrlf=false", *args],
                check=True, capture_output=True,
            )

        retired = self.source / "demo" / "references" / "retired.md"
        retired.write_bytes(b"old text\n")
        twin = self.source / "demo" / "retired-twin.md"   # same content at a second path
        twin.write_bytes(b"old text\n")
        git("init", "-q")
        git("add", "-A")
        git("commit", "-q", "-m", "first")
        retired.unlink()
        twin.unlink()
        git("add", "-A")
        git("commit", "-q", "-m", "retire two files")

        dest = self.home / "demo"
        (dest / "references").mkdir(parents=True)
        shipped_copy = dest / "references" / "retired.md"
        shipped_copy.write_bytes(b"old text\r\n")          # same file, Windows line endings
        twin_copy = dest / "retired-twin.md"
        twin_copy.write_bytes(b"old text\n")
        edited_copy = dest / "references" / "notes.md.bak"
        edited_copy.write_bytes(b"mine\n")                   # never shipped
        code, text = run(*self.args, "--check")
        self.assertEqual(code, 1, text)
        self.assertIn("- references/retired.md", text)
        self.assertIn("? references/notes.md.bak", text)
        run(*self.args, "--prune")
        self.assertFalse(shipped_copy.exists())
        self.assertFalse(twin_copy.exists(), "identical content at a second path is stale too")
        self.assertTrue(edited_copy.is_file())

    @unittest.skipUnless(shutil.which("git"), "git is not installed")
    def test_edited_copy_of_a_retired_file_is_kept(self) -> None:
        def git(*args: str) -> None:
            subprocess.run(
                ["git", "-C", str(self.source), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                 "-c", "core.autocrlf=false", *args],
                check=True, capture_output=True,
            )

        retired = self.source / "demo" / "retired.md"
        retired.write_bytes(b"old text\n")
        git("init", "-q")
        git("add", "-A")
        git("commit", "-q", "-m", "first")
        retired.unlink()
        git("add", "-A")
        git("commit", "-q", "-m", "retire a file")

        edited = self.home / "demo" / "retired.md"
        edited.parent.mkdir(parents=True)
        edited.write_bytes(b"old text plus my notes\n")
        code, text = run(*self.args, "--prune")
        self.assertEqual(code, 0, text)
        self.assertIn("? retired.md", text)
        self.assertTrue(edited.is_file())

    def test_file_planted_at_a_guessable_temporary_name_is_not_used(self) -> None:
        run(*self.args)
        dest = self.home / "demo"
        planted = [
            dest / "references" / f".notes.md.skills-tmp-{os.getpid()}",
            dest / f"{install_skills.MANIFEST_NAME}.skills-tmp-{os.getpid()}",
        ]
        for path in planted:
            path.write_bytes(b"not the installer's file\n")
        (self.source / "demo" / "references" / "notes.md").write_bytes(b"alpha\ngamma\n")
        code, text = run(*self.args)
        self.assertEqual(code, 0, text)
        self.assertEqual((dest / "references" / "notes.md").read_bytes(), b"alpha\ngamma\n")
        for path in planted:
            self.assertEqual(path.read_bytes(), b"not the installer's file\n", path.name)

    def test_failed_swap_removes_only_its_own_temporary_file(self) -> None:
        run(*self.args)
        dest = self.home / "demo"
        bystander = dest / "references" / ".notes.md.keep.skills-tmp"
        bystander.write_bytes(b"someone else's\n")
        (self.source / "demo" / "references" / "notes.md").write_bytes(b"alpha\ngamma\n")
        real_replace = os.replace

        def failing_replace(src, dst, *args, **kwargs):
            if Path(dst).name == "notes.md":
                raise PermissionError("locked")
            return real_replace(src, dst, *args, **kwargs)

        with mock.patch.object(install_skills.os, "replace", side_effect=failing_replace):
            code, text = run(*self.args)
        self.assertEqual(code, 1, text)
        self.assertEqual((dest / "references" / "notes.md").read_bytes(), b"alpha\nbeta\n")
        self.assertEqual(
            sorted(path.name for path in (dest / "references").iterdir()),
            [".notes.md.keep.skills-tmp", "notes.md"],
        )
        self.assertEqual(bystander.read_bytes(), b"someone else's\n")

    def test_temporary_file_is_created_exclusively(self) -> None:
        calls = []
        real_mkstemp = install_skills.tempfile.mkstemp

        def recording_mkstemp(*args, **kwargs):
            calls.append(kwargs)
            return real_mkstemp(*args, **kwargs)

        with mock.patch.object(install_skills.tempfile, "mkstemp", side_effect=recording_mkstemp):
            code, text = run(*self.args)
        self.assertEqual(code, 0, text)
        self.assertEqual(len(calls), 3, "two files and the manifest")
        dest = self.home / "demo"
        for kwargs in calls:
            self.assertTrue(Path(kwargs["dir"]).is_relative_to(dest), kwargs)
        leftovers = [path.name for path in dest.rglob("*.skills-tmp")]
        self.assertEqual(leftovers, [])

    def test_unknown_skill_is_an_error(self) -> None:
        code, text = run(*self.args, "--skill", "nope")
        self.assertEqual(code, 2)
        self.assertIn("unknown skill", text)

    def test_destination_that_is_the_source_is_skipped(self) -> None:
        code, text = run("--source", str(self.source), "--dest", str(self.source), "--check")
        self.assertEqual(code, 0, text)
        self.assertIn("source directory itself", text)
        self.assertFalse((self.source / "demo" / install_skills.MANIFEST_NAME).exists())


class RepositoryLayoutTests(unittest.TestCase):
    def test_every_skill_has_named_frontmatter(self) -> None:
        skills = sorted(path for path in (REPO_ROOT / "skills").iterdir() if path.is_dir())
        self.assertTrue(skills)
        for skill in skills:
            text = (skill / "SKILL.md").read_text(encoding="utf-8")
            self.assertTrue(text.startswith("---"), f"{skill.name}: SKILL.md must start with frontmatter")
            frontmatter = text.split("---", 2)[1]
            self.assertIn(f"name: {skill.name}", frontmatter)
            self.assertIn("description:", frontmatter)

    def test_eval_cases_name_real_skills(self) -> None:
        skills = {path.name for path in (REPO_ROOT / "skills").iterdir() if (path / "SKILL.md").is_file()}
        cases = json.loads((REPO_ROOT / "evals" / "skill_selection.json").read_text(encoding="utf-8"))["cases"]
        self.assertEqual(len({case["id"] for case in cases}), len(cases), "case ids must be unique")
        for case in cases:
            self.assertTrue(case["prompt"].strip(), case["id"])
            self.assertIn(case["expect_skill"], skills | {None}, case["id"])
            self.assertIsInstance(case["expect_actions"], list, case["id"])
            self.assertIsInstance(case["forbidden"], list, case["id"])
        self.assertEqual({case["expect_skill"] for case in cases} - {None}, skills, "every skill needs a case")

    def test_readme_test_commands_point_at_real_paths(self) -> None:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        for line in readme.splitlines():
            line = line.strip()
            if line.startswith("python -m unittest discover -s "):
                target = line.split("-s ", 1)[1].split()[0]
                self.assertTrue((REPO_ROOT / target).is_dir(), f"README names a missing test directory: {target}")
            elif line.startswith("python ") and line.endswith(".py"):
                target = line.split()[1]
                self.assertTrue((REPO_ROOT / target).is_file(), f"README names a missing script: {target}")


if __name__ == "__main__":
    unittest.main()
