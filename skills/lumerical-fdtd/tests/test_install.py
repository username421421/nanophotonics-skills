"""Install resolution: one installation per invocation, and no silent fallback."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import _support
from _support import clean_env, generated_meta, make_install, run_script

import _lumerical_install as install_module
from _lumerical_install import (
    InstallError, dictionary_build, dictionary_match, dictionary_note, resolve_install,
    version_key)


class ResolveInstallTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_explicit_root_supplies_every_artefact(self):
        root = make_install(self.tmp, library=True)
        install = resolve_install(install=str(root), environ={})
        self.assertEqual(install.root, root)
        self.assertEqual(install.docs_json, root / "api" / "python" / "docs.json")
        self.assertEqual(install.lumapi, root / "api" / "python" / "lumapi.py")
        self.assertEqual(install.library, root / "Resources" / "fdtd-library")
        self.assertIn("--install", install.describe())

    def test_docs_path_inside_an_install_selects_that_install(self):
        root = make_install(self.tmp)
        install = resolve_install(docs=str(root / "api" / "python" / "docs.json"), environ={})
        self.assertEqual(install.root, root)
        # lumapi.py comes from the same root, not from a separate discovery.
        self.assertEqual(install.lumapi, root / "api" / "python" / "lumapi.py")

    def test_missing_explicit_path_is_an_error(self):
        valid = make_install(self.tmp)
        for selector in ("install", "docs", "lumapi"):
            with self.subTest(selector=selector):
                with self.assertRaises(InstallError):
                    # A valid LUMERICAL_HOME must not rescue an invalid selector.
                    resolve_install(**{selector: str(self.tmp / "nowhere" / "docs.json")},
                                    environ={"LUMERICAL_HOME": str(valid)})

    def test_existing_directory_that_is_not_an_install_is_an_error(self):
        (self.tmp / "empty").mkdir()
        with self.assertRaises(InstallError):
            resolve_install(install=str(self.tmp / "empty"), environ={})

    def test_invalid_lumerical_home_is_an_error_not_a_fallthrough(self):
        make_install(self.tmp, version="v252")
        environ = {"LUMERICAL_HOME": str(self.tmp / "missing"),
                   "AWP_ROOT252": str(self.tmp / "ANSYS Inc" / "v252")}
        with self.assertRaises(InstallError) as caught:
            resolve_install(environ=environ)
        self.assertIn("LUMERICAL_HOME", str(caught.exception))

    def test_lumerical_home_outranks_awp_root(self):
        old = make_install(self.tmp, version="v241")
        make_install(self.tmp, version="v261")
        environ = {"LUMERICAL_HOME": str(old),
                   "AWP_ROOT261": str(self.tmp / "ANSYS Inc" / "v261")}
        install = resolve_install(environ=environ)
        self.assertEqual(install.root, old)
        self.assertEqual(install.selected_by, "LUMERICAL_HOME")

    def test_awp_root_prefers_the_newest_release(self):
        make_install(self.tmp, version="v241")
        new = make_install(self.tmp, version="v261")
        environ = {"AWP_ROOT241": str(self.tmp / "ANSYS Inc" / "v241"),
                   "AWP_ROOT261": str(self.tmp / "ANSYS Inc" / "v261")}
        install = resolve_install(environ=environ)
        self.assertEqual(install.root, new)
        self.assertEqual(install.selected_by, "AWP_ROOT261")

    def test_selectors_must_agree_on_one_installation(self):
        first = make_install(self.tmp / "a")
        second = make_install(self.tmp / "b")
        with self.assertRaises(InstallError):
            resolve_install(docs=str(first / "api" / "python" / "docs.json"),
                            lumapi=str(second / "api" / "python" / "lumapi.py"), environ={})

    def test_standalone_docs_file_never_borrows_another_install(self):
        make_install(self.tmp, version="v261")
        loose = self.tmp / "copy" / "docs.json"
        loose.parent.mkdir()
        loose.write_text("{}", encoding="utf-8")
        install = resolve_install(docs=str(loose),
                                  environ={"AWP_ROOT261": str(self.tmp / "ANSYS Inc" / "v261")})
        self.assertIsNone(install.root)
        self.assertEqual(install.docs_json, loose)
        self.assertIsNone(install.optional("lumapi"))
        with self.assertRaises(InstallError):
            install.lumapi

    def test_install_without_requested_artefact_is_an_error(self):
        root = make_install(self.tmp, lumapi=None)
        install = resolve_install(install=str(root), environ={})
        with self.assertRaises(InstallError):
            install.lumapi

    def test_versions_sort_numerically_not_by_drive_letter(self):
        paths = [r"E:\Program Files\Lumerical\v241", r"C:\Program Files\ANSYS Inc\v261\Lumerical",
                 r"D:\Lumerical\v99"]
        self.assertEqual(max(paths, key=version_key), paths[1])
        self.assertEqual(min(paths, key=version_key), paths[2])

    def test_nothing_selected_and_nothing_installed_is_install_not_found(self):
        original = install_module._searched_roots
        install_module._searched_roots = lambda: []
        self.addCleanup(setattr, install_module, "_searched_roots", original)
        with self.assertRaises(install_module.InstallNotFound):
            resolve_install(environ={})


class ReleaseTests(unittest.TestCase):
    """Release and build come from the installation's own VERSION file."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_release_and_build_are_read_from_the_version_file(self):
        root = make_install(self.tmp, build="5120", release="2027R1")
        install = resolve_install(install=str(root), environ={})
        self.assertEqual(install.release, {"release": "2027R1", "minor": "0", "build": "5120"})
        self.assertIn("2027R1 build 5120", install.describe())

    def test_minor_release_is_part_of_the_label(self):
        root = make_install(self.tmp, build="9", release="2027R1", minor="2")
        self.assertIn("2027R1.2 build 9",
                      resolve_install(install=str(root), environ={}).describe())

    def test_missing_or_foreign_version_file_reports_nothing(self):
        root = make_install(self.tmp)
        install = resolve_install(install=str(root), environ={})
        self.assertEqual(install.release, {})
        self.assertNotIn("build", install.describe())
        (root / "VERSION").write_text("not a key value file\n", encoding="utf-8")
        self.assertEqual(install.release, {})

    def test_standalone_file_has_no_release(self):
        loose = self.tmp / "docs.json"
        loose.write_text("{}", encoding="utf-8")
        self.assertEqual(resolve_install(docs=str(loose), environ={}).release, {})


class DictionaryMatchTests(unittest.TestCase):
    """A generated name list is compared with the installation by build number."""

    META = {"product": "FDTD", "version": "9.1.777", "build": "777"}

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def install(self, **kwargs):
        return resolve_install(install=str(make_install(self.tmp, **kwargs)), environ={})

    def test_same_build_matches(self):
        install = self.install(build="777")
        self.assertIs(dictionary_match(self.META, install), True)
        self.assertIn("generated from this build", dictionary_note(self.META, install))

    def test_other_build_is_a_mismatch_that_names_both_and_the_remedy(self):
        install = self.install(build="5120", release="2027R1")
        self.assertIs(dictionary_match(self.META, install), False)
        note = dictionary_note(self.META, install)
        for needle in ("FDTD 9.1.777", "build 777", "2027R1 build 5120", "lum_introspect.py"):
            self.assertIn(needle, note)

    def test_unknown_is_never_reported_as_a_match(self):
        no_version_file = self.install()
        self.assertIsNone(dictionary_match(self.META, no_version_file))
        self.assertIn("not compared", dictionary_note(self.META, no_version_file))
        self.assertIsNone(dictionary_match(self.META, None))
        self.assertIn("no installation", dictionary_note(self.META, None))
        self.assertIsNone(dictionary_match({"product": "FDTD", "version": "unknown"},
                                           self.install(build="777")))

    def test_build_is_taken_from_the_version_string_when_not_recorded(self):
        self.assertEqual(dictionary_build({"version": "9.1.777"}), "777")
        self.assertEqual(dictionary_build({"version": "9.1.777", "build": "42"}), "42")
        self.assertIsNone(dictionary_build({"version": "unknown"}))
        self.assertIsNone(dictionary_build({}))


class ScriptSelectionTests(unittest.TestCase):
    """The command-line helpers refuse an invalid selection with exit code 2."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.example = _support.EXAMPLES / "waveguide_transmission.py"

    def test_linter_rejects_a_nonexistent_docs_path(self):
        result = run_script("lint_lumerical.py", self.example, "--docs",
                            self.tmp / "nope" / "docs.json", "--json")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertNotIn('"status": "pass"', result.stdout)

    def test_linter_rejects_an_invalid_lumerical_home(self):
        env = clean_env(LUMERICAL_HOME=str(self.tmp / "nope"))
        result = run_script("lint_lumerical.py", self.example, env=env)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("LUMERICAL_HOME", result.stderr)

    def test_lookup_helpers_reject_an_invalid_selection(self):
        env = clean_env(LUMERICAL_HOME=str(self.tmp / "nope"))
        for script, args in (("lum_docs.py", ("find", "addrect")),
                             ("lum_example.py", ("categories",))):
            with self.subTest(script=script):
                result = run_script(script, *args, env=env)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        result = run_script("lum_docs.py", "--docs", self.tmp / "nope.json", "props", "addfdtd")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)

    def test_linter_reports_the_selected_installation(self):
        root = make_install(self.tmp)
        result = run_script("lint_lumerical.py", self.example, "--install", root, "--json")
        self.assertIn(result.returncode, (0, 1), result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(Path(report["install"]["root"]), root)
        self.assertEqual(Path(report["install"]["docs"]), root / "api" / "python" / "docs.json")
        self.assertEqual(Path(report["install"]["lumapi"]), root / "api" / "python" / "lumapi.py")
        self.assertEqual(report["install"]["constructor_allowlist"], "lumapi.py")

    # ---- name lists generated from one build, used against another ------------

    def lint(self, root, *flags):
        result = run_script("lint_lumerical.py", self.example, "--install", root, *flags)
        self.assertIn(result.returncode, (0, 1), result.stderr)
        return result

    def test_linter_flags_name_lists_from_another_build(self):
        other = str(int(generated_meta()["build"]) + 1)
        root = make_install(self.tmp, build=other, release="2099R1")
        text = self.lint(root).stdout
        self.assertIn("WARNING - name lists: generated from", text)
        self.assertIn("2099R1 build " + other, text)
        self.assertIn("lum_introspect.py", text)
        report = json.loads(self.lint(root, "--json").stdout)
        self.assertIs(report["vocabulary"]["matches_install"], False)
        self.assertEqual(report["vocabulary"]["build"], generated_meta()["build"])
        self.assertEqual(report["install"]["build"], other)
        self.assertEqual(report["install"]["release"], "2099R1")
        self.assertIn("lum_introspect.py", report["vocabulary"]["note"])

    def test_build_mismatch_does_not_change_the_exit_code(self):
        same = make_install(self.tmp / "same", build=generated_meta()["build"])
        other = make_install(self.tmp / "other", build="1")
        self.assertEqual(self.lint(same).returncode, self.lint(other).returncode)

    def test_linter_confirms_name_lists_from_the_same_build(self):
        root = make_install(self.tmp, build=generated_meta()["build"])
        text = self.lint(root).stdout
        self.assertIn("name lists: generated from this build", text)
        self.assertNotIn("WARNING", text)
        report = json.loads(self.lint(root, "--json").stdout)
        self.assertIs(report["vocabulary"]["matches_install"], True)

    def test_linter_says_when_the_build_cannot_be_compared(self):
        root = make_install(self.tmp)                      # no VERSION file
        text = self.lint(root).stdout
        self.assertIn("not compared", text)
        self.assertNotIn("generated from this build", text)
        report = json.loads(self.lint(root, "--json").stdout)
        self.assertIsNone(report["vocabulary"]["matches_install"])
        self.assertIsNone(report["install"]["build"])

    def test_lookup_notes_name_lists_from_another_build(self):
        other = make_install(self.tmp / "other", build="1", release="2099R1")
        result = run_script("lum_docs.py", "--install", other, "props", "addfdtd", "--grep", "bfast")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("generated from FDTD", result.stdout)
        self.assertIn("2099R1 build 1", result.stderr)
        self.assertIn("lum_introspect.py", result.stderr)
        same = make_install(self.tmp / "same", build=generated_meta()["build"])
        for command in (("props", "addfdtd"), ("materials", "--grep", "Silicon"),
                        ("whichobj", "mode selection")):
            with self.subTest(command=command[0]):
                quiet = run_script("lum_docs.py", "--install", same, *command)
                self.assertEqual(quiet.returncode, 0, quiet.stdout + quiet.stderr)
                self.assertIn("generated from FDTD", quiet.stdout)
                self.assertNotIn("note:", quiet.stderr)

    def test_helpers_run_in_isolated_mode(self):
        # -I drops the script directory from sys.path; the helpers add it back.
        result = run_script("lum_docs.py", "props", "addfdtd", "--grep", "bfast",
                            python_flags=("-I", "-B"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("bfast", result.stdout)

    def test_docs_search_points_to_the_example_library_when_nothing_matches(self):
        root = make_install(self.tmp, library=True)
        result = run_script("lum_docs.py", "--install", root, "search", "directivity")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("lum_example.py search", result.stdout)
        found = run_script("lum_example.py", "--install", root, "search", "directivity")
        self.assertEqual(found.returncode, 0, found.stdout + found.stderr)
        self.assertIn("directivity", found.stdout)


if __name__ == "__main__":
    unittest.main()
