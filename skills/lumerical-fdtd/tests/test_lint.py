"""The linter checks a property against the object type it is applied to."""

from __future__ import annotations

import tempfile
import textwrap
import unittest
from pathlib import Path

import _support
from _support import make_install

import lint_lumerical
from _lumerical_install import resolve_install


def lint(source, vocab):
    return lint_lumerical.lint_source(textwrap.dedent(source), vocab)


def errors(findings):
    return [f for f in findings if f["level"] == "error"]


class ObjectAwareLintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The generated dictionary ships with the skill; no installation needed.
        cls.vocab = lint_lumerical.load_vocabulary(None)

    def test_constructor_keyword_must_belong_to_that_object(self):
        findings = lint("""
            import lumapi
            fdtd = lumapi.FDTD(hide=True)
            fdtd.addrect(mesh_accuracy=3)
        """, self.vocab)
        self.assertEqual(len(errors(findings)), 1, findings)
        self.assertIn("mesh accuracy", findings[0]["message"])
        self.assertIn("addrect", findings[0]["message"])
        self.assertIn("addfdtd", findings[0]["fix"])

    def test_setnamed_on_the_solver_must_use_a_solver_property(self):
        findings = lint("""
            import lumapi
            fdtd = lumapi.FDTD(hide=True)
            fdtd.setnamed("FDTD", "radius", 3)
        """, self.vocab)
        self.assertEqual(len(errors(findings)), 1, findings)
        self.assertIn("radius", findings[0]["message"])
        self.assertIn("FDTD", findings[0]["message"])

    def test_properties_mapping_and_named_objects_are_typed(self):
        findings = lint("""
            import lumapi
            from collections import OrderedDict
            fdtd = lumapi.FDTD(hide=True)
            fdtd.addrect(properties=OrderedDict([("name", "box"), ("x span", 1e-6), ("radius", 2)]))
            fdtd.addcircle()
            fdtd.set("name", "disk")
            fdtd.set("x span", 1e-6)

            def later(fdtd):
                fdtd.setnamed("box", "radius", 1)
                fdtd.setnamed("disk", "radius", 1)
        """, self.vocab)
        lines = sorted(f["line"] for f in errors(findings))
        # the mapping key, set() on the circle, and setnamed on the rectangle
        self.assertEqual(lines, [5, 8, 11], findings)

    def test_valid_code_is_clean(self):
        findings = lint("""
            import lumapi
            from collections import OrderedDict
            fdtd = lumapi.FDTD(hide=True)
            fdtd.addfdtd(properties=OrderedDict([("dimension", "3D"), ("mesh accuracy", 3)]))
            fdtd.setnamed("FDTD", "mesh accuracy", 4)
            fdtd.addrect(name="core", x_span=1e-6)
            fdtd.addcircle()
            fdtd.set("radius", 1e-6)
            fdtd.setglobalsource("wavelength start", 1e-6)
            fdtd.setglobalmonitor("frequency points", 11)
        """, self.vocab)
        self.assertEqual(findings, [])

    def test_unknown_object_type_is_never_an_error(self):
        # Type cannot be inferred: a helper receives the session, a name comes
        # from a variable, and the selection is lost after a branch.
        findings = lint("""
            import lumapi
            fdtd = lumapi.FDTD(hide=True)

            def helper(fdtd, name):
                fdtd.set("radius", 1)
                fdtd.setnamed(name, "radius", 1)

            fdtd.addrect()
            if fdtd.getnamednumber("x") > 0:
                fdtd.addsphere()
            fdtd.set("radius", 1)
            fdtd.addrect()
            helper(fdtd, "x")
            fdtd.set("radius", 1)
        """, self.vocab)
        self.assertEqual(errors(findings), [], findings)

    def test_user_properties_on_groups_are_only_advisory(self):
        findings = lint("""
            import lumapi
            fdtd = lumapi.FDTD(hide=True)
            fdtd.addanalysisgroup()
            fdtd.adduserprop("cone angle", 0, 30)
            fdtd.set("cone angle", 20)
            fdtd.set("radius", 2)
        """, self.vocab)
        self.assertEqual(errors(findings), [], findings)
        self.assertEqual([f["line"] for f in findings], [7])
        self.assertEqual(findings[0]["level"], "warning")

    def test_global_source_and_monitor_settings_are_not_interchangeable(self):
        findings = lint("""
            import lumapi
            fdtd = lumapi.FDTD(hide=True)
            fdtd.setglobalsource("frequency points", 5)
        """, self.vocab)
        self.assertEqual(len(errors(findings)), 1, findings)

    def test_misspelled_property_still_gets_a_suggestion(self):
        findings = lint("""
            import lumapi
            fdtd = lumapi.FDTD(hide=True)
            fdtd.addcircle()
            fdtd.set("raduis", 1)
        """, self.vocab)
        self.assertEqual(len(errors(findings)), 1, findings)
        self.assertIn("radius", findings[0]["fix"])

    def test_bundled_examples_are_clean(self):
        for example in sorted(_support.EXAMPLES.glob("*.py")):
            with self.subTest(example=example.name):
                findings = lint_lumerical.lint_file(example, self.vocab, [])
                self.assertEqual(findings, [])


class OneInstallTests(unittest.TestCase):
    """docs.json and the constructor allowlist come from the same installation."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_allowlist_comes_from_the_selected_installation(self):
        # This fake lumapi.py does not allow keyword arguments on addcircle,
        # unlike any real one. Honouring it proves no other install was read.
        root = make_install(self.tmp)
        install = resolve_install(docs=str(root / "api" / "python" / "docs.json"), environ={})
        vocab = lint_lumerical.load_vocabulary(install)
        self.assertEqual(vocab.meta["constructor_allowlist"], "lumapi.py")
        self.assertEqual(Path(vocab.meta["lumapi"]), root / "api" / "python" / "lumapi.py")
        findings = lint("""
            import lumapi
            fdtd = lumapi.FDTD(hide=True)
            fdtd.addcircle(radius=1e-6)
            fdtd.addrect(x_span=1e-6)
        """, vocab)
        self.assertEqual([(f["line"], f["kind"]) for f in errors(findings)], [(4, "constructor")])

    def test_standalone_docs_file_uses_the_builtin_allowlist(self):
        loose = self.tmp / "docs.json"
        loose.write_text('{"addrect": {"text": ""}, "adddipole": {"text": ""}}', encoding="utf-8")
        vocab = lint_lumerical.load_vocabulary(resolve_install(docs=str(loose), environ={}))
        self.assertEqual(vocab.meta["constructor_allowlist"], "built-in fallback")
        self.assertIsNone(vocab.meta["lumapi"])
        findings = lint("""
            import lumapi
            fdtd = lumapi.FDTD(hide=True)
            fdtd.adddipole(x=0.0)
        """, vocab)
        self.assertEqual([f["kind"] for f in errors(findings)], ["constructor"])

    def test_no_installation_skips_only_the_command_check(self):
        vocab = lint_lumerical.load_vocabulary(None)
        self.assertEqual(vocab.commands, set())
        self.assertIsNone(vocab.meta["selected_by"])
        findings = lint("""
            import lumapi
            fdtd = lumapi.FDTD(hide=True)
            fdtd.notacommand()
            fdtd.setnamed("FDTD", "radius", 3)
        """, vocab)
        self.assertEqual([f["kind"] for f in findings], ["property"])


if __name__ == "__main__":
    unittest.main()
