"""house_style must import cleanly and export exactly what it defines."""

from __future__ import annotations

import ast
import importlib
import inspect
import unittest
import warnings

from _support import SCRIPTS_DIR

import house_style as hs
import style_qa


class PublicApiTests(unittest.TestCase):
    def test_module_imports_without_warnings(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            importlib.reload(importlib.import_module("house_style"))

    def test_all_lists_exactly_the_public_definitions(self):
        tree = ast.parse((SCRIPTS_DIR / "house_style.py").read_text(encoding="utf-8"))
        defined = set()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                defined.add(node.name)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = [node.target] if isinstance(node, ast.AnnAssign) else node.targets
                defined.update(t.id for t in targets if isinstance(t, ast.Name) and t.id.isupper())
        public = {name for name in defined if not name.startswith("_")}
        self.assertEqual(len(hs.__all__), len(set(hs.__all__)))
        self.assertEqual(set(hs.__all__), public)
        for name in hs.__all__:
            with self.subTest(name=name):
                self.assertTrue(hasattr(hs, name))

    def test_every_public_function_has_a_docstring(self):
        for name in hs.__all__:
            obj = getattr(hs, name)
            if inspect.isfunction(obj):
                with self.subTest(name=name):
                    self.assertTrue(inspect.getdoc(obj))

    def test_export_default_is_the_exact_canvas(self):
        default = inspect.signature(hs.save_publication_figure).parameters["bbox_inches"].default
        self.assertIsNone(default)

    def test_typography_stays_within_the_style_range(self):
        for key, value in hs.typography_rcparams().items():
            with self.subTest(key=key):
                self.assertGreaterEqual(value, hs.MIN_FINAL_FONTSIZE_PT)
                self.assertLessEqual(value, hs.MAX_FINAL_FONTSIZE_PT)
        self.assertLessEqual(hs.PANEL_LABEL_FONTSIZE_PT, hs.MAX_FINAL_FONTSIZE_PT)
        self.assertGreaterEqual(hs.IMAGE_ANNOTATION_FONTSIZE_PT, hs.MIN_FINAL_FONTSIZE_PT)

    def test_the_lint_uses_the_same_font_range(self):
        self.assertEqual(style_qa.MIN_FONT_PT, hs.MIN_FINAL_FONTSIZE_PT)
        self.assertEqual(style_qa.MAX_FONT_PT, hs.MAX_FINAL_FONTSIZE_PT)


if __name__ == "__main__":
    unittest.main()
