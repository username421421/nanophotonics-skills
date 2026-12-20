"""SKILL.md and the references must name helpers, keywords, and files that exist."""

from __future__ import annotations

import ast
import inspect
import re
import unittest

from _support import REFERENCES_DIR, SKILL_DIR

import house_style as hs

DOCS = [SKILL_DIR / "SKILL.md", *sorted(REFERENCES_DIR.glob("*.md"))]
CODE_BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)
INLINE_CODE = re.compile(r"`([^`\n]+)`")
HELPER_IMPORT = re.compile(r"from house_style import\s+(\([^)]*\)|[^\n]+)")
SKILL_PATH = re.compile(r"\b(scripts|assets|references|tests)/([\w\-]+\.(?:py|md|mplstyle))")
SIBLING_FILE = re.compile(r"^[\w\-]+\.(?:md|mplstyle)$|^(?:house_style|style_qa)\.py$")


def _text(path) -> str:
    return path.read_text(encoding="utf-8")


def _helper_calls(tree: ast.AST):
    """Yield every call to a house_style function, by bare name or as `module.name`."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            name = node.func.id
        elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id in {"hs", "house_style"}:
            name = node.func.attr
        else:
            continue
        if name in hs.__all__ and inspect.isfunction(getattr(hs, name)):
            yield name, node


class DocsTests(unittest.TestCase):
    def test_the_docs_use_the_helper_module(self):
        # Guards the tests below against passing because nothing was found.
        text = "".join(_text(path) for path in DOCS)
        self.assertGreaterEqual(len(HELPER_IMPORT.findall(text)), 3)

    def test_imported_helpers_exist(self):
        for path in DOCS:
            for match in HELPER_IMPORT.finditer(_text(path)):
                names = [name.strip() for name in match.group(1).strip("()").replace("\n", " ").split(",")]
                for name in filter(None, names):
                    with self.subTest(doc=path.name, name=name):
                        self.assertIn(name, hs.__all__)

    def test_helper_calls_use_real_keywords(self):
        checked = 0
        for path in DOCS:
            text = _text(path)
            snippets = CODE_BLOCK.findall(text) + INLINE_CODE.findall(text)
            for snippet in snippets:
                try:
                    tree = ast.parse(snippet)
                except SyntaxError:
                    continue  # prose in backticks, or a call abbreviated with "..."
                for name, call in _helper_calls(tree):
                    parameters = inspect.signature(getattr(hs, name)).parameters
                    takes_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())
                    for keyword in call.keywords:
                        if keyword.arg is None or takes_kwargs:
                            continue
                        checked += 1
                        with self.subTest(doc=path.name, call=name, keyword=keyword.arg):
                            self.assertIn(keyword.arg, parameters)
        self.assertGreater(checked, 0)

    def test_abbreviated_helper_calls_use_real_keywords(self):
        # Calls written with "..." do not parse; check their keywords by pattern.
        pattern = re.compile(r"\b(\w+)\(([^()`\n]*\.\.\.[^()`\n]*)\)")
        for path in DOCS:
            for name, arguments in pattern.findall(_text(path)):
                if name not in hs.__all__ or not inspect.isfunction(getattr(hs, name)):
                    continue
                parameters = inspect.signature(getattr(hs, name)).parameters
                for keyword in re.findall(r"\b(\w+)=", arguments):
                    with self.subTest(doc=path.name, call=name, keyword=keyword):
                        self.assertIn(keyword, parameters)

    def test_named_skill_files_exist(self):
        for path in DOCS:
            text = _text(path)
            for folder, name in SKILL_PATH.findall(text):
                with self.subTest(doc=path.name, file=f"{folder}/{name}"):
                    self.assertTrue((SKILL_DIR / folder / name).is_file())
            for span in INLINE_CODE.findall(text):
                if not SIBLING_FILE.match(span):
                    continue
                with self.subTest(doc=path.name, file=span):
                    self.assertTrue(any((SKILL_DIR / folder / span).is_file() for folder in ("", "references", "scripts", "assets")))

    def test_documented_figure_sizes_match_the_module(self):
        section = _text(REFERENCES_DIR / "style-foundation.md").split("## Figure sizes", 1)[1]
        namespace: dict[str, object] = {}
        exec(CODE_BLOCK.search(section).group(1), namespace)
        documented = namespace["FIG_SIZES"]
        self.assertEqual(sorted(documented), sorted(hs.FIG_SIZES))
        for preset, (width, height) in hs.FIG_SIZES.items():
            with self.subTest(preset=preset):
                self.assertAlmostEqual(documented[preset][0], width, delta=0.01)
                self.assertAlmostEqual(documented[preset][1], height, delta=0.01)

    def test_every_reference_is_reachable_from_skill_md(self):
        skill_text = _text(SKILL_DIR / "SKILL.md")
        for path in sorted(REFERENCES_DIR.glob("*.md")):
            with self.subTest(reference=path.name):
                self.assertIn(path.name, skill_text)


if __name__ == "__main__":
    unittest.main()
