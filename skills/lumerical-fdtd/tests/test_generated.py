"""The generated name lists say which installation they describe, and nothing else.

`lum_introspect.py` needs a session to collect names, so these tests never run
it. They exercise only its renderers, which turn an already collected
dictionary into the files under `references/generated/`.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import _support
from _support import generated_meta

import lum_introspect

GENERATED_DIR = _support.GENERATED.parent


def read(path):
    return Path(path).read_text(encoding="utf-8").replace("\r\n", "\n")


class ShippedNameListTests(unittest.TestCase):
    def test_meta_names_the_build_and_holds_no_path(self):
        meta = generated_meta()
        for key in ("product", "version", "build", "generated"):
            self.assertTrue(meta.get(key), key)
        for key, value in meta.items():
            self.assertNotRegex(str(value), r"[\\/]|^[A-Za-z]:", "meta[%r] looks like a path" % key)

    def test_markdown_files_are_the_rendering_of_the_json(self):
        data = json.loads(read(_support.GENERATED))
        with tempfile.TemporaryDirectory() as tmp:
            properties, materials = Path(tmp) / "properties.md", Path(tmp) / "materials.md"
            lum_introspect.write_markdown(data, properties)
            lum_introspect.write_materials(data["materials"], materials, data["meta"])
            self.assertEqual(read(properties), read(GENERATED_DIR / "fdtd-properties.md"))
            self.assertEqual(read(materials), read(GENERATED_DIR / "fdtd-materials.md"))

    def test_every_file_says_where_it_came_from_and_how_to_regenerate(self):
        meta = generated_meta()
        for name in ("fdtd-properties.md", "fdtd-materials.md"):
            with self.subTest(file=name):
                head = "\n".join(read(GENERATED_DIR / name).splitlines()[:6])
                self.assertIn("Generated on %s from `%s` version `%s`"
                              % (meta["generated"], meta["product"], meta["version"]), head)
                self.assertIn("build " + meta["build"], head)
                self.assertIn("These names belong to that installation", head)
                self.assertIn("python scripts/lum_introspect.py", head)


class RendererTests(unittest.TestCase):
    DATA = {
        "meta": {"product": "FDTD", "version": "9.1.777", "release": "2027R1", "minor": "2",
                 "build": "777", "generated": "2027-01-02"},
        "objects": {"addrect": {"command": "addrect", "category": "structure", "type": "Rectangle",
                                "properties": ["name", "x span"], "defaults": {"x span": 1e-6}}},
        "materials": ["Si (Silicon) - Palik"],
    }

    def render(self, data):
        with tempfile.TemporaryDirectory() as tmp:
            properties, materials = Path(tmp) / "p.md", Path(tmp) / "m.md"
            lum_introspect.write_markdown(data, properties)
            lum_introspect.write_materials(data["materials"], materials, data["meta"])
            return read(properties), read(materials)

    def test_header_carries_version_release_and_build(self):
        for text in self.render(self.DATA):
            self.assertIn("Generated on 2027-01-02 from `FDTD` version `9.1.777` "
                          "(2027R1.2 build 777).", text)
            self.assertIn("regenerate with `python scripts/lum_introspect.py`", text)

    def test_header_without_a_version_file_omits_the_release(self):
        meta = {key: value for key, value in self.DATA["meta"].items()
                if key not in ("release", "minor", "build")}
        properties, _ = self.render(dict(self.DATA, meta=meta))
        self.assertIn("Generated on 2027-01-02 from `FDTD` version `9.1.777`.", properties)

    def test_properties_and_materials_are_listed(self):
        properties, materials = self.render(self.DATA)
        self.assertIn("### `addrect` - type `Rectangle` (2 properties)", properties)
        self.assertIn("x span", properties)
        self.assertIn("1 materials.", materials)
        self.assertIn("Si (Silicon) - Palik", materials)


if __name__ == "__main__":
    unittest.main()
