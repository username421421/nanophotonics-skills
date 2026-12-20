"""Every Python file of the repository runs on Python 3.11, the oldest version the README names.

Python 3.12 accepts f-strings that 3.11 rejects (PEP 701): text inside the braces
that holds the quote of an enclosing f-string, a backslash or a comment, or a
replacement field that spans lines inside a single-quoted f-string. The check that
counts is compiling with Python 3.11 itself: under 3.11 these tests do that
directly, and under a newer Python they use an installed 3.11 when one is found
(`python3.11` or `py -3.11`). The token scan below is a quick first check that
needs no second interpreter.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import sys
import tokenize
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

COMPILE_ALL = (
    "import sys\n"
    "for path in sys.argv[1:]:\n"
    "    try:\n"
    "        compile(open(path, 'rb').read(), path, 'exec')\n"
    "    except SyntaxError as exc:\n"
    "        print(f'{path}:{exc.lineno}: {exc.msg}')\n"
)


def python_files() -> list[Path]:
    """The repository's own Python files; bundled upstream copies under doc/ are not checked."""
    return [
        path
        for path in sorted(ROOT.rglob("*.py"))
        if not {".git", "doc", "__pycache__"} & set(path.relative_to(ROOT).parts)
    ]


def python_3_11() -> list[str] | None:
    """A command that starts Python 3.11 on this machine, or None."""
    for command in (["python3.11"], ["py", "-3.11"]):
        executable = shutil.which(command[0])
        if executable is None:
            continue
        try:
            done = subprocess.run([executable, *command[1:], "-c", "import sys; print(sys.version_info[:2])"],
                                  capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            continue
        if done.returncode == 0 and done.stdout.strip() == "(3, 11)":
            return [executable, *command[1:]]
    return None


def delimiter(token_text: str) -> str:
    """The opening quote of a string or f-string token: ', ", ''' or \"\"\"."""
    body = token_text.lstrip("rRbBuUfF")
    return body[:3] if body[:3] in ("'''", '"""') else body[:1]


def newer_f_string_forms(source: bytes) -> list[tuple[int, str]]:
    """(line, problem) for each f-string form that Python 3.11 cannot parse."""
    found: list[tuple[int, str]] = []
    open_quotes: list[str] = []  # the delimiter of each f-string being read, outermost first

    def holds_enclosing_quote(text: str, enclosing: list[str]) -> bool:
        # 3.11 reads an f-string as one string literal first, so its delimiter cannot
        # appear anywhere inside it; a lone quote inside a triple-quoted one can.
        return any(quote in text for quote in enclosing)

    for tok in tokenize.tokenize(io.BytesIO(source).readline):
        line = tok.start[0]
        if tok.type == tokenize.FSTRING_START:
            if holds_enclosing_quote(tok.string, open_quotes):
                found.append((line, "a nested f-string uses the quote of an enclosing one"))
            open_quotes.append(delimiter(tok.string))
        elif tok.type == tokenize.FSTRING_END:
            open_quotes.pop()
        elif not open_quotes:
            continue
        elif tok.type == tokenize.STRING:
            if holds_enclosing_quote(tok.string, open_quotes):
                found.append((line, "a string inside the braces holds the quote of the f-string"))
            if "\\" in tok.string:
                found.append((line, "a backslash inside the braces"))
        elif tok.type == tokenize.FSTRING_MIDDLE and len(open_quotes) > 1:
            if holds_enclosing_quote(tok.string, open_quotes[:-1]):
                found.append((line, "a nested f-string holds the quote of an enclosing one"))
            if "\\" in tok.string:
                found.append((line, "a backslash inside the braces"))
        elif tok.type == tokenize.COMMENT:
            found.append((line, "a comment inside the braces"))
        elif tok.type == tokenize.NL and any(len(quote) == 1 for quote in open_quotes):
            found.append((line, "a replacement field that spans lines in a single-quoted f-string"))
    return found


class SourceCompatibilityTests(unittest.TestCase):
    def test_every_file_parses_on_python_3_11(self):
        files = python_files()
        self.assertGreater(len(files), 30)
        for path in files:
            with self.subTest(path=str(path.relative_to(ROOT))):
                source = path.read_bytes()
                if sys.version_info < (3, 12):
                    compile(source, str(path), "exec")  # this interpreter is the check
                else:
                    self.assertEqual(newer_f_string_forms(source), [])

    def test_every_file_compiles_with_an_installed_python_3_11(self):
        if sys.version_info[:2] == (3, 11):
            self.skipTest("this interpreter is 3.11; the test above compiled every file with it")
        command = python_3_11()
        if command is None:
            self.skipTest("no Python 3.11 found (python3.11 or py -3.11)")
        done = subprocess.run([*command, "-I", "-c", COMPILE_ALL, *map(str, python_files())],
                              capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout, "")

    @unittest.skipIf(sys.version_info < (3, 12), "these forms do not even tokenize before Python 3.12")
    def test_the_scan_finds_each_newer_form(self):
        for source, problem in (
            ('x = f"{a.rstrip("/")}"\n', "holds the quote of the f-string"),
            ("x = f\"{'say \"hi\"'}\"\n", "holds the quote of the f-string"),
            ("x = f'{\"\\n\".join(a)}'\n", "a backslash inside the braces"),
            ('x = f"{f"{a}"}"\n', "a nested f-string uses the quote of an enclosing one"),
            ("x = f\"{f'say \"{a}\"'}\"\n", "a nested f-string holds the quote of an enclosing one"),
            ('x = f"{a  # note\n}"\n', "a comment inside the braces"),
            ('x = f"{a +\n b}"\n', "spans lines"),
        ):
            with self.subTest(source=source):
                found = newer_f_string_forms(source.encode("utf-8"))
                self.assertTrue(any(problem in text for _, text in found), found)
        for source in ('x = f"{a[\'k\']}"\n', 'x = f"""{a["k"]}"""\n', 'x = f"a\\n{b:>{w}}"\n',
                       'x = f"""{a +\n b}"""\n', "x = f\"{f'{a}'}\"\n"):
            with self.subTest(source=source):
                self.assertEqual(newer_f_string_forms(source.encode("utf-8")), [])


if __name__ == "__main__":
    unittest.main()
