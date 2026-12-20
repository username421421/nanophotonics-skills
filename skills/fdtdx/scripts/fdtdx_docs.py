#!/usr/bin/env python3
"""Look up FDTDX in the bundled snapshot (``doc/``) or in the installed package."""

from __future__ import annotations

import argparse
import ast
import importlib
import inspect
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

# The helper sits beside this script. Insert its directory explicitly so the lookup
# also works under ``python -I``/``-P``/``PYTHONSAFEPATH``.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _fdtdx_runtime as runtime  # noqa: E402


SKILL_ROOT = Path(__file__).resolve().parents[1]
DOC_ROOT = SKILL_ROOT / "doc"
API_INDEX = DOC_ROOT / "api-index.json"
MANIFEST = DOC_ROOT / "snapshot-manifest.json"
PACKAGE_SOURCE = DOC_ROOT / "package-src"
TEXT_SUFFIXES = {".md", ".rst", ".py", ".toml"}
HEADING_RE = re.compile(r"^(#{1,6})\s*(.*?)\s*#*\s*$")
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})\s*([A-Za-z0-9_+.-]*)?.*$")
#: Snapshot directory of each kind; files directly in ``doc/`` (README, pyproject) count as docs.
KIND_DIRS = {"source": "package-src", "tests": "tests", "examples": "examples", "notebooks": "notebooks", "docs": "sphinx"}
KINDS = tuple(KIND_DIRS)
#: Search order: implementation first, then executable evidence, then prose.
KIND_RANK = {"source": 2, "tests": 3, "examples": 4, "docs": 5, "notebooks": 6}
IDENTIFIER_RE = re.compile(r"[A-Za-z_]\w*")
#: ``null`` is the repr of TreeClass's required-field sentinel in a signature.
NULL_DEFAULT_RE = re.compile(r"=\s*null\b")


@dataclass
class Heading:
    line: int
    level: int
    text: str


@dataclass
class CodeBlock:
    start: int
    end: int
    language: str
    heading_path: str


def fail(message: str) -> "None":
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(1)


def relative(path: Path) -> str:
    return path.relative_to(SKILL_ROOT).as_posix()


def category(path: Path) -> str:
    top = path.relative_to(DOC_ROOT).parts[0]
    return next((kind for kind, folder in KIND_DIRS.items() if folder == top), "docs")


def parse_kinds(value: str) -> tuple[str, ...]:
    """Parse ``all`` or a comma-separated list such as ``source,tests``."""
    requested = [item.strip().lower() for item in value.split(",") if item.strip()]
    if not requested or "all" in requested:
        return ()
    unknown = [item for item in requested if item not in KINDS]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown kind {', '.join(unknown)}; choose from all, {', '.join(KINDS)} (comma-separated)"
        )
    return tuple(dict.fromkeys(requested))


def kinds_label(kinds: tuple[str, ...]) -> str:
    return ",".join(kinds) if kinds else "all"


def iter_text_files(kinds: tuple[str, ...] = ()) -> list[Path]:
    """Text files of the snapshot, optionally limited to some kinds."""
    files = []
    for path in DOC_ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        if kinds and category(path) not in kinds:
            continue
        files.append(path)
    return sorted(files, key=lambda p: relative(p).lower())


def resolve_page(query: str, kinds: tuple[str, ...] = ()) -> Path:
    direct_candidates = [SKILL_ROOT / query, DOC_ROOT / query]
    for direct in direct_candidates:
        if direct.exists() and direct.is_file():
            return direct.resolve()
    lowered = query.replace("\\", "/").lower()
    name = Path(query).name.lower()
    stem = Path(query).stem.lower()
    matches = []
    for path in iter_text_files(kinds):
        rel = relative(path).lower()
        if rel == lowered or rel.endswith("/" + lowered):
            matches.append(path)
        elif path.name.lower() == name or path.stem.lower() in {stem, lowered}:
            matches.append(path)
    unique = sorted(set(matches), key=lambda p: relative(p).lower())
    if len(unique) == 1:
        return unique[0]
    if not unique:
        fail(f"page not found: {query}")
    options = ", ".join(relative(path) for path in unique[:12])
    fail(f"ambiguous page '{query}'; use a relative path. Matches: {options}")


def read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def normalize_heading(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.rstrip("#").strip()


def markdown_headings(lines: list[str]) -> list[Heading]:
    headings = []
    in_fence = False
    marker = ""
    for index, line in enumerate(lines):
        fence = FENCE_RE.match(line)
        if fence:
            current = fence.group(1)[0]
            if not in_fence:
                in_fence, marker = True, current
            elif current == marker:
                in_fence = False
            continue
        if in_fence:
            continue
        match = HEADING_RE.match(line)
        if match:
            headings.append(Heading(index, len(match.group(1)), normalize_heading(match.group(2))))
    return headings


def rst_headings(lines: list[str]) -> list[Heading]:
    underline_order = {"=": 1, "-": 2, "~": 3, "^": 4, '"': 5}
    found: list[tuple[int, str, str]] = []
    for index in range(len(lines) - 1):
        title = lines[index].strip()
        underline = lines[index + 1].strip()
        if not title or len(underline) < 3 or len(set(underline)) != 1:
            continue
        char = underline[0]
        if char in underline_order:
            found.append((index, title, char))
    seen_chars: list[str] = []
    headings = []
    for line, text, char in found:
        if char not in seen_chars:
            seen_chars.append(char)
        headings.append(Heading(line, seen_chars.index(char) + 1, normalize_heading(text)))
    return headings


def python_headings(path: Path, lines: list[str]) -> list[Heading]:
    try:
        tree = ast.parse("\n".join(lines), filename=str(path))
    except SyntaxError:
        return []
    headings = []
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            prefix = "class" if isinstance(node, ast.ClassDef) else "def"
            headings.append(Heading(node.lineno - 1, 1, f"{prefix} {node.name}"))
            if isinstance(node, ast.ClassDef):
                for member in node.body:
                    if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and not member.name.startswith("_"):
                        headings.append(Heading(member.lineno - 1, 2, f"def {node.name}.{member.name}"))
    return sorted(headings, key=lambda h: h.line)


def headings_for(path: Path, lines: list[str]) -> list[Heading]:
    if path.suffix.lower() == ".md":
        return markdown_headings(lines)
    if path.suffix.lower() == ".rst":
        return rst_headings(lines)
    if path.suffix.lower() == ".py":
        return python_headings(path, lines)
    return []


def section_bounds(headings: list[Heading], selected: Heading, count: int) -> tuple[int, int]:
    end = count
    for heading in headings:
        if heading.line > selected.line and heading.level <= selected.level:
            end = heading.line
            break
    return selected.line, end


def bare_symbol(text: str) -> str:
    """``class Foo`` and ``def Foo.bar`` headings answer to ``Foo`` and ``Foo.bar``."""
    for prefix in ("class ", "def "):
        if text.startswith(prefix):
            return text[len(prefix):]
    return text


def match_heading(headings: list[Heading], query: str, occurrence: int = 0) -> Heading:
    needle = normalize_heading(query).lower()
    exact = [h for h in headings if h.text.lower() == needle]
    symbol = [h for h in headings if bare_symbol(h.text).lower() == needle]
    matches = exact or symbol or [h for h in headings if needle in h.text.lower()]
    if not matches:
        fail(f"section not found: {query}")
    if occurrence:
        if not 1 <= occurrence <= len(matches):
            fail(f"--occurrence {occurrence} is out of range; '{query}' has {len(matches)} match(es)")
        return matches[occurrence - 1]
    if len(matches) == 1:
        return matches[0]
    listing = "; ".join(f"{index}) line {h.line + 1}: {h.text}" for index, h in enumerate(matches[:12], start=1))
    more = f" (+{len(matches) - 12} more)" if len(matches) > 12 else ""
    fail(f"ambiguous section '{query}'; use the exact title or --occurrence N. Matches: {listing}{more}")


def heading_path(headings: list[Heading], line: int) -> str:
    stack: list[Heading] = []
    for heading in headings:
        if heading.line > line:
            break
        while stack and stack[-1].level >= heading.level:
            stack.pop()
        stack.append(heading)
    return " > ".join(item.text for item in stack)


def code_blocks(path: Path, lines: list[str], title: str = "", language: str = "", occurrence: int = 0) -> list[CodeBlock]:
    if path.suffix.lower() != ".md":
        return []
    headings = markdown_headings(lines)
    scope_start, scope_end = 0, len(lines)
    if title:
        selected = match_heading(headings, title, occurrence)
        scope_start, scope_end = section_bounds(headings, selected, len(lines))
    blocks = []
    index = 0
    while index < len(lines):
        match = FENCE_RE.match(lines[index])
        if not match:
            index += 1
            continue
        marker = match.group(1)
        lang = (match.group(2) or "").lower()
        start = index
        index += 1
        while index < len(lines) and not lines[index].lstrip().startswith(marker[0] * len(marker)):
            index += 1
        end = min(index + 1, len(lines))
        if scope_start <= start < scope_end and (not language or lang in {language.lower(), "py" if language == "python" else language.lower()}):
            blocks.append(CodeBlock(start, end, lang, heading_path(headings, start)))
        index = end
    return blocks


def load_api() -> dict:
    if not API_INDEX.exists():
        fail(f"API index missing: {API_INDEX}; rebuild the snapshot with scripts/refresh_snapshot.py")
    return json.loads(API_INDEX.read_text(encoding="utf-8"))


def entry_members(data: dict, entry: dict) -> list[dict[str, Any]]:
    """Members of a class entry, each joined with its record in the shared ``members`` table."""
    table = data.get("members", {})
    return [dict(table.get(item.get("ref", ""), {}), name=item["name"]) for item in entry.get("members", [])]


def print_limited(lines: Iterable[str], limit: int, more: str = "") -> bool:
    """Print at most ``limit`` lines and say so when output was cut. Returns True if cut."""
    items = list(lines)
    if limit <= 0 or len(items) <= limit:
        for line in items:
            print(line)
        return False
    for line in items[:limit]:
        print(line)
    print(f"... truncated at {limit} of {len(items)} lines; {more or 'raise the limit or pass 0 for all'}")
    return True


def command_list(kinds: tuple[str, ...], limit: int) -> None:
    print_limited(
        (f"{category(path):9} {relative(path)}" for path in iter_text_files(kinds)),
        limit,
        "rerun with --limit 0 or narrow --kind",
    )


def symbol_terms(pattern: str, literal: bool) -> list[str]:
    """Identifiers named by a search pattern, used to recognise their definitions."""
    terms: list[str] = []
    for item in ([pattern] if literal else pattern.split("|")):
        item = item.strip()
        for suffix in ("\\(", "("):
            item = item.removesuffix(suffix)
        item = item.replace("\\.", ".").removeprefix("fdtdx.").rsplit(".", 1)[-1]
        if IDENTIFIER_RE.fullmatch(item) and item not in terms:
            terms.append(item)
    return terms


def definition_regex(terms: list[str]) -> re.Pattern[str] | None:
    if not terms:
        return None
    names = "|".join(re.escape(term) for term in terms)
    return re.compile(rf"^\s*(?:(?:async\s+)?def|class)\s+(?:{names})\b|^(?:{names})\s*(?::[^=]+)?=(?!=)")


def command_search(
    pattern: str,
    kinds: tuple[str, ...],
    case_sensitive: bool,
    literal: bool,
    max_results: int,
    sort: str = "relevance",
) -> None:
    raw_pattern = pattern
    if literal:
        pattern = re.escape(pattern)
    try:
        regex = re.compile(pattern, 0 if case_sensitive else re.IGNORECASE)
    except re.error as exc:
        fail(f"invalid regex: {exc}")
    definitions = definition_regex(symbol_terms(raw_pattern, literal))
    hits: list[tuple[int, str, int, str]] = []
    counts: dict[str, int] = {}
    for path in iter_text_files(kinds):
        kind = category(path)
        rel = relative(path)
        for line_number, line in enumerate(read_lines(path), start=1):
            if not regex.search(line):
                continue
            rank = KIND_RANK[kind]
            if definitions is not None and path.suffix == ".py" and definitions.search(line):
                rank = 0 if kind == "source" else 1
            hits.append((rank, rel, line_number, line))
            counts[kind] = counts.get(kind, 0) + 1
    if not hits:
        print(f"no matches for {raw_pattern!r} in kind={kinds_label(kinds)}")
        return
    if sort == "relevance":
        hits.sort(key=lambda hit: (hit[0], hit[1].lower(), hit[2]))
    shown = hits if max_results <= 0 else hits[:max_results]
    for _, rel, line_number, line in shown:
        print(f"{rel}:{line_number}: {line}")
    if len(shown) < len(hits):
        summary = ", ".join(f"{kind} {counts[kind]}" for kind in sorted(counts, key=KIND_RANK.get))
        order = "definitions and source first" if sort == "relevance" else "path order"
        print(
            f"... showing {len(shown)} of {len(hits)} matches ({summary}; {order}); "
            "narrow with --kind source,tests or rerun with --max-results 0"
        )


def command_toc(page: str, kinds: tuple[str, ...], limit: int) -> None:
    path = resolve_page(page, kinds)
    headings = headings_for(path, read_lines(path))
    print(f"# {relative(path)}")
    print_limited(
        (f"{heading.line + 1:6}  {'  ' * (heading.level - 1)}{heading.text}" for heading in headings),
        limit,
        "rerun with --limit 0",
    )


def command_section(page: str, title: str, kinds: tuple[str, ...], max_lines: int, occurrence: int, offset: int) -> None:
    path = resolve_page(page, kinds)
    lines = read_lines(path)
    headings = headings_for(path, lines)
    selected = match_heading(headings, title, occurrence)
    start, end = section_bounds(headings, selected, len(lines))
    body = lines[start:end]
    offset = max(0, offset)
    if offset >= len(body) > 0:
        fail(f"--offset {offset} is past the end of the section ({len(body)} lines)")
    remaining = body[offset:]
    if max_lines > 0 and len(remaining) > max_lines:
        for line in remaining[:max_lines]:
            print(line)
        print(
            f"... truncated at line {offset + max_lines} of {len(body)} in this section; "
            f"continue with --offset {offset + max_lines} or rerun with --max-lines 0"
        )
    else:
        for line in remaining:
            print(line)


def command_snippets(page: str, title: str, language: str, max_results: int, compose: bool, occurrence: int) -> None:
    path = resolve_page(page)
    lines = read_lines(path)
    blocks = code_blocks(path, lines, title, language, occurrence)
    if not blocks:
        fail(f"no matching fenced code blocks in {relative(path)}")
    total = len(blocks)
    if max_results > 0:
        blocks = blocks[:max_results]
    if compose:
        for index, block in enumerate(blocks):
            if index:
                print()
            print("\n".join(lines[block.start + 1 : block.end - 1]))
    else:
        for index, block in enumerate(blocks, start=1):
            print(f"{index:3}: lines {block.start + 2}-{block.end - 1} | lang={block.language or 'text'} | {block.heading_path}")
    if len(blocks) < total:
        # Keep the notice out of composed code on stdout.
        print(f"... showing {len(blocks)} of {total} code blocks; rerun with --max-results 0", file=sys.stderr if compose else sys.stdout)


def print_fields(fields: list[dict[str, Any]], owner: str, docs: dict[str, str] | None, max_doc_lines: int) -> None:
    if not fields:
        return
    print("\nfields (constructor keywords unless marked; one per line):")
    for line in runtime.format_field_rows(fields, owner=owner, docs=docs, max_doc_lines=max_doc_lines):
        print(line)


def command_installed_api(query: str, member: str, max_doc_lines: int, field_docs: bool = False) -> None:
    """Inspect exact attributes without constructing simulation objects."""
    try:
        module = importlib.import_module("fdtdx")
    except Exception as exc:
        fail(f"Installed FDTDX import failed under {sys.executable}: {type(exc).__name__}: {exc}. No snapshot fallback.")
    metadata = {"source": "installed", "python": sys.executable}
    metadata.update(runtime.runtime_provenance(module))
    print(json.dumps(metadata, ensure_ascii=False))
    print("note: verify module_path is the project's FDTDX; a shadowing or editable module can differ from distribution metadata")
    name = query.removeprefix("fdtdx.")
    parts = name.split(".") + (member.split(".") if member else [])
    if not all(part.isidentifier() and not part.startswith("_") for part in parts):
        fail("Installed lookup requires an exact public symbol/member path, not a search expression.")
    symbol: Any = module
    owner: Any = None
    try:
        for part in parts:
            owner, symbol = symbol, getattr(symbol, part)
    except AttributeError:
        fail(f"Installed symbol not found: fdtdx.{'.'.join(parts)}. No snapshot fallback.")
    qualified = f"fdtdx.{'.'.join(parts)}"
    kind = ""
    target = symbol
    if inspect.isclass(symbol):
        kind = "class"
    elif inspect.isclass(owner):
        try:
            raw = inspect.getattr_static(owner, parts[-1])
        except AttributeError:
            raw = symbol
        if isinstance(raw, property):
            kind, target = "property", raw.fget
        elif isinstance(raw, classmethod):
            kind = "class-method"
        elif isinstance(raw, staticmethod):
            kind = "static-method"
    signature = runtime.signature_text(target) if target is not None else ""
    if not signature and not callable(target):
        signature = f" = {type(symbol).__module__}.{type(symbol).__qualname__} value"
        kind = kind or "value"
    elif not signature:
        signature = " [signature unavailable; inspect installed source]"
    print(f"{qualified}{signature}" + (f" [{kind}]" if kind else ""))
    if NULL_DEFAULT_RE.search(signature):
        print("note: `null` is TreeClass's required-field sentinel, not a usable default")
    try:
        source = inspect.getsourcefile(target)
        line = inspect.getsourcelines(target)[1]
        print(f"source: {source}:{line}")
    except (OSError, TypeError):
        print("source: unavailable; inspect module_path")
    print_limited(
        (inspect.getdoc(target) or "").splitlines(),
        max_doc_lines,
        "raise --max-doc-lines or pass 0 for the full docstring",
    )
    if inspect.isclass(symbol):
        fields = runtime.class_fields(symbol)
        docs = runtime.field_comments(symbol) if field_docs else None
        print_fields(fields, f"{symbol.__module__}.{symbol.__qualname__}", docs, max_doc_lines)
        if fields and not field_docs:
            print("note: add --field-docs for the source comment of each field (options and constraints)")
        members = runtime.public_member_names(symbol)
        field_names = {row["name"] for row in fields}
        members = [item for item in members if item not in field_names]
        if members:
            print("members: " + ", ".join(members))


def snapshot_module_file(defined_in: str) -> tuple[Path, str] | None:
    """Split ``package.module.Class`` into the snapshot source file and class qualname."""
    parts = defined_in.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        base = PACKAGE_SOURCE.joinpath(*parts[:cut])
        for candidate in (base.with_suffix(".py"), base / "__init__.py"):
            if candidate.is_file():
                return candidate, ".".join(parts[cut:])
    return None


def snapshot_field_docs(fields: list[dict[str, Any]]) -> dict[str, str]:
    """Read ``#:`` field comments from the bundled source for each defining class."""
    docs: dict[str, str] = {}
    cache: dict[str, dict[str, str]] = {}
    for row in fields:
        defined_in = row.get("defined_in", "")
        if defined_in not in cache:
            cache[defined_in] = {}
            located = snapshot_module_file(defined_in)
            if located is not None:
                path, qualname = located
                lines = read_lines(path)
                try:
                    body: list[ast.stmt] = ast.parse("\n".join(lines), filename=str(path)).body
                except SyntaxError:
                    body = []
                node: ast.ClassDef | None = None
                for name in qualname.split("."):
                    node = next((item for item in body if isinstance(item, ast.ClassDef) and item.name == name), None)
                    if node is None:
                        break
                    body = node.body
                if node is not None:
                    cache[defined_in] = runtime.comments_from_class_source(lines[node.lineno - 1 : node.end_lineno])
        if row["name"] in cache[defined_in]:
            docs[row["name"]] = cache[defined_in][row["name"]]
    return docs


def usable_snapshot_default(value: str) -> str:
    """Hide defaults that are only the ``repr`` of a field descriptor object."""
    return "" if not value or "code_build.Field" in value or value.startswith("<") else value


def command_api(query: str, member: str, max_results: int, max_doc_lines: int, field_docs: bool = False) -> None:
    data = load_api()
    print(json.dumps({"source": "snapshot", "api_index": relative(API_INDEX),
                      "metadata": data.get("metadata", {})}, ensure_ascii=False))
    needle = query.lower().removeprefix("fdtdx.")
    entries = data["entries"]
    exact = [entry for entry in entries if entry["name"].lower() == needle]
    matches = exact or [
        entry
        for entry in entries
        if needle in entry["name"].lower()
        or needle in entry.get("doc", "").lower()
        or any(needle in item["name"].lower() for item in entry.get("members", []))  # names only
    ]
    total = len(matches)
    if max_results > 0:
        matches = matches[:max_results]
    if not matches:
        fail(f"API symbol not found: {query}")
    for entry_index, entry in enumerate(matches):
        if entry_index:
            print("\n" + "-" * 80)
        print(f"{entry['qualified_name']}{entry.get('signature', '')} [{entry['kind']}]")
        if NULL_DEFAULT_RE.search(entry.get("signature", "")):
            print("note: `null` is TreeClass's required-field sentinel, not a usable default")
        if entry.get("source"):
            line = f":{entry['line']}" if entry.get("line") else ""
            print(f"source: {relative(PACKAGE_SOURCE)}/{entry['source']}{line}")
        selected_members = entry_members(data, entry)
        if member:
            selected_members = [item for item in selected_members if member.lower() in item["name"].lower()]
            if not selected_members:
                fail(f"member '{member}' not found on {entry['name']}")
        if member:
            for item in selected_members:
                print(f"\n{entry['name']}.{item['name']}{item.get('signature', '')} [{item.get('kind', 'member')}]")
                if item.get("source"):
                    line = f":{item['line']}" if item.get("line") else ""
                    print(f"source: {relative(PACKAGE_SOURCE)}/{item['source']}{line}")
                print_limited(item.get("doc", "").splitlines(), max_doc_lines, "raise --max-doc-lines or pass 0")
        else:
            print_limited(entry.get("doc", "").splitlines(), max_doc_lines, "raise --max-doc-lines or pass 0")
            fields = [
                dict(
                    field,
                    default=runtime.REQUIRED if field.get("required") else usable_snapshot_default(field.get("default", "")),
                )
                for field in entry.get("fields", [])
            ]
            docs = snapshot_field_docs(fields) if field_docs and fields else None
            owner = f"{entry.get('module', '')}.{entry.get('qualname', entry['name'])}"
            print_fields(fields, owner, docs, max_doc_lines)
            if selected_members:
                print("members: " + ", ".join(item["name"] for item in selected_members))
    if len(matches) < total:
        print(f"\n... showing {len(matches)} of {total} matching symbols; use the exact name or rerun with --max-results 0")


def command_examples(limit: int) -> None:
    rows = []
    for path in iter_text_files(("examples", "notebooks")):
        lines = read_lines(path)
        headings = headings_for(path, lines)
        title = headings[0].text if headings else ""
        blocks = code_blocks(path, lines) if path.suffix == ".md" else []
        rows.append(f"{relative(path)} | {title} | snippets={len(blocks)}")
    print_limited(rows, limit, "rerun with --limit 0")


def command_manifest() -> None:
    """What the snapshot holds: upstream commits, the API index and text files per kind."""
    try:
        snapshot = json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        snapshot = {"note": f"{relative(MANIFEST)} is missing or unreadable; rebuild with scripts/refresh_snapshot.py"}
    counts: dict[str, int] = {}
    for path in iter_text_files():
        counts[category(path)] = counts.get(category(path), 0) + 1
    print(json.dumps({"snapshot": snapshot, "api_index": load_api()["metadata"], "text_files": counts}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    kind_help = f"all (default) or a comma-separated subset of: {', '.join(KINDS)}"

    def add_kind(cmd: argparse.ArgumentParser) -> None:
        cmd.add_argument("--kind", type=parse_kinds, default=(), metavar="KINDS", help=kind_help)

    cmd = sub.add_parser("list", help="List the snapshot's text files.")
    add_kind(cmd)
    cmd.add_argument("--limit", type=int, default=0)

    cmd = sub.add_parser(
        "search",
        help="Regex-search the snapshot; definitions and source rank first. Use --literal for plain text.",
    )
    cmd.add_argument("pattern")
    add_kind(cmd)
    cmd.add_argument("--case-sensitive", action="store_true")
    cmd.add_argument("--literal", action="store_true", help="Treat the pattern as literal text instead of a regular expression.")
    cmd.add_argument("--max-results", type=int, default=80, help="0 prints every match.")
    cmd.add_argument("--sort", choices=("relevance", "path"), default="relevance",
                     help="relevance: symbol definitions, then source, tests, examples, docs, notebooks; path: file order")

    cmd = sub.add_parser("toc", help="Show headings or Python symbols in one file.")
    cmd.add_argument("page")
    add_kind(cmd)
    cmd.add_argument("--limit", type=int, default=100)

    cmd = sub.add_parser("section", help="Print one Markdown/RST/Python section.")
    cmd.add_argument("page")
    cmd.add_argument("title", help="Heading text, or a class/function name for Python files.")
    add_kind(cmd)
    cmd.add_argument("--max-lines", type=int, default=250, help="0 prints the whole section.")
    cmd.add_argument("--offset", type=int, default=0, help="Skip this many lines of the section (continue a truncated read).")
    cmd.add_argument("--occurrence", type=int, default=0, help="Pick the Nth match when the title is ambiguous.")

    for name, help_text in (("snippets", "List code blocks in a Markdown page."), ("compose", "Print matching code blocks.")):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("page")
        cmd.add_argument("--title", default="")
        cmd.add_argument("--lang", default="python")
        cmd.add_argument("--max-results", type=int, default=0)
        cmd.add_argument("--occurrence", type=int, default=0, help="Pick the Nth match when --title is ambiguous.")

    cmd = sub.add_parser("api", help="Show one public symbol from the snapshot index or from the installed package.")
    cmd.add_argument("query")
    cmd.add_argument("--source", choices=("snapshot", "installed"), default="snapshot",
                     help="snapshot reads bundled JSON (default); installed imports this interpreter's fdtdx")
    cmd.add_argument("--member", default="")
    cmd.add_argument("--max-results", type=int, default=12)
    cmd.add_argument("--max-doc-lines", type=int, default=80)
    cmd.add_argument("--field-docs", action="store_true",
                     help="Print the source comment of each class field (allowed options, constraints).")

    cmd = sub.add_parser("examples", help="List the example scripts and tutorial notebooks.")
    cmd.add_argument("--limit", type=int, default=100)
    sub.add_parser("manifest", help="Show the snapshot's upstream commits, API-index metadata and file counts.")
    return parser


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args()
    if args.command == "list":
        command_list(args.kind, args.limit)
    elif args.command == "search":
        command_search(args.pattern, args.kind, args.case_sensitive, args.literal, args.max_results, args.sort)
    elif args.command == "toc":
        command_toc(args.page, args.kind, args.limit)
    elif args.command == "section":
        command_section(args.page, args.title, args.kind, args.max_lines, args.occurrence, args.offset)
    elif args.command in {"snippets", "compose"}:
        command_snippets(args.page, args.title, args.lang, args.max_results, args.command == "compose", args.occurrence)
    elif args.command == "api":
        if args.source == "installed":
            command_installed_api(args.query, args.member, args.max_doc_lines, args.field_docs)
        else:
            command_api(args.query, args.member, args.max_results, args.max_doc_lines, args.field_docs)
    elif args.command == "examples":
        command_examples(args.limit)
    elif args.command == "manifest":
        command_manifest()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
