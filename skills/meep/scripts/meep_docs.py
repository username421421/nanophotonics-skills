#!/usr/bin/env python3
"""
Query helper for the bundled Meep snapshot: manual pages, tutorials, the
`meep` package sources and the example scripts.

Examples:
  python scripts/meep_docs.py snapshot
  python scripts/meep_docs.py news --since 1.34.0
  python scripts/meep_docs.py list --limit 30
  python scripts/meep_docs.py symbol load_minus_flux_data
  python scripts/meep_docs.py symbol Simulation.run --max-lines 60
  python scripts/meep_docs.py symbol OptimizationProblem --max-lines 80
  python scripts/meep_docs.py symbol stop_when_fields_decayed --source
  python scripts/meep_docs.py search "stop_when_fields_decayed" --max-results 8
  python scripts/meep_docs.py search "tanh_projection" --in code --max-results 8
  python scripts/meep_docs.py code examples/mie_scattering.py --max-lines 80
  python scripts/meep_docs.py toc Python_User_Interface.md --max 40
  python scripts/meep_docs.py section Perfectly_Matched_Layer.md "Planewave Sources Extending into PML"
  python scripts/meep_docs.py section Python_User_Interface.md "Flux Spectra" --max-lines 100
  python scripts/meep_docs.py section Python_User_Interface.md "Flux Spectra" --offset 100 --max-lines 100
  python scripts/meep_docs.py section Python_User_Interface.md "Run and Step Functions" --occurrence 1 --max-lines 100
  python scripts/meep_docs.py examples --max-results 40
  python scripts/meep_docs.py snippets Python_Tutorials/Basics.md --title "Transmittance Spectrum of a Waveguide Bend" --lang py
  python scripts/meep_docs.py snippet Python_Tutorials/Basics.md 1 --title "Transmittance Spectrum of a Waveguide Bend" --lang py
  python scripts/meep_docs.py snippet Python_Tutorials/Basics.md --title "Transmittance Spectrum of a Waveguide Bend" --lang py --pick longest
  python scripts/meep_docs.py compose Python_Tutorials/Basics.md --title "A Straight Waveguide" --lang py
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path


DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "doc"
PAGES_DIR = "docs"      # manual pages and tutorials; page arguments are relative to it
CODE_DIR = "python"     # package sources and example scripts; shown relative to the snapshot root
EXAMPLES_PREFIX = "python/examples/"
MANIFEST = "snapshot-manifest.json"
NEWS = "NEWS.md"
RELEASE_RE = re.compile(r"^##\s+Meep\s+v?(\d+(?:\.\d+)*)\s*$")
DESCRIBE_RE = re.compile(r"^(?P<tag>.+)-(?P<ahead>\d+)-g[0-9a-f]+$")
SIGNATURE_WIDTH = 240
IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)|<img\b", re.IGNORECASE)
HEADING_RE = re.compile(r"^(#{1,6})\s*(.*?)\s*#*\s*$")
SETEXT_RE = re.compile(r"^(=+|-+)\s*$")
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})\s*([A-Za-z0-9_+.\-]*)?.*$")
ANCHOR_RE = re.compile(r'^\s*<a id="([^"]+)"></a>\s*$')
HTML_WRAPPER_RE = re.compile(r"^\s*(</?div[^>]*>|<a id=\"[^\"]+\"></a>)\s*$")
IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")
BASE_SCRIPT_CMD = "python scripts/meep_docs.py"
SCRIPT_CMD = BASE_SCRIPT_CMD  # set again by every main() call
# Always UTF-8: a console code page other than UTF-8 would turn symbols such as omega or pi into "?".
STDOUT_ENCODING = "utf-8"
STDERR_ENCODING = "utf-8"


@dataclass
class Heading:
    line_index: int
    level: int
    text: str
    span_lines: int


@dataclass
class Anchor:
    page: Path
    name: str
    line_index: int
    end_index: int


@dataclass
class SourceDef:
    path: Path
    name: str        # "function" or "Class.method"
    kind: str        # "def" or "class"
    start: int       # first line, 0-based, decorators included
    end: int         # one past the last line
    head_end: int    # for a class: one past its docstring
    signature: str


@dataclass
class CodeBlock:
    start_line_index: int
    end_line_index: int
    lang: str
    closed: bool


@dataclass
class ParsedDoc:
    headings: list[Heading]
    code_blocks: list[CodeBlock]


def die(msg: str) -> "None":
    sys.stderr.buffer.write(f"error: {msg}\n".encode(STDERR_ENCODING, errors="replace"))
    raise SystemExit(1)


def write_out(text: str) -> None:
    sys.stdout.buffer.write(f"{text}\n".encode(STDOUT_ENCODING, errors="replace"))


def write_err(text: str) -> None:
    sys.stderr.buffer.write(f"{text}\n".encode(STDERR_ENCODING, errors="replace"))


def quote_arg(text: str) -> str:
    return '"' + text.replace('"', '\\"') + '"'


def take_window(lines: list[str], offset: int, max_lines: int) -> tuple[list[str], int]:
    """Return the requested window and the number of lines left after it."""
    if offset < 0:
        die("--offset must be zero or positive")
    if offset and offset >= len(lines):
        die(f"--offset {offset} is past the end ({len(lines)} lines)")
    end = len(lines) if max_lines <= 0 else min(len(lines), offset + max_lines)
    return lines[offset:end], len(lines) - end


def truncation_notice(
    shown: int,
    offset: int,
    total: int,
    unit: str,
    continue_cmd: str,
    pending: list[str] | None = None,
) -> list[str]:
    """Lines telling the reader what was cut and how to get the rest."""
    first = offset + 1
    last = offset + shown
    out = [
        f"... truncated: {unit} {first}-{last} of {total} shown; {total - last} not shown.",
        f"... continue: {continue_cmd}",
    ]
    if pending:
        head = ", ".join(pending[:12])
        more = f" (+{len(pending) - 12} more)" if len(pending) > 12 else ""
        out.append(f"... API symbols not shown yet: {head}{more}")
    return out


def iter_pages(root: Path) -> list[Path]:
    return sorted(
        root.rglob("*.md"),
        key=lambda p: p.relative_to(root).as_posix().lower(),
    )


def relpath(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def normalize_heading(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^#+\s*", "", text)
    text = re.sub(r"\s*#+\s*$", "", text)
    return re.sub(r"\s+", " ", text).strip()


def read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def parse_markdown(lines: list[str]) -> ParsedDoc:
    headings: list[Heading] = []
    code_blocks: list[CodeBlock] = []

    in_code = False
    fence_char = ""
    fence_len = 0
    fence_start = -1
    fence_lang = ""
    i = 0
    while i < len(lines):
        line = lines[i]

        if in_code:
            stripped = line.lstrip()
            if stripped.startswith(fence_char * fence_len):
                code_blocks.append(
                    CodeBlock(
                        start_line_index=fence_start,
                        end_line_index=i + 1,
                        lang=fence_lang,
                        closed=True,
                    )
                )
                in_code = False
            i += 1
            continue

        m_fence = FENCE_RE.match(line)
        if m_fence:
            marker = m_fence.group(1)
            fence_char = marker[0]
            fence_len = len(marker)
            fence_start = i
            fence_lang = (m_fence.group(2) or "").strip().lower()
            in_code = True
            i += 1
            continue

        m = HEADING_RE.match(line)
        if m:
            level = len(m.group(1))
            text = normalize_heading(m.group(2))
            if text:
                headings.append(Heading(i, level, text, 1))
            i += 1
            continue

        if i + 1 < len(lines):
            nxt = lines[i + 1]
            m2 = SETEXT_RE.match(nxt)
            if m2 and line.strip():
                level = 1 if nxt.strip().startswith("=") else 2
                text = normalize_heading(line)
                if text:
                    headings.append(Heading(i, level, text, 2))
                i += 2
                continue

        i += 1

    if in_code:
        code_blocks.append(
            CodeBlock(
                start_line_index=fence_start,
                end_line_index=len(lines),
                lang=fence_lang,
                closed=False,
            )
        )

    return ParsedDoc(headings=headings, code_blocks=code_blocks)


def resolve_page(root: Path, page: str) -> Path:
    direct = (root / page).resolve()
    if direct.exists() and direct.is_file():
        return direct

    page_obj = Path(page)
    page_name = page_obj.name
    page_stem = page_obj.stem
    page_name_md = page_name if page_name.lower().endswith(".md") else f"{page_name}.md"

    candidates: list[Path] = []
    for p in iter_pages(root):
        rel = relpath(p, root).lower()
        if rel == page.lower() or rel == page_name_md.lower():
            candidates.append(p)
            continue
        if p.name.lower() == page_name.lower() or p.name.lower() == page_name_md.lower():
            candidates.append(p)
            continue
        if p.stem.lower() == page_stem.lower():
            candidates.append(p)

    unique = sorted(set(candidates))
    if len(unique) == 1:
        return unique[0]
    if not unique:
        die(f"page not found: {page}")

    opts = ", ".join(relpath(p, root) for p in unique[:8])
    tail = " ..." if len(unique) > 8 else ""
    die(f"ambiguous page '{page}'. Use full relative path. Matches: {opts}{tail}")


def iter_code(snapshot: Path) -> list[Path]:
    base = snapshot / CODE_DIR
    if not base.is_dir():
        return []
    return sorted(base.rglob("*.py"), key=lambda p: p.relative_to(snapshot).as_posix().lower())


def resolve_code(snapshot: Path, name: str) -> Path:
    files = iter_code(snapshot)
    if not files:
        die(f"no bundled Python files under {snapshot / CODE_DIR}")
    wanted = name.replace("\\", "/").strip("/").lower()
    rels = [(relpath(p, snapshot), p) for p in files]
    for test in (
        lambda rel, p: rel.lower() in (wanted, f"{CODE_DIR}/{wanted}"),
        lambda rel, p: rel.lower().endswith("/" + wanted),
        lambda rel, p: p.stem.lower() == wanted,
    ):
        hits = [p for rel, p in rels if test(rel, p)]
        if len(hits) == 1:
            return hits[0]
        if hits:
            opts = ", ".join(relpath(p, snapshot) for p in hits[:8])
            die(f"ambiguous file '{name}'. Use a longer path. Matches: {opts}{' ...' if len(hits) > 8 else ''}")
    die(f"bundled Python file not found: {name}. List them with: {SCRIPT_CMD} list --code")


def collect_source_defs(snapshot: Path) -> list[SourceDef]:
    """Functions, classes and methods defined in the bundled `meep` package sources."""
    defs: list[SourceDef] = []
    for path in iter_code(snapshot):
        if relpath(path, snapshot).startswith(EXAMPLES_PREFIX):
            continue  # scripts, not API
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue  # written for a newer Python than the one running this tool

        def add(node: ast.AST, name: str) -> None:
            first = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
            if isinstance(node, ast.ClassDef):
                body = node.body[0]
                is_doc = isinstance(body, ast.Expr) and isinstance(getattr(body, "value", None), ast.Constant)
                head_end = body.end_lineno if is_doc else body.lineno - 1
                bases = ", ".join(ast.unparse(b) for b in node.bases)
                signature = f"class {node.name}({bases})" if bases else f"class {node.name}"
                defs.append(SourceDef(path, name, "class", first, node.end_lineno, head_end, signature))
            else:
                signature = f"def {node.name}({ast.unparse(node.args)})"
                defs.append(SourceDef(path, name, "def", first, node.end_lineno, node.end_lineno, signature))

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                add(node, node.name)
            elif isinstance(node, ast.ClassDef):
                add(node, node.name)
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        add(child, f"{node.name}.{child.name}")
    return defs


def read_manifest(snapshot: Path) -> dict:
    try:
        info = json.loads((snapshot / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return info if isinstance(info, dict) else {}


def unreleased_note(info: dict) -> str:
    """Say how far the snapshot is past the newest release tag, when the manifest tells."""
    m = DESCRIBE_RE.match(str(info.get("describe", "")))
    if not m or int(m.group("ahead")) == 0:
        return ""
    return (
        f"{m.group('ahead')} commits after release {m.group('tag')}: "
        f"those changes are in the pages and sources but not yet in {NEWS}"
    )


def version_key(text: str) -> tuple[int, ...]:
    m = re.search(r"\d+(?:\.\d+)*", text)
    if not m:
        die(f"not a version number: '{text}' (expected something like 1.34.0)")
    return tuple(int(part) for part in m.group(0).split("."))


def command_news(snapshot: Path, since: str, max_lines: int, offset: int) -> int:
    """List the releases in the bundled notes, or print the notes of those after `since`."""
    path = snapshot / NEWS
    if not path.is_file():
        die(f"no {NEWS} in the snapshot root {snapshot}; refresh the snapshot")
    lines = read_lines(path)
    starts = [(i, m.group(1)) for i, line in enumerate(lines) if (m := RELEASE_RE.match(line))]
    if not starts:
        die(f"no '## Meep <version>' headings found in {NEWS}")
    note = unreleased_note(read_manifest(snapshot))

    if not since:
        if note:
            write_out(f"snapshot: {note}")
        shown = starts[:max_lines] if max_lines > 0 else starts
        for i, version in shown:
            date = next((line.strip() for line in lines[i + 1:i + 4] if line.strip()), "")
            write_out(f"{version:10} {date}")
        if len(shown) < len(starts):
            write_out(f"... truncated: {len(shown)} of {len(starts)} releases shown; raise --max-lines (0 = all)")
        write_out(f"... notes for everything after a release: {SCRIPT_CMD} news --since <version>")
        return 0

    floor = version_key(since)
    newer = [(i, version) for i, version in starts if version_key(version) > floor]
    if not newer:
        write_out(f"no release after {since} in the bundled {NEWS} (newest: {starts[0][1]})")
        if note:
            write_out(f"snapshot: {note}")
        return 0
    last = max(i for i, _ in newer)
    following = [i for i, _ in starts if i > last]
    body = lines[min(i for i, _ in newer):following[0] if following else len(lines)]
    while body and not body[-1].strip():
        body.pop()
    if note and not offset:
        write_out(f"snapshot: {note}")
        write_out("")
    out, remaining = take_window(body, offset, max_lines)
    for line in out:
        write_out(line)
    if remaining:
        shown_end = offset + len(out)
        cmd = f"{SCRIPT_CMD} news --since {since} --offset {shown_end} --max-lines {max_lines}"
        write_out("")
        for row in truncation_notice(len(out), offset, len(body), "lines", cmd):
            write_out(row)
    return 0


def command_snapshot(snapshot: Path) -> int:
    pages = iter_pages(snapshot / PAGES_DIR) if (snapshot / PAGES_DIR).is_dir() else []
    code = [relpath(p, snapshot) for p in iter_code(snapshot)]
    examples = sum(1 for rel in code if rel.startswith(EXAMPLES_PREFIX))
    info = read_manifest(snapshot)
    if info.get("commit"):
        name = info.get("describe") or info["commit"][:12]
        write_out(f"snapshot: {info.get('repository', 'upstream')} {info.get('ref', '')} at {name}")
        write_out(f"commit:   {info['commit']} ({info.get('commit_date', 'date not recorded')})")
        if unreleased_note(info):
            write_out(f"ahead:    {unreleased_note(info)}")
    else:
        write_out(f"snapshot: no readable {MANIFEST} in {snapshot}; the upstream commit is unknown")
    write_out(
        f"contents: {len(pages)} pages, {len(code) - examples} package source files, "
        f"{examples} example scripts; figures are not bundled"
    )
    write_out("refresh:  python scripts/refresh_snapshot.py")
    write_out("note:     the installed Meep is the authority; compare mp.__version__ and installed signatures")
    return 0


def command_list(root: Path, limit: int, snapshot: Path | None = None) -> int:
    """List pages, or the bundled Python files when `snapshot` is given."""
    if snapshot is not None:
        names = [relpath(p, snapshot) for p in iter_code(snapshot)]
        unit = "files"
    else:
        names = [relpath(p, root) for p in iter_pages(root)]
        unit = "pages"
    total = len(names)
    if limit > 0:
        names = names[:limit]
    for name in names:
        write_out(name)
    if len(names) < total:
        write_out(f"... truncated: {len(names)} of {total} {unit} shown; rerun with --limit 0")
    return 0


def command_code(snapshot: Path, name: str, max_lines: int, offset: int) -> int:
    target = resolve_code(snapshot, name)
    rel = relpath(target, snapshot)
    lines = read_lines(target)
    write_out(f"file:    {rel} ({len(lines)} lines)")
    write_out("")
    emit_code(lines, "python", False, max_lines, offset, f"{SCRIPT_CMD} code {rel}")
    return 0


def find_anchors(page: Path, lines: list[str], headings: list[Heading]) -> list[Anchor]:
    """Locate `<a id="...">` API anchors and the documentation block after each."""
    starts = [(i, m.group(1)) for i, line in enumerate(lines) if (m := ANCHOR_RE.match(line))]
    heading_lines = [h.line_index for h in headings]
    anchors: list[Anchor] = []
    for pos, (line_index, name) in enumerate(starts):
        end = starts[pos + 1][0] if pos + 1 < len(starts) else len(lines)
        for h_line in heading_lines:
            # A class anchor is followed at once by its own heading; that one stays in the block.
            if h_line > line_index + 3 and h_line < end:
                end = h_line
                break
        anchors.append(Anchor(page=page, name=name, line_index=line_index, end_index=end))
    return anchors


def collect_anchors(root: Path) -> list[Anchor]:
    anchors: list[Anchor] = []
    for page in iter_pages(root):
        lines = read_lines(page)
        if not any("<a id=" in line for line in lines):
            continue
        anchors.extend(find_anchors(page, lines, parse_markdown(lines).headings))
    return anchors


def match_symbols(items: list, name: str, any_case: bool = True) -> list:
    """Exact name first, then a bare member name; with `any_case`, then the same ignoring case.

    Works on page anchors and on source definitions.
    """
    query = name.strip().strip("`")
    if query.endswith("()"):
        query = query[:-2]
    for prefix in ("mp.", "meep.adjoint.", "mpa.", "meep."):
        if query.startswith(prefix):
            query = query[len(prefix):]
    hits = [a for a in items if a.name == query]
    if not hits and "." not in query:
        hits = [a for a in items if a.name.rsplit(".", 1)[-1] == query]
    if any_case and not hits:
        hits = [a for a in items if a.name.lower() == query.lower()]
    if any_case and not hits and "." not in query:
        hits = [a for a in items if a.name.rsplit(".", 1)[-1].lower() == query.lower()]
    return hits


def find_symbol(anchors: list[Anchor], defs: list[SourceDef], name: str) -> tuple[list[Anchor], list[SourceDef]]:
    """Page entries and source definitions for `name`.

    Case is ignored only when nothing is spelled exactly as asked, so `LDOS`
    (the adjoint objective) and `Ldos` (the step function) stay apart.
    """
    hits: list[Anchor] = []
    source_hits: list[SourceDef] = []
    for any_case in (False, True):
        hits = match_symbols(anchors, name, any_case)
        source_hits = match_symbols(defs, name, any_case)
        if hits or source_hits:
            break
    return hits, source_hits


def command_search(
    root: Path,
    pattern: str,
    case_sensitive: bool,
    max_results: int,
    snapshot: Path | None = None,
    scope: str = "pages",
) -> int:
    """Search the pages, the bundled Python files (`scope="code"`), or both (`"all"`)."""
    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        rx = re.compile(pattern, flags)
    except re.error as exc:
        die(f"invalid regex: {exc}")
    snapshot = snapshot if snapshot is not None else root.parent

    if IDENTIFIER_RE.match(pattern.strip()):
        hits, source_hits = find_symbol(collect_anchors(root), collect_source_defs(snapshot), pattern)
        names: list[str] = []
        for item in hits or source_hits:
            if item.name not in names:
                names.append(item.name)
        label = "API symbol" if hits else "source definition"
        for name in names[:5]:
            write_out(f"# {label} {name}: {SCRIPT_CMD} symbol {name}")
        if len(names) > 5:
            write_out(f"# ... {len(names) - 5} more: {SCRIPT_CMD} symbol {pattern.strip()}")

    def matches(files: list[Path], base: Path):
        for path in files:
            rel = relpath(path, base)
            for i, line in enumerate(read_lines(path), start=1):
                if rx.search(line):
                    yield f"{rel}:{i}: {line}"

    found = []
    if scope in ("pages", "all"):
        found.extend(matches(iter_pages(root), root))
    if scope in ("code", "all"):
        found.extend(matches(iter_code(snapshot), snapshot))
    shown = found if max_results <= 0 else found[:max_results]
    for row in shown:
        write_out(row)
    if len(shown) < len(found):
        write_out(
            f"... truncated: {max_results} of {len(found)} matching lines shown; "
            "narrow the pattern or raise --max-results (0 = all)"
        )
    if scope == "pages":
        in_code = sum(1 for _ in matches(iter_code(snapshot), snapshot))
        if in_code:
            write_out(
                f"... {in_code}{' more' if found else ''} matching lines in the bundled Python files: "
                f"{SCRIPT_CMD} search {quote_arg(pattern)} --in code --max-results 8"
            )
    return 0


def command_toc(root: Path, page: str, max_items: int) -> int:
    target = resolve_page(root, page)
    lines = read_lines(target)
    headings = parse_markdown(lines).headings
    total = len(headings)

    counts: dict[str, int] = {}
    for h in headings:
        counts[h.text.lower()] = counts.get(h.text.lower(), 0) + 1
    seen: dict[str, int] = {}

    shown = headings[:max_items] if max_items > 0 else headings
    for h in shown:
        indent = "  " * (h.level - 1)
        key = h.text.lower()
        seen[key] = seen.get(key, 0) + 1
        repeat = f"  [--occurrence {seen[key]} of {counts[key]}]" if counts[key] > 1 else ""
        write_out(f"{h.line_index + 1:5}: {indent}{h.text}{repeat}")
    if len(shown) < total:
        write_out(f"... truncated: {len(shown)} of {total} headings shown; rerun with --max 0")
    return 0


def heading_ancestors(headings: list[Heading], target: Heading) -> list[Heading]:
    stack: list[Heading] = []
    for h in headings:
        if h.line_index > target.line_index:
            break
        while stack and stack[-1].level >= h.level:
            stack.pop()
        stack.append(h)
    return stack


def match_headings(headings: list[Heading], title: str) -> list[Heading]:
    """Match by heading text; `Parent > Child` restricts a repeated heading by its ancestors."""
    if ">" in title:
        parts = [normalize_heading(p).lower() for p in title.split(">") if p.strip()]
        if len(parts) > 1:
            hits = []
            for h in headings:
                if h.text.lower() != parts[-1]:
                    continue
                path = [a.text.lower() for a in heading_ancestors(headings, h)][:-1]
                want = parts[:-1]
                pos = 0
                for item in path:
                    if pos < len(want) and item == want[pos]:
                        pos += 1
                if pos == len(want):
                    hits.append(h)
            if hits:
                return hits

    norm_title = normalize_heading(title).lower()
    exact = [h for h in headings if h.text.lower() == norm_title]
    if exact:
        return exact
    return [h for h in headings if norm_title in h.text.lower()]


def resolve_heading(
    headings: list[Heading],
    title: str,
    occurrence: int,
    page_label: str,
) -> Heading:
    """Pick one heading, or fail with a numbered candidate list for repeated headings."""
    hits = match_headings(headings, title)
    if not hits:
        die(f"section not found: '{title}' in {page_label}")
    if occurrence:
        if occurrence < 1 or occurrence > len(hits):
            die(f"--occurrence {occurrence} is out of range for '{title}' in {page_label} (1..{len(hits)})")
        return hits[occurrence - 1]
    if len(hits) > 1:
        rows = []
        for n, h in enumerate(hits[:12], start=1):
            path = " > ".join(a.text for a in heading_ancestors(headings, h))
            rows.append(f"  --occurrence {n}: line {h.line_index + 1}: {path}")
        tail = f"\n  ... {len(hits) - 12} more" if len(hits) > 12 else ""
        die(
            f"section title is ambiguous: '{title}' matches {len(hits)} headings in {page_label}. "
            "Add --occurrence N:\n" + "\n".join(rows) + tail
        )
    return hits[0]


def section_bounds(headings: list[Heading], section: Heading, line_count: int) -> tuple[int, int]:
    start = section.line_index
    end = line_count
    for nxt in headings:
        if nxt.line_index <= section.line_index:
            continue
        if nxt.level <= section.level:
            end = nxt.line_index
            break
    return start, end


def occurrence_arg(occurrence: int) -> str:
    return f" --occurrence {occurrence}" if occurrence else ""


def command_section(
    root: Path,
    page: str,
    title: str,
    max_lines: int,
    offset: int = 0,
    occurrence: int = 0,
) -> int:
    target = resolve_page(root, page)
    rel = relpath(target, root)
    lines = read_lines(target)
    parsed = parse_markdown(lines)
    headings = parsed.headings
    h = resolve_heading(headings, title, occurrence, rel)
    start, end = section_bounds(headings, h, len(lines))

    body = lines[start:end]
    out, remaining = take_window(body, offset, max_lines)
    for line in out:
        write_out(line)
    if remaining:
        shown_end = offset + len(out)
        pending = []
        # The entry that the cut falls inside is incomplete too, so name it first.
        for line in reversed(out):
            m = ANCHOR_RE.match(line)
            if m:
                pending.append(f"{m.group(1)} (cut mid-entry)")
                break
        if ANCHOR_RE.match(body[shown_end]) and pending:
            pending.pop()
        for line in body[shown_end:]:
            m = ANCHOR_RE.match(line)
            if m and m.group(1) not in pending:
                pending.append(m.group(1))
        cmd = (
            f"{SCRIPT_CMD} section {rel} {quote_arg(title)}{occurrence_arg(occurrence)} "
            f"--offset {shown_end} --max-lines {max_lines}"
        )
        write_out("")
        for note in truncation_notice(len(out), offset, len(body), "section lines", cmd, pending):
            write_out(note)
    if any(IMAGE_RE.search(line) for line in out):
        write_out("... note: figures are not bundled; the image links above do not resolve.")
    return 0


def clean_symbol_block(lines: list[str]) -> list[str]:
    """Drop HTML wrapper lines and collapse blank runs in a generated API block."""
    out: list[str] = []
    for line in lines:
        if HTML_WRAPPER_RE.match(line):
            continue
        if not line.strip() and (not out or not out[-1].strip()):
            continue
        out.append(line.rstrip())
    while out and not out[-1].strip():
        out.pop()
    return out


def print_members(symbol: str, members: list[str]) -> None:
    if not members:
        return
    write_out("")
    write_out(f"members ({len(members)}; look one up with `symbol {symbol}.<member>`):")
    row = ""
    for short in members:
        if row and len(row) + len(short) + 2 > 100:
            write_out("  " + row)
            row = ""
        row = f"{row}, {short}" if row else short
    if row:
        write_out("  " + row)


def member_names(items: list, symbol: str) -> list[str]:
    members: list[str] = []
    for item in items:
        if item.name.startswith(symbol + ".") and not item.name.endswith(".__init__"):
            short = item.name[len(symbol) + 1:]
            if short not in members:
                members.append(short)
    return members


def one_symbol(hits: list, name: str, flag: str = "") -> str:
    """The single qualified name among `hits`, or an error listing the candidates."""
    names: list[str] = []
    for item in hits:
        if item.name not in names:
            names.append(item.name)
    if len(names) > 1:
        rows = "\n".join(f"  {SCRIPT_CMD} symbol {n}{flag}" for n in names[:20])
        tail = f"\n  ... {len(names) - 20} more" if len(names) > 20 else ""
        die(f"API symbol is ambiguous: '{name}' matches {len(names)} symbols. Use one of:\n{rows}{tail}")
    return names[0]


def print_source_symbol(snapshot: Path, defs: list[SourceDef], hits: list[SourceDef], name: str,
                        max_lines: int, offset: int, in_pages: bool) -> int:
    """Print a definition from the bundled package sources: signature, docstring and body."""
    symbol = one_symbol(hits, name, " --source")
    first = next(d for d in hits if d.name == symbol)
    rel = relpath(first.path, snapshot)
    lines = read_lines(first.path)

    body = [line.rstrip() for line in lines[first.start:first.head_end]]
    last_line = first.head_end
    if first.kind == "class":
        # A class is shown as its header and docstring plus the constructor; members are listed.
        init = [d for d in defs if d.name == f"{symbol}.__init__" and d.path == first.path]
        if init:
            body.append("")
            body.extend(line.rstrip() for line in lines[init[0].start:init[0].end])
            last_line = init[0].end

    write_out(f"symbol:  {symbol}")
    where = "bundled upstream source" if in_pages else "bundled upstream source; no API entry in the reference page"
    write_out(f"source:  {rel}:{first.start + 1}-{last_line} ({where})")
    others = [d for d in hits if d.name == symbol and d is not first]
    if others:
        write_out("also at: " + ", ".join(f"{relpath(d.path, snapshot)}:{d.start + 1}" for d in others))
    write_out("")

    out, remaining = take_window(body, offset, max_lines)
    write_out("```python")
    for line in out:
        write_out(line)
    write_out("```")
    if remaining:
        shown_end = offset + len(out)
        cmd = f"{SCRIPT_CMD} symbol {symbol} --source --offset {shown_end} --max-lines {max_lines}"
        write_out("")
        for note in truncation_notice(len(out), offset, len(body), "lines", cmd):
            write_out(note)
    if first.kind == "class":
        print_members(symbol, member_names([d for d in defs if d.path == first.path], symbol))
    return 0


def command_symbol(
    root: Path,
    name: str,
    max_lines: int,
    offset: int = 0,
    snapshot: Path | None = None,
    from_source: bool = False,
) -> int:
    """Print one API entry from the reference page, or the definition in the bundled sources.

    The page entry wins when both exist; the signature found in the sources is
    printed with it, because the page can trail the code. `from_source` prints
    the source definition instead. A name with no page entry (the whole
    `meep.adjoint` module, for one) falls back to the sources by itself.
    """
    snapshot = snapshot if snapshot is not None else root.parent
    anchors = collect_anchors(root)
    defs = collect_source_defs(snapshot)
    hits, source_hits = find_symbol(anchors, defs, name)

    if from_source or not hits:
        if source_hits:
            return print_source_symbol(snapshot, defs, source_hits, name, max_lines, offset, bool(hits))
        if from_source:
            die(f"no definition of '{name}' in the bundled package sources under {CODE_DIR}/")
        needle = name.strip().strip("`").lower().split(".")[-1]
        similar: list[str] = []
        for item in [*anchors, *defs]:
            if needle and needle in item.name.lower() and item.name not in similar:
                similar.append(item.name)
        hint = f" Similar: {', '.join(similar[:10])}." if similar else ""
        die(
            f"API symbol not found: '{name}'.{hint} "
            f"Fall back to: {SCRIPT_CMD} search {quote_arg(name)} --in all --max-results 8"
        )

    symbol = one_symbol(hits, name)
    first = hits[0]
    page_lines = read_lines(first.page)
    headings = parse_markdown(page_lines).headings
    rel = relpath(first.page, root)

    blocks = [first]
    # A class entry is only its docstring; the constructor carries the parameters.
    init = [a for a in anchors if a.name == f"{symbol}.__init__" and a.page == first.page]
    if init:
        blocks.append(init[0])

    body: list[str] = []
    for block in blocks:
        if body:
            body.append("")
        body.extend(clean_symbol_block(page_lines[block.line_index:block.end_index]))

    # A class anchor sits just above its own heading; report that heading, not the previous one.
    probe = first.line_index
    for h in headings:
        if first.line_index < h.line_index <= first.line_index + 3:
            probe = h.line_index
            break
    write_out(f"symbol:  {symbol}")
    write_out(
        f"page:    {rel}:{first.line_index + 1}-{blocks[-1].end_index} "
        f"({heading_path_for_line(headings, probe) or 'no heading'})"
    )
    others = [a for a in hits[1:] if a.name == symbol]
    if others:
        where = ", ".join(f"{relpath(a.page, root)}:{a.line_index + 1}" for a in others)
        write_out(f"also at: {where} (same generated entry)")
    in_source = [d for d in defs if d.name == symbol]
    if in_source and in_source[0].kind == "class":
        in_source = [d for d in defs if d.name == f"{symbol}.__init__" and d.path == in_source[0].path] or in_source
    for item in in_source[:1]:
        signature = item.signature
        if len(signature) > SIGNATURE_WIDTH:
            signature = signature[:SIGNATURE_WIDTH] + " ..."
        write_out(f"source:  {relpath(item.path, snapshot)}:{item.start + 1}  {signature}")
        write_out(f"         (the page can trail the code; full definition: {SCRIPT_CMD} symbol {symbol} --source)")
    write_out("")

    out, remaining = take_window(body, offset, max_lines)
    for line in out:
        write_out(line)
    if remaining:
        shown_end = offset + len(out)
        cmd = f"{SCRIPT_CMD} symbol {symbol} --offset {shown_end} --max-lines {max_lines}"
        write_out("")
        for note in truncation_notice(len(out), offset, len(body), "lines", cmd):
            write_out(note)
    print_members(symbol, member_names(anchors, symbol))
    return 0


def normalize_lang(lang: str) -> str:
    base = lang.strip().lower()
    if base in ("py", "python3"):
        return "python"
    if base in ("bash", "sh", "zsh", "shell"):
        return "shell"
    return base


def lang_matches(block_lang: str, query_lang: str) -> bool:
    q = normalize_lang(query_lang)
    b = normalize_lang(block_lang)
    if not q:
        return True
    if q == "python":
        return b in ("python", "py", "python3")
    if q == "shell":
        return b in ("shell", "bash", "sh", "zsh")
    return b == q


def heading_path_for_line(headings: list[Heading], line_index: int) -> str:
    stack: list[Heading] = []
    for h in headings:
        if h.line_index > line_index:
            break
        while stack and stack[-1].level >= h.level:
            stack.pop()
        stack.append(h)
    if not stack:
        return ""
    return " > ".join(h.text for h in stack)


def select_code_blocks(
    lines: list[str],
    parsed: ParsedDoc,
    title: str,
    lang: str,
    occurrence: int = 0,
    page_label: str = "page",
) -> list[CodeBlock]:
    start = 0
    end = len(lines)

    if title:
        hit = resolve_heading(parsed.headings, title, occurrence, page_label)
        start, end = section_bounds(parsed.headings, hit, len(lines))

    selected: list[CodeBlock] = []
    for block in parsed.code_blocks:
        if block.start_line_index < start or block.start_line_index >= end:
            continue
        if lang and not lang_matches(block.lang, lang):
            continue
        selected.append(block)
    return selected


def code_block_body_bounds(block: CodeBlock) -> tuple[int, int]:
    start = block.start_line_index + 1
    end = block.end_line_index - 1 if block.closed else block.end_line_index
    if end < start:
        end = start
    return start, end


def command_examples(root: Path, include_all_pages: bool, max_results: int) -> int:
    pages = iter_pages(root)
    if not include_all_pages:
        pages = [p for p in pages if relpath(p, root).startswith("Python_Tutorials/")]

    rows = 0
    for page in pages:
        lines = read_lines(page)
        parsed = parse_markdown(lines)
        if not parsed.code_blocks:
            continue

        by_section: dict[str, int] = {}
        for block in parsed.code_blocks:
            section = heading_path_for_line(parsed.headings, block.start_line_index) or "(no heading)"
            by_section[section] = by_section.get(section, 0) + 1

        rel = relpath(page, root)
        for section, count in by_section.items():
            rows += 1
            if max_results <= 0 or rows <= max_results:
                write_out(f"{rel} | {section} | snippets={count}")

    if max_results > 0 and rows > max_results:
        write_out(f"... truncated: {max_results} of {rows} rows shown; raise --max-results (0 = all)")
    return 0


def command_snippets(
    root: Path,
    page: str,
    title: str,
    lang: str,
    max_results: int,
    occurrence: int = 0,
) -> int:
    target = resolve_page(root, page)
    lines = read_lines(target)
    parsed = parse_markdown(lines)
    selected = select_code_blocks(lines, parsed, title, lang, occurrence, relpath(target, root))

    if not selected:
        die(f"no code snippets matched in {relpath(target, root)}")

    total = len(selected)
    if max_results > 0:
        selected = selected[:max_results]

    for i, block in enumerate(selected, start=1):
        body_start, body_end = code_block_body_bounds(block)
        language = block.lang or "text"
        section = heading_path_for_line(parsed.headings, block.start_line_index) or "(no heading)"
        write_out(
            f"{i:3}: lines {body_start + 1}-{body_end} | lang={language} | section={section}"
        )
    if len(selected) < total:
        write_out(f"... truncated: {len(selected)} of {total} snippets shown; raise --max-results (0 = all)")
    return 0


def emit_code(
    body: list[str],
    lang_tag: str,
    no_fence: bool,
    max_lines: int,
    offset: int,
    continue_cmd: str,
) -> None:
    """Print code, then say what was cut. With --no-fence the notice goes to stderr."""
    out, remaining = take_window(body, offset, max_lines)
    if not no_fence:
        write_out(f"```{lang_tag}" if lang_tag else "```")
    for line in out:
        write_out(line)
    if not no_fence:
        write_out("```")
    if remaining:
        shown_end = offset + len(out)
        cmd = f"{continue_cmd} --offset {shown_end} --max-lines {max_lines}"
        notes = truncation_notice(len(out), offset, len(body), "code lines", cmd)
        notes.append("... the code above is incomplete; do not run or adapt it until the rest is read.")
        for note in notes:
            (write_err if no_fence else write_out)(note)


def command_snippet(
    root: Path,
    page: str,
    index: int,
    pick: str,
    title: str,
    lang: str,
    no_fence: bool,
    max_lines: int,
    offset: int = 0,
    occurrence: int = 0,
) -> int:
    target = resolve_page(root, page)
    rel = relpath(target, root)
    lines = read_lines(target)
    parsed = parse_markdown(lines)
    selected = select_code_blocks(lines, parsed, title, lang, occurrence, rel)

    if not selected:
        die(f"no code snippets matched in {rel}")

    if pick:
        if pick == "first":
            block = selected[0]
        elif pick == "longest":
            block = max(
                selected,
                key=lambda b: code_block_body_bounds(b)[1] - code_block_body_bounds(b)[0],
            )
        else:
            die(f"unknown pick mode: {pick}")
    else:
        if index < 1 or index > len(selected):
            die(f"snippet index out of range: {index} (available: 1..{len(selected)})")
        block = selected[index - 1]

    body_start, body_end = code_block_body_bounds(block)
    body = lines[body_start:body_end]

    cmd = f"{SCRIPT_CMD} snippet {rel} {selected.index(block) + 1}"
    if title:
        cmd += f" --title {quote_arg(title)}{occurrence_arg(occurrence)}"
    if lang:
        cmd += f" --lang {lang}"
    if no_fence:
        cmd += " --no-fence"
    emit_code(body, block.lang, no_fence, max_lines, offset, cmd)
    return 0


def command_compose(
    root: Path,
    page: str,
    title: str,
    lang: str,
    no_fence: bool,
    max_lines: int,
    max_blocks: int,
    offset: int = 0,
    occurrence: int = 0,
) -> int:
    target = resolve_page(root, page)
    rel = relpath(target, root)
    lines = read_lines(target)
    parsed = parse_markdown(lines)
    selected = select_code_blocks(lines, parsed, title, lang, occurrence, rel)

    if not selected:
        die(f"no code snippets matched in {rel}")
    total_blocks = len(selected)
    if max_blocks > 0:
        selected = selected[:max_blocks]

    combined: list[str] = []
    for i, block in enumerate(selected):
        body_start, body_end = code_block_body_bounds(block)
        body = lines[body_start:body_end]
        if not body:
            continue
        if combined:
            combined.append("")
        combined.extend(body)

    if lang:
        lang_tag = lang
    elif selected:
        lang_tag = selected[0].lang
    else:
        lang_tag = ""

    cmd = f"{SCRIPT_CMD} compose {rel}"
    if title:
        cmd += f" --title {quote_arg(title)}{occurrence_arg(occurrence)}"
    if lang:
        cmd += f" --lang {lang}"
    if max_blocks > 0:
        cmd += f" --max-blocks {max_blocks}"
    if no_fence:
        cmd += " --no-fence"
    emit_code(combined, lang_tag, no_fence, max_lines, offset, cmd)
    if len(selected) < total_blocks:
        note = (
            f"... truncated: {len(selected)} of {total_blocks} code blocks composed; "
            "raise --max-blocks (0 = all)"
        )
        (write_err if no_fence else write_out)(note)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local query helper for the bundled Meep snapshot.")
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help=f"Snapshot directory holding {PAGES_DIR}/ and {CODE_DIR}/ (default: {DEFAULT_ROOT})",
    )

    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("snapshot", help="Say which upstream commit the snapshot is and what it holds.")

    p_news = sub.add_parser("news", help="List the upstream releases, or print the release notes after one.")
    p_news.add_argument(
        "--since",
        default="",
        help="Print the notes of every release after this version, e.g. the installed mp.__version__.",
    )
    p_news.add_argument("--max-lines", type=int, default=0, help="Show at most N lines (or N releases).")
    p_news.add_argument("--offset", type=int, default=0, help="Skip the first N lines of the notes.")

    p_list = sub.add_parser("list", help="List the manual pages, or the bundled Python files.")
    p_list.add_argument("--limit", type=int, default=0, help="Show only the first N entries.")
    p_list.add_argument(
        "--code",
        action="store_true",
        help="List the bundled Python files (package sources and example scripts) instead of pages.",
    )

    p_search = sub.add_parser("search", help="Regex search across the pages or the bundled Python files.")
    p_search.add_argument("pattern", help="Regex pattern.")
    p_search.add_argument(
        "--in",
        dest="scope",
        choices=["pages", "code", "all"],
        default="pages",
        help="Where to search: manual pages (default), bundled Python files, or both.",
    )
    p_search.add_argument(
        "--case-sensitive",
        action="store_true",
        help="Use case-sensitive regex matching.",
    )
    p_search.add_argument(
        "--max-results",
        type=int,
        default=0,
        help="Stop after printing this many matches.",
    )

    p_toc = sub.add_parser("toc", help="Show headings for one page.")
    p_toc.add_argument("page", help="Page path or name.")
    p_toc.add_argument("--max", type=int, default=0, help="Show only first N headings.")

    occurrence_help = (
        "Pick the Nth match (1-based) when the heading repeats in the page; "
        "the ambiguity error lists the candidates. 'Parent > Child' titles also work."
    )
    offset_help = "Skip the first N lines; use the value named in a truncation notice to continue."

    p_section = sub.add_parser("section", help="Print one section by heading title.")
    p_section.add_argument("page", help="Page path or name.")
    p_section.add_argument("title", help="Section heading title (exact or substring).")
    p_section.add_argument(
        "--max-lines",
        type=int,
        default=0,
        help="Show at most N lines; a notice names the continuation command when more remain.",
    )
    p_section.add_argument("--offset", type=int, default=0, help=offset_help)
    p_section.add_argument("--occurrence", type=int, default=0, help=occurrence_help)

    p_symbol = sub.add_parser(
        "symbol",
        help="Print the API entry for one class, function, or Class.method, from the page or the sources.",
    )
    p_symbol.add_argument(
        "name",
        help="API name, e.g. load_minus_flux_data, Simulation.run, OptimizationProblem.",
    )
    p_symbol.add_argument(
        "--max-lines",
        type=int,
        default=0,
        help="Show at most N lines; a notice names the continuation command when more remain.",
    )
    p_symbol.add_argument("--offset", type=int, default=0, help=offset_help)
    p_symbol.add_argument(
        "--source",
        action="store_true",
        help="Print the definition from the bundled package sources instead of the page entry.",
    )

    p_code = sub.add_parser(
        "code",
        help="Print one bundled Python file: an example script or a package module.",
    )
    p_code.add_argument("file", help="Path or name, e.g. examples/mie_scattering.py or adjoint/filters.py.")
    p_code.add_argument(
        "--max-lines",
        type=int,
        default=0,
        help="Show at most N lines; a notice names the continuation command when more remain.",
    )
    p_code.add_argument("--offset", type=int, default=0, help=offset_help)

    p_examples = sub.add_parser(
        "examples",
        help="List example-rich sections and snippet counts (default: Python tutorials only).",
    )
    p_examples.add_argument(
        "--all-pages",
        action="store_true",
        help="Include all markdown pages (not only Python_Tutorials).",
    )
    p_examples.add_argument(
        "--max-results",
        type=int,
        default=0,
        help="Stop after printing this many rows.",
    )

    p_snippets = sub.add_parser(
        "snippets",
        help="List code snippets in one page, optionally filtered by section title/language.",
    )
    p_snippets.add_argument("page", help="Page path or name.")
    p_snippets.add_argument(
        "--title",
        default="",
        help="Section heading title (exact or substring).",
    )
    p_snippets.add_argument(
        "--lang",
        default="",
        help="Filter by language tag (e.g. py, python, sh, bash).",
    )
    p_snippets.add_argument(
        "--max-results",
        type=int,
        default=0,
        help="Stop after printing this many snippets.",
    )
    p_snippets.add_argument("--occurrence", type=int, default=0, help=occurrence_help)

    p_snippet = sub.add_parser(
        "snippet",
        help="Print one code snippet by 1-based index from the filtered snippet list.",
    )
    p_snippet.add_argument("page", help="Page path or name.")
    p_snippet.add_argument(
        "index",
        nargs="?",
        type=int,
        default=1,
        help="1-based snippet index after filters (default: 1).",
    )
    p_snippet.add_argument(
        "--pick",
        choices=["first", "longest"],
        default="",
        help="Auto-select snippet by strategy (ignores index).",
    )
    p_snippet.add_argument(
        "--title",
        default="",
        help="Section heading title (exact or substring).",
    )
    p_snippet.add_argument(
        "--lang",
        default="",
        help="Filter by language tag (e.g. py, python, sh, bash).",
    )
    p_snippet.add_argument(
        "--no-fence",
        action="store_true",
        help="Print snippet body only (without Markdown fences).",
    )
    p_snippet.add_argument(
        "--max-lines",
        type=int,
        default=0,
        help="Show at most N lines of the snippet body; a notice follows when more remain.",
    )
    p_snippet.add_argument("--offset", type=int, default=0, help=offset_help)
    p_snippet.add_argument("--occurrence", type=int, default=0, help=occurrence_help)

    p_compose = sub.add_parser(
        "compose",
        help="Concatenate all filtered code snippets in order into one composite snippet.",
    )
    p_compose.add_argument("page", help="Page path or name.")
    p_compose.add_argument(
        "--title",
        default="",
        help="Section heading title (exact or substring).",
    )
    p_compose.add_argument(
        "--lang",
        default="",
        help="Filter by language tag (e.g. py, python, sh, bash).",
    )
    p_compose.add_argument(
        "--no-fence",
        action="store_true",
        help="Print composed body only (without Markdown fences).",
    )
    p_compose.add_argument(
        "--max-lines",
        type=int,
        default=0,
        help="Show at most N lines of the composed snippet; a notice follows when more remain.",
    )
    p_compose.add_argument(
        "--max-blocks",
        type=int,
        default=0,
        help="Use only first N filtered code blocks.",
    )
    p_compose.add_argument("--offset", type=int, default=0, help=offset_help)
    p_compose.add_argument("--occurrence", type=int, default=0, help=occurrence_help)

    return parser


def main(argv: list[str] | None = None) -> int:
    global SCRIPT_CMD
    parser = build_parser()
    args = parser.parse_args(argv)
    snapshot: Path = args.root.resolve()
    root = snapshot / PAGES_DIR
    # The follow-up commands this prints must reach the same snapshot, and only that one.
    SCRIPT_CMD = BASE_SCRIPT_CMD
    if snapshot != DEFAULT_ROOT.resolve():
        SCRIPT_CMD = f"{BASE_SCRIPT_CMD} --root {quote_arg(str(snapshot))}"

    if not root.is_dir():
        die(f"no {PAGES_DIR}/ directory in the snapshot root {snapshot}")

    if args.cmd == "snapshot":
        return command_snapshot(snapshot)
    if args.cmd == "news":
        return command_news(snapshot, args.since, args.max_lines, args.offset)
    if args.cmd == "list":
        return command_list(root, args.limit, snapshot if args.code else None)
    if args.cmd == "search":
        return command_search(root, args.pattern, args.case_sensitive, args.max_results, snapshot, args.scope)
    if args.cmd == "code":
        return command_code(snapshot, args.file, args.max_lines, args.offset)
    if args.cmd == "toc":
        return command_toc(root, args.page, args.max)
    if args.cmd == "section":
        return command_section(
            root, args.page, args.title, args.max_lines, args.offset, args.occurrence
        )
    if args.cmd == "symbol":
        return command_symbol(root, args.name, args.max_lines, args.offset, snapshot, args.source)
    if args.cmd == "examples":
        return command_examples(root, args.all_pages, args.max_results)
    if args.cmd == "snippets":
        return command_snippets(
            root, args.page, args.title, args.lang, args.max_results, args.occurrence
        )
    if args.cmd == "snippet":
        return command_snippet(
            root,
            args.page,
            args.index,
            args.pick,
            args.title,
            args.lang,
            args.no_fence,
            args.max_lines,
            args.offset,
            args.occurrence,
        )
    if args.cmd == "compose":
        return command_compose(
            root,
            args.page,
            args.title,
            args.lang,
            args.no_fence,
            args.max_lines,
            args.max_blocks,
            args.offset,
            args.occurrence,
        )

    die(f"unknown command: {args.cmd}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
