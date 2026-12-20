#!/usr/bin/env python3
"""Static QA checks for Matplotlib scripts written in this skill's house style.

Usage:
    python style_qa.py path/to/script.py [another.py ...]

The checker is heuristic and only sees literal values in the source. It flags
common figure-style problems (colormaps, figure size, line weights, font sizes,
cropped exports) but does not replace rendering the figure and looking at it.

Exit code: 0 when every file is clean, 1 when anything was reported.
"""

from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path
from typing import Iterable

BANNED_CMAPS = {"jet", "rainbow", "hsv", "gist_rainbow", "nipy_spectral"}
WARN_CMAPS = {"turbo"}
REQUIRED_EXPORT_HINTS = ("pdf.fonttype", "svg.fonttype", "savefig.dpi")
# A script that applies the house style gets the export and legend settings
# from it, so their absence from the source is not a finding there. See
# applies_house_style() for what counts as applying it.
HOUSE_MODULE = "house_style"
STYLE_SHEET_NAME = "house_style.mplstyle"
# Formats Matplotlib can write; savefig takes the text after the last dot as the format.
FIGURE_FORMATS = {
    "eps", "jpeg", "jpg", "pdf", "pgf", "png", "ps", "raw", "rgba", "svg", "svgz", "tif", "tiff", "webp",
}

# Final-size text range of the style: 8 pt base/title/legend/panel label,
# 7 pt axis/tick/colorbar, 5-6 pt dense secondary labels.
MIN_FONT_PT = 5.0
MAX_FONT_PT = 8.0
FONT_SIZE_KEYWORDS = {"fontsize", "labelsize", "titlesize", "title_fontsize"}
FONT_RC_KEYS = {
    "font.size",
    "axes.labelsize",
    "axes.titlesize",
    "xtick.labelsize",
    "ytick.labelsize",
    "legend.fontsize",
    "legend.title_fontsize",
    "figure.titlesize",
    "figure.labelsize",
}
# plt.rc("font", size=...) style calls: (group, keyword) -> rcParams key.
RC_GROUP_FONT_KEYS = {
    ("font", "size"): "font.size",
    ("axes", "labelsize"): "axes.labelsize",
    ("axes", "titlesize"): "axes.titlesize",
    ("xtick", "labelsize"): "xtick.labelsize",
    ("ytick", "labelsize"): "ytick.labelsize",
    ("legend", "fontsize"): "legend.fontsize",
    ("legend", "title_fontsize"): "legend.title_fontsize",
    ("figure", "titlesize"): "figure.titlesize",
    ("figure", "labelsize"): "figure.labelsize",
}
# Named sizes are relative to font.size; these are larger than the base size.
LARGE_NAMED_FONT_SIZES = {"large", "x-large", "xx-large", "larger"}
# `size=` is a font size only on text-like calls; elsewhere it is a tick length, array size, and so on.
TEXT_CALLS = {
    "text", "figtext", "annotate", "title", "set_title", "suptitle", "xlabel", "ylabel", "set_xlabel",
    "set_ylabel", "set_zlabel", "supxlabel", "supylabel", "set_label", "clabel", "bar_label",
}


class PlotStyleVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.issues: list[tuple[int, str, str]] = []
        # ids of dict literals passed as fontdict=/prop=, whose "size" key is a font size
        self._font_dicts: set[int] = set()

    def warn(self, node: ast.AST, code: str, msg: str) -> None:
        line = getattr(node, "lineno", 0)
        self.issues.append((line, code, msg))

    def check_font_size(self, node: ast.AST, what: str, value: ast.AST) -> None:
        """Flag a literal font size outside the style's 5-8 pt final-size range."""
        num = self._number(value)
        if num is not None:
            if num > MAX_FONT_PT:
                self.warn(
                    node,
                    "LARGE_FONT",
                    f"{what}={num:g} pt is above the style's {MAX_FONT_PT:g} pt maximum at final size "
                    "(8 pt base, 7 pt axis/tick). Keep it only if requested or if the figure is generated "
                    "wider than its display width.",
                )
            elif 0 < num < MIN_FONT_PT:
                self.warn(
                    node,
                    "SMALL_FONT",
                    f"{what}={num:g} pt is below the style's {MIN_FONT_PT:g} pt minimum at final size.",
                )
            return
        name = self._literal_str(value)
        if name in LARGE_NAMED_FONT_SIZES:
            self.warn(
                node,
                "LARGE_FONT",
                f"{what}='{name}' scales above the base font size; use explicit sizes within "
                f"{MIN_FONT_PT:g}-{MAX_FONT_PT:g} pt.",
            )

    def visit_Assign(self, node: ast.Assign) -> None:  # noqa: N802
        # rcParams["font.size"] = 16
        for target in node.targets:
            if isinstance(target, ast.Subscript) and self._func_name(target.value).endswith("rcParams"):
                key = self._literal_str(target.slice)
                if key in FONT_RC_KEYS:
                    self.check_font_size(node, f"rcParams['{key}']", node.value)
                if key == "savefig.bbox" and self._literal_str(node.value) == "tight":
                    self.warn_tight_bbox(node, "rcParams['savefig.bbox']='tight'")
        self.generic_visit(node)

    def visit_Dict(self, node: ast.Dict) -> None:  # noqa: N802
        # rcParams.update({...}), rc_context({...}), fontdict={...}
        for key_node, value in zip(node.keys, node.values):
            key = self._literal_str(key_node) if key_node is not None else None
            if key in FONT_RC_KEYS:
                self.check_font_size(key_node, f"'{key}'", value)
            elif key in {"fontsize", "size"} and id(node) in self._font_dicts:
                self.check_font_size(key_node, f"font dict '{key}'", value)
            elif key == "savefig.bbox" and self._literal_str(value) == "tight":
                self.warn_tight_bbox(key_node, "'savefig.bbox': 'tight'")
        self.generic_visit(node)

    def warn_tight_bbox(self, node: ast.AST, what: str) -> None:
        self.warn(
            node,
            "TIGHT_BBOX",
            f"{what} crops the canvas, so the exported width no longer equals figsize. "
            "Use it only when the final physical size does not matter.",
        )

    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
        func_name = self._func_name(node.func)

        # Literal font sizes. plt.rc("font", size=16) / mpl.rc("axes", labelsize=14)
        # set rcParams by group; every other call takes fontsize=, labelsize=,
        # titlesize=, title_fontsize=, or a fontdict=/prop= dict.
        rc_group = None
        if (func_name == "rc" or func_name.endswith(".rc")) and node.args:
            rc_group = self._literal_str(node.args[0])
        for kw in node.keywords:
            if rc_group is not None:
                rc_key = RC_GROUP_FONT_KEYS.get((rc_group, kw.arg))
                if rc_key is not None:
                    self.check_font_size(node, f"rc('{rc_group}', {kw.arg})", kw.value)
            elif kw.arg in FONT_SIZE_KEYWORDS:
                self.check_font_size(node, kw.arg, kw.value)
            elif kw.arg == "size" and func_name.rsplit(".", 1)[-1] in TEXT_CALLS:
                self.check_font_size(node, "size", kw.value)
            elif kw.arg in {"fontdict", "prop"} and isinstance(kw.value, ast.Dict):
                self._font_dicts.add(id(kw.value))
            if kw.arg == "bbox_inches" and self._literal_str(kw.value) == "tight":
                self.warn_tight_bbox(node, "bbox_inches='tight'")

        # cmap='jet' or plt.get_cmap('jet')
        for kw in node.keywords:
            if kw.arg == "cmap":
                val = self._literal_str(kw.value)
                if val in BANNED_CMAPS:
                    self.warn(node, "BANNED_CMAP", f"Replace cmap='{val}' with semantic cmap: viridis/cividis, magma/inferno, RdBu_r, or twilight.")
                elif val in WARN_CMAPS:
                    self.warn(node, "WARN_CMAP", f"Avoid cmap='{val}' for scalar data unless specifically justified.")

        if func_name.endswith("get_cmap") and node.args:
            val = self._literal_str(node.args[0])
            if val in BANNED_CMAPS:
                self.warn(node, "BANNED_CMAP", f"Replace get_cmap('{val}') with a perceptually appropriate map.")

        # figure size too large for publication script
        if func_name.endswith("figure") or func_name.endswith("subplots"):
            for kw in node.keywords:
                if kw.arg == "figsize":
                    size = self._tuple_numbers(kw.value)
                    if size and (size[0] > 7.5 or size[1] > 6):
                        self.warn(node, "LARGE_FIGSIZE", f"figsize={size} is likely presentation-sized; the style's widths are 88 mm (single column) and 180 mm (double column).")

        # linewidth too large
        for kw in node.keywords:
            if kw.arg in {"linewidth", "linewidths", "lw"}:
                num = self._number(kw.value)
                if num is not None and num >= 3:
                    self.warn(node, "THICK_LINE", f"{kw.arg}={num:g} is heavy for a compact figure; prefer 1.0 for axes/contours or 1.2-1.5 for curves.")
                if num is not None and 0 < num < 1:
                    self.warn(node, "THIN_LINE", f"{kw.arg}={num:g} is below the style's 1 pt minimum final line weight.")
            if kw.arg in {"markersize", "ms"}:
                num = self._number(kw.value)
                if num is not None and num > 7:
                    self.warn(node, "LARGE_MARKER", f"{kw.arg}={num:g} is large at final size; prefer 3-4.")
            if kw.arg == "s":
                num = self._number(kw.value)
                if num is not None and num > 80:
                    self.warn(node, "LARGE_SCATTER", f"scatter s={num:g} is large for compact figures; prefer 12-20 unless highlighting.")

        # imshow without origin/aspect/cmap/norm hints
        if func_name.endswith("imshow"):
            kw_names = {kw.arg for kw in node.keywords if kw.arg}
            if "origin" not in kw_names:
                self.warn(node, "IMSHOW_ORIGIN", "Set origin='lower' for scientific coordinate maps unless image convention requires upper origin.")
            if "aspect" not in kw_names:
                self.warn(node, "IMSHOW_ASPECT", "Set aspect='equal' for spatial maps or aspect='auto' for parameter sweeps.")
            if "cmap" not in kw_names:
                self.warn(node, "IMSHOW_CMAP", "Choose cmap by data semantics instead of relying on defaults.")

        # savefig low-dpi raster or no extension
        if func_name.endswith("savefig"):
            first = self._literal_str(node.args[0]) if node.args else ""
            has_format = any(kw.arg == "format" for kw in node.keywords)
            if first and not has_format and Path(first).suffix.lower().lstrip(".") not in FIGURE_FORMATS:
                self.warn(
                    node,
                    "SAVEFIG_EXT",
                    "Give the output file a figure extension such as .pdf, .svg, .png or .tif; Matplotlib takes "
                    "the text after the last dot as the format, so 'lens_NA0.65' fails.",
                )
            if first and first.lower().endswith((".jpg", ".jpeg")):
                self.warn(node, "JPEG_EXPORT", "Avoid JPEG for final figure files; use vector PDF/EPS/AI for line art or RGB TIFF for bitmap images.")
            if first and first.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
                dpi = None
                for kw in node.keywords:
                    if kw.arg == "dpi":
                        dpi = self._number(kw.value)
                if dpi is not None and dpi < 300:
                    self.warn(node, "LOW_DPI", f"Raster export dpi={dpi:g} is low; use at least 300 dpi (600 dpi preferred).")

        self.generic_visit(node)

    @staticmethod
    def _func_name(node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            return PlotStyleVisitor._func_name(node.value) + "." + node.attr
        return ""

    @staticmethod
    def _literal_str(node: ast.AST) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        return None

    @staticmethod
    def _number(node: ast.AST) -> float | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        return None

    @staticmethod
    def _tuple_numbers(node: ast.AST) -> tuple[float, ...] | None:
        if isinstance(node, (ast.Tuple, ast.List)):
            out = []
            for elt in node.elts:
                val = PlotStyleVisitor._number(elt)
                if val is None:
                    return None
                out.append(val)
            return tuple(out)
        return None


def _canonical(dotted: str) -> str:
    """Normalise an imported dotted name.

    Any path through a module named house_style becomes `house_style.<rest>`,
    and names that matplotlib.pyplot re-exports become their matplotlib names.
    """
    parts = dotted.split(".")
    if HOUSE_MODULE in parts:
        parts = parts[len(parts) - 1 - parts[::-1].index(HOUSE_MODULE):]
    dotted = ".".join(parts)
    if dotted.startswith("matplotlib.pyplot."):
        dotted = "matplotlib." + dotted[len("matplotlib.pyplot."):]
    return dotted


class _StyleApplication(ast.NodeVisitor):
    """Follow imports and simple assignments in source order to find a call that applies the house style."""

    SHEET = "<style sheet path>"

    # Calls that build a path; the sheet is their last positional argument.
    PATH_BUILDERS = {"os.path.join", "posixpath.join", "ntpath.join", "pathlib.Path", "pathlib.PurePath",
                     "pathlib.PurePosixPath", "pathlib.PureWindowsPath", "os.fspath"}
    # Path methods that keep the file name.
    SAME_NAME_METHODS = {"resolve", "absolute", "expanduser", "as_posix"}
    CONTEXT_CALLS = {"matplotlib.style.context", "matplotlib.rc_context"}
    # Mapping methods that take keys out; afterwards the mapping is no longer the whole style.
    KEY_REMOVING_METHODS = {"clear", "pop", "popitem"}

    def __init__(self) -> None:
        # name -> dotted import path, SHEET, or None for any other binding
        self.names: dict[str, str | None] = {}
        self.found = False
        # Context-manager calls that are entered: `with` items and decorators.
        self.entered: set[int] = set()
        # Parameter mappings are followed as objects: names that alias one share its
        # number, a copy gets a new one, and a mapping that had keys removed stops counting.
        self.mappings: dict[str, int] = {}
        self.incomplete: set[int] = set()
        self.made = 0
        # name -> what entering the context bound to it applies, judged when it was
        # created: (applies by itself, number of the mapping it reads when entered)
        self.contexts: dict[str, tuple[bool, int | None]] = {}

    def _unbind(self, name: str, kind: str | None = None) -> None:
        self.names[name] = kind
        self.mappings.pop(name, None)
        self.contexts.pop(name, None)

    def _enter(self, expr: ast.AST) -> None:
        """A `with` item or a decorator enters a context call, written there or bound to a name."""
        if isinstance(expr, ast.Call):
            self.entered.add(id(expr))  # checked when the call itself is visited
        elif isinstance(expr, ast.Name) and expr.id in self.contexts:
            applies, mapping = self.contexts[expr.id]
            self.found |= applies or (mapping is not None and mapping not in self.incomplete)

    def visit_With(self, node: ast.AST) -> None:  # noqa: N802
        for item in node.items:
            self._enter(item.context_expr)
        self.generic_visit(node)

    visit_AsyncWith = visit_With

    def visit_Import(self, node: ast.Import) -> None:  # noqa: N802
        for alias in node.names:
            if alias.asname:
                self._unbind(alias.asname, alias.name)
            else:
                first = alias.name.split(".")[0]
                self._unbind(first, first)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:  # noqa: N802
        module = node.module or ""
        for alias in node.names:
            if alias.name == "*":
                if module.split(".")[-1] == HOUSE_MODULE:
                    for name in ("apply_style", "style_rcparams"):
                        self._unbind(name, f"{module}.{name}")
                continue
            self._unbind(alias.asname or alias.name, f"{module}.{alias.name}" if module else alias.name)

    def visit_FunctionDef(self, node: ast.AST) -> None:  # noqa: N802
        for decorator in node.decorator_list:
            self._enter(decorator)
        self._unbind(node.name)
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef

    def visit_Assign(self, node: ast.Assign) -> None:  # noqa: N802
        self.visit(node.value)
        binding = self._binding(node.value)  # one value, so one object for every target
        for target in node.targets:
            self._bind(target, binding)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:  # noqa: N802
        if node.value is not None:
            self.visit(node.value)
            self._bind(node.target, self._binding(node.value))

    def visit_Delete(self, node: ast.Delete) -> None:  # noqa: N802
        for target in node.targets:
            if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                self._remove_keys(target.value.id)  # del params["font.size"]
            elif isinstance(target, ast.Name):
                self._unbind(target.id)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
        self._check(node)
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in self.KEY_REMOVING_METHODS and isinstance(func.value, ast.Name):
            self._remove_keys(func.value.id)  # params.clear(), params.pop("font.size")
        self.generic_visit(node)

    def _remove_keys(self, name: str) -> None:
        """Keys were taken out of the mapping `name` refers to, and so out of every alias of it."""
        if name in self.mappings:
            self.incomplete.add(self.mappings[name])

    def _check(self, node: ast.Call) -> None:
        name = self._resolve(node.func)
        name = _canonical(name) if name else ""
        entered = id(node) in self.entered
        if name == f"{HOUSE_MODULE}.apply_style":
            self.found = True
        elif name in {"matplotlib.style.use", "matplotlib.rc_file"} or (
            name == "matplotlib.style.context" and entered
        ):
            sheet = self._argument(node, 0, "fname" if name.endswith("rc_file") else "style")
            self.found |= sheet is not None and self._is_sheet(sheet)
        elif name == "matplotlib.rcParams.update":
            values = list(node.args) + [kw.value for kw in node.keywords]
            self.found |= any(self._is_params(value) for value in values)
        elif name == "matplotlib.rc_context" and entered:
            rc = self._argument(node, 0, "rc")
            fname = self._argument(node, 1, "fname")
            self.found |= (rc is not None and self._is_params(rc)) or (fname is not None and self._is_sheet(fname))

    def _binding(self, value: ast.AST) -> tuple[str | None, int | None, tuple[bool, int | None] | None]:
        """What a name assigned `value` refers to: (SHEET or None, mapping number, context effect)."""
        kind, mapping, context = None, None, None
        if isinstance(value, ast.Name) and value.id in self.mappings:
            mapping = self.mappings[value.id]  # another name for the same mapping
        elif self._is_params(value):
            self.made += 1  # a new mapping: the result of style_rcparams(), a copy, or a merge
            mapping = self.made
        elif self._is_sheet(value):
            kind = self.SHEET
        if isinstance(value, ast.Call) and self._is_context_call(value):
            context = self._context_effect(value)
        return kind, mapping, context

    def _bind(self, target: ast.AST, binding: tuple = (None, None, None)) -> None:
        if isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                self._bind(element)
            return
        if not isinstance(target, ast.Name):
            return
        kind, mapping, context = binding
        self._unbind(target.id, kind)
        if mapping is not None:
            self.mappings[target.id] = mapping
        if context is not None:
            self.contexts[target.id] = context

    def _is_context_call(self, node: ast.Call) -> bool:
        name = self._resolve(node.func)
        return bool(name) and _canonical(name) in self.CONTEXT_CALLS

    def _context_effect(self, call: ast.Call) -> tuple[bool, int | None]:
        """What entering this context applies, judged from its arguments when it is created."""
        if _canonical(self._resolve(call.func) or "") == "matplotlib.style.context":
            sheet = self._argument(call, 0, "style")
            return sheet is not None and self._is_sheet(sheet), None
        rc = self._argument(call, 0, "rc")
        fname = self._argument(call, 1, "fname")
        sheet = fname is not None and self._is_sheet(fname)
        if isinstance(rc, ast.Name) and rc.id in self.mappings:
            return sheet, self.mappings[rc.id]  # rc_context reads this mapping when it is entered
        return sheet or (rc is not None and self._is_params(rc)), None

    def _resolve(self, node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            value = self.names.get(node.id)
            return value if value not in (None, self.SHEET) else None
        if isinstance(node, ast.Attribute):
            base = self._resolve(node.value)
            return f"{base}.{node.attr}" if base else None
        return None

    @staticmethod
    def _argument(node: ast.Call, position: int, keyword: str) -> ast.AST | None:
        if len(node.args) > position:
            return node.args[position]
        return next((kw.value for kw in node.keywords if kw.arg == keyword), None)

    @staticmethod
    def _names_sheet(text: str, whole: bool) -> bool:
        """`text` ends a path whose file is the house sheet; without a separator it must be the whole path."""
        text = text.strip()
        if "/" in text or "\\" in text:
            return re.split(r"[\\/]", text)[-1].lower() == STYLE_SHEET_NAME
        return whole and text.lower() == STYLE_SHEET_NAME

    def _is_sheet(self, expr: ast.AST) -> bool:
        """The expression is a path to the house sheet (or a style list that includes it)."""
        if isinstance(expr, ast.Constant):
            return isinstance(expr.value, str) and self._names_sheet(expr.value, whole=True)
        if isinstance(expr, ast.Name):
            return self.names.get(expr.id) == self.SHEET
        if isinstance(expr, (ast.List, ast.Tuple)):
            return any(self._is_sheet(element) for element in expr.elts)
        if isinstance(expr, ast.JoinedStr):  # f"{folder}/house_style.mplstyle"
            last = expr.values[-1] if expr.values else None
            return (isinstance(last, ast.Constant) and isinstance(last.value, str)
                    and self._names_sheet(last.value, whole=len(expr.values) == 1))
        if isinstance(expr, ast.BinOp):
            if isinstance(expr.op, ast.Div):  # pathlib: folder / "house_style.mplstyle"
                return self._is_sheet(expr.right)
            if isinstance(expr.op, ast.Add):  # folder + "/house_style.mplstyle"
                right = expr.right
                return (isinstance(right, ast.Constant) and isinstance(right.value, str)
                        and self._names_sheet(right.value, whole=False))
            return False
        if isinstance(expr, ast.Call):
            func = expr.func
            if isinstance(func, ast.Attribute) and func.attr in self.SAME_NAME_METHODS and not expr.args:
                return self._is_sheet(func.value)
            if isinstance(func, ast.Attribute) and func.attr == "joinpath" and expr.args:
                return self._is_sheet(expr.args[-1])
            name = self._resolve(func)
            builder = _canonical(name) in self.PATH_BUILDERS if name else (
                isinstance(func, ast.Name) and func.id == "str" and "str" not in self.names
            )
            return builder and bool(expr.args) and self._is_sheet(expr.args[-1])
        return False

    def _is_params(self, expr: ast.AST) -> bool:
        """The expression is the complete `style_rcparams()` mapping, possibly with overrides on top."""
        if isinstance(expr, ast.Name):
            return expr.id in self.mappings and self.mappings[expr.id] not in self.incomplete
        if isinstance(expr, ast.Call):
            func = expr.func
            if isinstance(func, ast.Attribute) and func.attr == "copy" and not expr.args and not expr.keywords:
                if self._is_params(func.value):  # style_rcparams().copy()
                    return True
            name = self._resolve(func)
            if name and _canonical(name) == f"{HOUSE_MODULE}.style_rcparams":
                return True
            if name and _canonical(name) in {"copy.copy", "copy.deepcopy"} and expr.args:
                return self._is_params(expr.args[0])
            if isinstance(func, ast.Name) and func.id == "dict" and "dict" not in self.names:
                return bool(expr.args and self._is_params(expr.args[0])) or any(
                    kw.arg is None and self._is_params(kw.value) for kw in expr.keywords
                )
            return False
        if isinstance(expr, ast.Dict):  # {**style_rcparams(), "lines.linewidth": 1.5}
            return any(key is None and self._is_params(value) for key, value in zip(expr.keys, expr.values))
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):  # style_rcparams() | {...}
            return self._is_params(expr.left) or self._is_params(expr.right)
        return False


def applies_house_style(tree: ast.AST) -> bool:
    """Return True when the code really applies the house style.

    That is a call to `apply_style()` imported from house_style; a Matplotlib
    `style.use`/`rc_file`, or an entered `style.context` (a `with` item or a
    decorator), given a path whose file is the house style sheet; or the whole
    result of house_style's `style_rcparams()` passed to `rcParams.update` or an
    entered `rc_context` (directly, through a variable, as a copy, or unpacked
    into a dict with overrides on top). A context counts when it is entered
    where it is created or later through the name it was assigned to. Names
    that only appear, an unused import or variable, a same-named function from
    another module, a context that is created but never entered, single values
    taken out of `style_rcparams()`, a parameter mapping that had keys removed,
    and comments do not count.
    """
    finder = _StyleApplication()
    finder.visit(tree)
    return finder.found


def scan_text(source: str) -> list[tuple[int, str, str]]:
    """Return `(line, code, message)` findings for Python source text; line 0 is a whole-file finding."""
    issues: list[tuple[int, str, str]] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [(exc.lineno or 0, "SYNTAX", f"Could not parse Python file: {exc.msg}")]

    visitor = PlotStyleVisitor()
    visitor.visit(tree)
    issues.extend(visitor.issues)
    styled = applies_house_style(tree)

    # Whole-file checks.
    if "matplotlib" in source or "plt." in source:
        if not styled:
            for hint in REQUIRED_EXPORT_HINTS:
                if hint not in source:
                    issues.append((0, "MISSING_RCPARAM", f"Consider setting rcParams['{hint}'] for editable/high-resolution export."))
        if re.search(r"plt\.grid\(\s*True", source) or re.search(r"ax\.grid\(\s*True", source):
            issues.append((0, "GRID", "Use no grid or very subtle grid lines for compact plots in this style."))
        if (
            "legend(" in source
            and not styled
            and "frameon=False" not in source
            and "legend.frameon" not in source
        ):
            issues.append((0, "LEGEND_FRAME", "Use frameon=False for minimal legends unless a frame is needed."))
        if re.search(r"\bmsec\b", source):
            issues.append((0, "UNIT_MSEC", "Use SI-style unit 'ms' instead of 'msec'."))
        if "transparent=True" in source or '"savefig.transparent": True' in source or "'savefig.transparent': True" in source:
            issues.append((0, "TRANSPARENT_BG", "This style uses a white background, not a transparent one."))

    return sorted(issues, key=lambda item: item[0])


def scan_file(path: Path) -> list[tuple[int, str, str]]:
    return scan_text(path.read_text(encoding="utf-8"))


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="Python files to scan")
    args = parser.parse_args(argv)

    total = 0
    for path in args.paths:
        if not path.exists():
            print(f"{path}: ERROR file does not exist")
            total += 1
            continue
        issues = scan_file(path)
        if not issues:
            print(f"{path}: OK")
            continue
        for line, code, msg in issues:
            loc = f"{path}:{line}" if line else str(path)
            print(f"{loc}: {code}: {msg}")
        total += len(issues)
    return 1 if total else 0


if __name__ == "__main__":
    raise SystemExit(main())
