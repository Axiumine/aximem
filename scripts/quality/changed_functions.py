# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The functions of ``app/`` that a change touches: what the ``mutation`` gate mutates by default.

mutmut 3 mutates the functions of a module and the methods of the classes at its top level, and
nothing else: not a module-level constant, an import, a class attribute or a function inside an
``if``. Every mutant belongs to one of those functions (a function defined inside one is part of
it) and is named after it: ``<module>.x_<function>__mutmut_<n>``, or ``<module>.x<L>Class<L>method
__mutmut_<n>`` with the letter ``L`` of ``CLASS_SEPARATOR``. So the functions that a change
touches are those with a line, from their first decorator to their last line, that the change adds
or edits, or from which it removes a line.
"""

from __future__ import annotations

import ast
import re
import sys
from collections.abc import Iterator

from . import core
from .core import MissingToolError

# The letter that mutmut puts around the class of a method (CLASS_NAME_SEPARATOR in mutmut)
CLASS_SEPARATOR = "ǁ"
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
HUNK = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
# A hunk (first line, number of lines) that holds every line of a file
WHOLE_FILE = [(1, sys.maxsize)]

Hunk = tuple[int, int]


def git_output(*args: str) -> str:
    """What git prints; a failure is a failed gate, not an empty answer that reads as no change."""
    code, out = core.run(["git", *args], timeout=60)
    if code != 0:
        raise MissingToolError(f"git {' '.join(args)} failed: {out.strip()}")
    return out


def count(text: str | None) -> int:
    """The number of lines that a hunk header gives: it is left out when it is one."""
    return 1 if text is None else int(text)


def changed_hunks(base: str) -> dict[str, list[Hunk]]:
    """The hunks that the working tree has in ``app/`` since the commit where it left ``base``.

    A hunk is the first line and the number of lines in the new file; one of no lines is where
    lines were removed, after the first line. The working tree is what mutmut mutates, and a
    renamed file shows only the hunks that its edits make.
    """
    merged = git_output("merge-base", base, "HEAD").strip()
    diff = git_output(
        "diff", "-U0", "-M", "--no-prefix", "--no-color", "--no-ext-diff", "--diff-filter=ACMR",
        merged, "--", "app",
    )
    hunks: dict[str, list[Hunk]] = {}
    path, owed = "", 0
    for line in diff.split("\n"):
        if owed:  # a line of a hunk, whatever it says: a removed line can read "--- b"
            owed -= not line.startswith("\\")
        elif line.startswith("+++ "):
            path = line.removeprefix("+++ ")
        elif found := HUNK.match(line):
            removed, start, added = found.groups()
            owed = count(removed) + count(added)
            hunks.setdefault(path, []).append((int(start), count(added)))
    return hunks


def span(node: ast.FunctionDef | ast.AsyncFunctionDef) -> Hunk:
    """The first line of a function (its first decorator's, when it has one) and its last."""
    first = min([node.lineno, *(decorator.lineno for decorator in node.decorator_list)])
    return first, node.end_lineno or node.lineno


def mutated_functions(tree: ast.Module) -> Iterator[tuple[str, int, int]]:
    """The name that mutmut gives each function it mutates, and the lines of the function."""
    for node in tree.body:
        if isinstance(node, FUNCTIONS):
            yield f"x_{node.name}", *span(node)
        elif isinstance(node, ast.ClassDef):
            prefix = f"x{CLASS_SEPARATOR}{node.name}{CLASS_SEPARATOR}"
            for method in node.body:
                if isinstance(method, FUNCTIONS):
                    yield prefix + method.name, *span(method)


def touches(first: int, last: int, hunk: Hunk) -> bool:
    """Whether a hunk changes a function that runs from ``first`` to ``last``."""
    start, lines = hunk
    if lines == 0:  # lines were removed after ``start``: the function lost some if they lay inside
        return first <= start < last
    return start <= last and first <= start + lines - 1


def module_name(path: str) -> str:
    """The dotted name that mutmut gives the module of a file (``__init__.py``: the package)."""
    return path.removesuffix(".py").removesuffix("/__init__").replace("/", ".")


def parse(path: str) -> ast.Module:
    """The syntax tree of a file of the working tree; one that cannot be read fails the gate."""
    try:
        return ast.parse((core.ROOT / path).read_text(encoding="utf-8"), filename=path)
    except (OSError, SyntaxError, ValueError) as exc:
        raise MissingToolError(
            f"{path} cannot be read as Python, so the functions that the change touches in it "
            f"are unknown: {exc}",
        ) from exc


def function_patterns(base: str, files: list[str], *, whole_if_unchanged: bool) -> list[str]:
    """The mutmut patterns (``<module>.x_<function>__mutmut_*``) of the functions ``files`` change.

    The change is the one since ``base``. A file with no hunk in it (a mode change, a rename
    without edits) selects nothing, unless ``whole_if_unchanged``: a file named on purpose and
    unchanged selects every function.
    """
    hunks = changed_hunks(base)
    patterns: dict[str, None] = {}
    for path in files:
        ranges = hunks.get(path) or (WHOLE_FILE if whole_if_unchanged else [])
        if not ranges:
            continue
        module = module_name(path)
        for name, first, last in mutated_functions(parse(path)):
            if any(touches(first, last, hunk) for hunk in ranges):
                patterns[f"{module}.{name}__mutmut_*"] = None
    return list(patterns)
