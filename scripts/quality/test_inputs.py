# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Which test files read a file that is not code: what a commit of documents alone can break.

``tests/integration`` reads more than the code: the documents (``docs/``, ``README.md``, ``CHANGELOG.md``), the settings
example, the release inputs and the workflows. A commit that changes only those files must still run the tests that read
them, and need not run the 7,000 that cannot tell the difference. The tests that read an input are found by what the
source says, so that a test added tomorrow is selected without anyone listing it:

* a string in the file names the input (``"docs"``, ``"README.md"``, a ``f"{root}/docs/{page}"`` fragment);
* or a test-support module the file imports (``tests/release_support/world.py``, ``tests/...``) names it, to any depth;
* or a ``conftest.py`` above the file names it (it then applies to every test below it);
* or the file walks the whole tree (``repo_files``, ``rglob``, ``os.walk``, ``git ls-files``, a build), which reads every
  input without naming one.

The scan can select a file that does not read the input (a ``"docs"`` in a message), never miss a file that names it.
``tests/integration/test_test_inputs.py`` plants each kind of reader and checks it is found.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

SUITE = "tests/integration"
# What reads a whole tree without naming a file in it: these calls, the argument of ``git ls-files``, and a command line of
# ``uv build`` or ``git archive`` (the two words together: "build" and "archive" alone are common)
WHOLE_TREE_NAMES = frozenset({"repo_files", "rglob", "walk"})
WHOLE_TREE_STRINGS = frozenset({"ls-files"})
WHOLE_TREE_COMMANDS = (frozenset({"uv", "build"}), frozenset({"git", "archive"}))


def token_of(entry: str) -> str:
    """What a source file says when it reads ``entry``: a directory by its name, a document by its name without extension."""
    path = PurePosixPath(entry.rstrip("/"))
    if entry.endswith("/"):
        return path.name
    return path.stem if path.suffix in {".md", ".json"} else path.name


def names_input(text: str, entry: str) -> bool:
    """Whether a string of a source file reads like a path to ``entry``."""
    token = token_of(entry)
    if entry.endswith("/"):
        return text == token or text.startswith(token + "/") or f"/{token}/" in text or text.endswith("/" + token)
    return token in text


class Source:
    """What one Python file says: its strings, the names it uses, the modules it imports."""

    def __init__(self, root: Path, path: Path) -> None:
        self.strings: list[str] = []
        self.names: set[str] = set()
        self.imports: set[Path] = set()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                self.strings.append(node.value)
            elif isinstance(node, ast.Name):
                self.names.add(node.id)
            elif isinstance(node, ast.Attribute):
                self.names.add(node.attr)
            elif isinstance(node, ast.ImportFrom):
                self.imports.update(_imported_files(root, path, node))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    self.imports.update(_module_files(root, root, alias.name))


def _module_files(root: Path, base: Path, dotted: str, names: Iterable[str] = ()) -> set[Path]:
    """The files that ``import dotted`` (or ``from dotted import names``) loads, when they are in the repository."""
    if not dotted.startswith("tests") and base == root:
        return set()
    where = base.joinpath(*dotted.split(".")) if dotted else base
    found = {where.with_suffix(".py"), where / "__init__.py"}
    found |= {where / f"{name}.py" for name in names} | {where / name / "__init__.py" for name in names}
    return {p for p in found if p.is_file()}


def _imported_files(root: Path, path: Path, node: ast.ImportFrom) -> set[Path]:
    names = [alias.name for alias in node.names]
    if node.level:
        base = path.parent
        for _ in range(node.level - 1):
            base = base.parent
        return _module_files(root, base, node.module or "", names)
    return _module_files(root, root, node.module or "", names)


def _conftests_above(root: Path, path: Path) -> list[Path]:
    found = []
    for directory in path.parents:
        if (directory / "conftest.py").is_file():
            found.append(directory / "conftest.py")
        if directory == root:
            break
    return found


def reads_whole_tree(source: Source) -> bool:
    words = set(source.strings)
    return bool(
        source.names & WHOLE_TREE_NAMES
        or words & WHOLE_TREE_STRINGS
        or any(command <= words for command in WHOLE_TREE_COMMANDS),
    )


def readers(root: Path, entries: Iterable[str]) -> list[str]:
    """The test files of ``tests/integration`` (paths from ``root``) that read one of ``entries``, in order."""
    wanted = list(entries)
    cache: dict[Path, Source] = {}

    def source(path: Path) -> Source:
        if path not in cache:
            cache[path] = Source(root, path)
        return cache[path]

    def loaded_by(path: Path) -> set[Path]:
        """The file, the modules it imports to any depth, and the conftest files above it."""
        seen: set[Path] = set()
        todo = [path, *_conftests_above(root, path)]
        while todo:
            current = todo.pop()
            if current not in seen:
                seen.add(current)
                todo.extend(source(current).imports)
        return seen

    chosen = []
    for path in sorted((root / SUITE).rglob("test_*.py")):
        files = [source(p) for p in loaded_by(path)]
        if any(names_input(text, entry) for s in files for text in s.strings for entry in wanted) or any(
            reads_whole_tree(s) for s in files
        ):
            chosen.append(path.relative_to(root).as_posix())
    return chosen
