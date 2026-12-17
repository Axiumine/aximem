# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The code-caps gate: size caps on every Python file, held to a baseline that only goes down.

    python3 scripts/check_code_caps.py                    # check; exit 1 on a new or grown one
    python3 scripts/check_code_caps.py --update-baseline  # rewrite it; refuses new or grown entries
    python3 scripts/check_code_caps.py --update-baseline --allow-growth

It reads every ``*.py`` file that git tracks (``git ls-files``) except the generated
``app/_version.py``, parses it with ``ast`` and measures five caps:

    file        500 lines
    function    50 lines (``def`` line to last line; a method or nested function counts on its own)
    class       300 lines
    params      4 parameters of one function (``*args``, ``**kwargs`` and keyword-only ones count;
                a first ``self`` or ``cls`` does not)
    nesting     4 levels of blocks in one function (if, for, while, try, with, match and their async
                forms). The statements of the function body are at depth 0, so the first ``if`` is
                depth 1. An ``elif`` stays on the level of its ``if``. A nested ``def`` or ``class``
                starts its own count.

A violation is keyed by the path, the cap and the qualified name, and the baseline
(``.code-caps-baseline.json``) stores its measured value. The check fails for a violation that the
baseline does not hold and for one whose value grew. One that shrank or is gone passes, and the run
says that the baseline can be tightened. ``--update-baseline`` writes what the tree holds now and
refuses to add or grow an entry unless ``--allow-growth`` is given too, so the baseline only
ratchets down.

Standard library only: the workflows run it before anything is installed.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess  # nosec B404 - runs git with a fixed argv list, never a shell
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE_FILE = ".code-caps-baseline.json"
CAPS = {"file": 500, "function": 50, "class": 300, "params": 4, "nesting": 4}
# Generated at build time (hatch-vcs), not written by hand
SKIPPED = frozenset({"app/_version.py"})
MODULE = "<module>"
SELF_NAMES = ("self", "cls")
HINT = "baseline can be tightened: run --update-baseline"
BLOCKS = (
    ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.TryStar,
    ast.With, ast.AsyncWith, ast.Match,
)
FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef
DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


class CapsError(Exception):
    """A problem that ends the run with a message: git fails, a file or the baseline is bad."""


@dataclass(frozen=True)
class Offence:
    """One measured value over its cap."""

    path: str
    line: int
    kind: str
    name: str
    value: int

    @property
    def key(self) -> str:
        return f"{self.path}::{self.kind}::{self.name}"

    @property
    def order(self) -> tuple[str, int, str, str]:
        return self.path, self.line, self.kind, self.name


@dataclass(frozen=True)
class Finding:
    """An offence that the baseline does not allow, with its value there (none: not in it)."""

    offence: Offence
    allowed: int | None

    def describe(self) -> str:
        offence = self.offence
        baseline = "none" if self.allowed is None else str(self.allowed)
        where = f"{offence.path}:{offence.line}: {offence.kind} {offence.name}"
        return f"{where} {offence.value} > {CAPS[offence.kind]} (baseline {baseline})"


# --- measuring ---------------------------------------------------------------------------------


def line_count(text: str) -> int:
    """The lines of a file as an editor counts them: only a newline ends one (no form feed does)."""
    return text.count("\n") + (1 if text and not text.endswith("\n") else 0)


def span(node: ast.stmt) -> int:
    """The lines from the first line of a definition (its ``def`` or ``class`` line) to its last."""
    return (node.end_lineno or node.lineno) - node.lineno + 1


def parameter_count(args: ast.arguments) -> int:
    """All parameters of a function, a leading ``self`` or ``cls`` excepted."""
    positional = [argument.arg for argument in (*args.posonlyargs, *args.args)]
    leading = 1 if positional and positional[0] in SELF_NAMES else 0
    extra = (args.vararg is not None) + (args.kwarg is not None)
    return len(positional) - leading + len(args.kwonlyargs) + extra


def bodies(node: ast.AST) -> Iterator[list[ast.stmt]]:
    """The statement lists of a compound statement: body, else, finally, handlers, cases."""
    for field in ("body", "orelse", "finalbody"):
        yield getattr(node, field, [])
    for handler in getattr(node, "handlers", []):
        yield handler.body
    for case in getattr(node, "cases", []):
        yield case.body


def is_elif(stmt: ast.stmt, body: list[ast.stmt]) -> bool:
    """Whether ``body`` is the ``elif`` of ``stmt``: an ``if`` alone in the else, same column.

    An ``if`` under ``else:`` starts further right.
    """
    return (
        isinstance(stmt, ast.If)
        and body is stmt.orelse
        and len(body) == 1
        and isinstance(body[0], ast.If)
        and body[0].col_offset == stmt.col_offset
    )


def inner_depth(stmt: ast.stmt) -> int:
    """The deepest block inside a compound statement, counted from the level of the statement."""
    deepest = 0
    for body in bodies(stmt):
        depths = [inner_depth(body[0])] if is_elif(stmt, body) else map(block_depth, body)
        deepest = max([deepest, *depths])
    return deepest


def block_depth(stmt: ast.stmt) -> int:
    """0 for a statement that is no block (a def or class counts alone), else 1 + its content."""
    return 1 + inner_depth(stmt) if isinstance(stmt, BLOCKS) else 0


def nesting(node: FunctionNode) -> int:
    return max(map(block_depth, node.body), default=0)


def definitions(node: ast.AST, prefix: str) -> Iterator[tuple[str, FunctionNode | ast.ClassDef]]:
    """Every function, method and class under ``node`` with its dotted name, nested ones too."""
    for body in bodies(node):
        for stmt in body:
            if isinstance(stmt, DEFINITIONS):
                name = prefix + stmt.name
                yield name, stmt
                yield from definitions(stmt, f"{name}.")
            else:
                yield from definitions(stmt, prefix)


def over_cap(path: str, line: int, name: str, values: dict[str, int]) -> Iterator[Offence]:
    for kind, value in values.items():
        if value > CAPS[kind]:
            yield Offence(path, line, kind, name, value)


def definition_offences(
    path: str, name: str, node: FunctionNode | ast.ClassDef,
) -> Iterator[Offence]:
    if isinstance(node, ast.ClassDef):
        yield from over_cap(path, node.lineno, name, {"class": span(node)})
    else:
        values = {
            "function": span(node),
            "params": parameter_count(node.args),
            "nesting": nesting(node),
        }
        yield from over_cap(path, node.lineno, name, values)


def parse(path: str, text: str) -> ast.Module:
    try:
        return ast.parse(text, filename=path)
    except (SyntaxError, ValueError) as error:
        raise CapsError(f"{path} cannot be parsed: {error}") from error


def file_offences(path: str, text: str) -> Iterator[Offence]:
    """Every cap that the file, or a definition in it, goes over."""
    yield from over_cap(path, 1, MODULE, {"file": line_count(text)})
    for name, node in definitions(parse(path, text), ""):
        yield from definition_offences(path, name, node)


def tracked_python_files(root: Path) -> list[str]:
    """The ``*.py`` files git tracks under ``root``, sorted, without generated or removed ones."""
    # A hook exports GIT_DIR and GIT_INDEX_FILE: they must not point git at another repository
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    argv = ["git", "-C", str(root), "ls-files", "-z", "--", "*.py"]
    try:
        done = subprocess.run(  # nosec B603  # noqa: S603 - git with fixed arguments, no shell
            argv, capture_output=True, check=False, env=environment,
        )
    except OSError as error:
        raise CapsError(f"git cannot be run: {error}") from error
    if done.returncode != 0:
        raise CapsError(f"git ls-files failed: {done.stderr.decode('utf-8', 'replace').strip()}")
    names = {name for name in done.stdout.decode("utf-8").split("\0") if name} - SKIPPED
    return sorted(name for name in names if (root / name).is_file())


def measure(root: Path) -> dict[str, Offence]:
    """The offences of the whole tree by key; of two definitions of one name the larger counts."""
    found: dict[str, Offence] = {}
    for name in tracked_python_files(root):
        for offence in file_offences(name, (root / name).read_text(encoding="utf-8")):
            held = found.get(offence.key)
            if held is None or offence.value > held.value:
                found[offence.key] = offence
    return found


# --- the baseline ------------------------------------------------------------------------------


def is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def load_baseline(root: Path, *, required: bool) -> dict[str, int]:
    """The baseline of ``root``, key to value; a missing file is an error if ``required``."""
    path = root / BASELINE_FILE
    if not path.is_file():
        if required:
            raise CapsError(f"{BASELINE_FILE} is missing: run --update-baseline --allow-growth")
        return {}
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise CapsError(f"{BASELINE_FILE} cannot be read: {error}") from error
    if not isinstance(stored, dict) or not all(map(is_count, stored.values())):
        raise CapsError(f"{BASELINE_FILE} is not a JSON object of integers by key")
    return {str(key): int(value) for key, value in stored.items()}


def write_baseline(root: Path, current: dict[str, Offence]) -> None:
    values = {key: offence.value for key, offence in current.items()}
    text = json.dumps(values, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    (root / BASELINE_FILE).write_text(text, encoding="utf-8")


# --- the ratchet -------------------------------------------------------------------------------


def regressions(current: dict[str, Offence], baseline: dict[str, int]) -> list[Finding]:
    """The offences that the baseline lacks or holds at a lower value, in report order."""
    found = [
        Finding(offence, baseline.get(key))
        for key, offence in current.items()
        if key not in baseline or offence.value > baseline[key]
    ]
    return sorted(found, key=lambda f: f.offence.order)


def tightenable(current: dict[str, Offence], baseline: dict[str, int]) -> int:
    """The entries of the baseline that the tree has fixed or has shrunk below their value."""
    return sum(
        1 for key, value in baseline.items() if key not in current or current[key].value < value
    )


def check(root: Path) -> tuple[int, str]:
    current, baseline = measure(root), load_baseline(root, required=True)
    findings = regressions(current, baseline)
    lines = [finding.describe() for finding in findings]
    if findings:
        new = sum(1 for finding in findings if finding.allowed is None)
        grown = len(findings) - new
        lines.append(f"code-caps: FAILED, {len(findings)} offences ({new} new, {grown} grown)")
    else:
        lines.append(f"code-caps: ok, {len(current)} violations, none new or grown")
    if tightenable(current, baseline):
        lines.append(HINT)
    return (1 if findings else 0), "\n".join(lines) + "\n"


def update(root: Path, *, allow_growth: bool) -> tuple[int, str]:
    current, baseline = measure(root), load_baseline(root, required=False)
    findings = regressions(current, baseline)
    if findings and not allow_growth:
        lines = [finding.describe() for finding in findings]
        lines.append(
            f"code-caps: baseline not written, {len(findings)} entries would be added or grow "
            "(--allow-growth allows it)",
        )
        return 1, "\n".join(lines) + "\n"
    write_baseline(root, current)
    return 0, f"code-caps: wrote {BASELINE_FILE} with {len(current)} entries\n"


def run(
    root: Path, *, update_baseline: bool = False, allow_growth: bool = False,
) -> tuple[int, str]:
    """The exit code and the text of one run: a check, or an update of the baseline."""
    try:
        return update(root, allow_growth=allow_growth) if update_baseline else check(root)
    except CapsError as error:
        return 1, f"code-caps: {error}\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Size caps on every tracked Python file, with a baseline that only goes down.",
    )
    parser.add_argument(
        "--update-baseline", action="store_true",
        help=f"rewrite {BASELINE_FILE} from the tree (refuses to add or grow an entry)",
    )
    parser.add_argument(
        "--allow-growth", action="store_true",
        help="with --update-baseline: also add and grow entries (the first baseline)",
    )
    parser.add_argument(
        "--root", type=Path, default=ROOT,
        help="the repository to measure (default: the one that holds this script)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.allow_growth and not args.update_baseline:
        parser.error("--allow-growth goes with --update-baseline")
    code, text = run(
        args.root, update_baseline=args.update_baseline, allow_growth=args.allow_growth,
    )
    sys.stdout.write(text)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
