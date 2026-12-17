# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""What the tests of the code-caps gate share: a scratch Git repository, the files written into it, and generators of code.

``tests/integration/test_quality_code_caps.py`` proves the five caps and ``test_quality_code_caps_ratchet.py`` the baseline.
"""

import json
import os
import subprocess
from pathlib import Path

from scripts import check_code_caps

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_code_caps.py"
BASELINE = check_code_caps.BASELINE_FILE
LINE = "    x = 1\n"


def indent(lines, levels=1):
    return ["    " * levels + line for line in lines]


BLOCK_TEMPLATES = {
    "if": lambda inner: ["if x:", *indent(inner)],
    "for": lambda inner: ["for _ in x:", *indent(inner)],
    "while": lambda inner: ["while x:", *indent(inner)],
    "with": lambda inner: ["with x:", *indent(inner)],
    "try": lambda inner: ["try:", *indent(inner), "except ValueError:", "    pass"],
    "match": lambda inner: ["match x:", "    case 1:", *indent(inner, 2)],
    "async for": lambda inner: ["async for _ in x:", *indent(inner)],
    "async with": lambda inner: ["async with x:", *indent(inner)],
}


def scratch_repository(path, monkeypatch):
    """A scratch Git repository at ``path``, free of the GIT_* variables that a hook exports."""
    for name in [key for key in os.environ if key.startswith("GIT_")]:
        monkeypatch.delenv(name)
    subprocess.run(["git", "init", "-q", str(path)], check=True)  # noqa: S603, S607 - test setup, no shell
    return path


def put(repo, name, text, *, track=True):
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if track:
        subprocess.run(["git", "-C", str(repo), "add", "--", name], check=True)  # noqa: S603, S607 - test setup, no shell
    return path


def values(repo):
    """What the checker measures: key to value."""
    return {key: offence.value for key, offence in check_code_caps.measure(repo).items()}


def function(length, name="f", params=""):
    """A function of exactly ``length`` lines."""
    return f"def {name}({params}):\n" + LINE * (length - 1)


def nested(block, depth):
    """A function whose body holds ``depth`` blocks of one kind, one inside the other."""
    lines = ["pass"]
    for _ in range(depth):
        lines = BLOCK_TEMPLATES[block](lines)
    keyword = "async def" if block.startswith("async") else "def"
    return f"{keyword} f(x):\n" + "\n".join(indent(lines)) + "\n"


def ifs(count, level, last="pass"):
    """``count`` ifs, one inside the other, from ``level`` indents, with ``last`` inside the innermost."""
    head = "".join("    " * (level + number) + "if x:\n" for number in range(count))
    return head + "    " * (level + count) + last + "\n"


def baseline_of(repo, entries):
    (repo / BASELINE).write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run(repo, *flags):
    return check_code_caps.run(repo, update_baseline="--update-baseline" in flags, allow_growth="--allow-growth" in flags)
