# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The ``aximem`` client has no path to Qdrant, the models or the operator commands, proved on what it really loads.

``pyproject.toml`` holds an import-linter contract (``cli-client``) for the modules that the client imports. It cannot
name ``main`` (a module, not a package), and a static graph says what the code may import, not what a run does import.
So each case here starts a fresh interpreter, runs one client command through the real entry point and lists the modules
that the process loaded: none of the operator side may be among them. A control starts the operator entry in the same
way and finds them, so the check cannot pass by looking for nothing.
"""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# The operator side of the split, and what reaches Qdrant and the models: a module is forbidden when it is one of these
# or lives under one of these packages.
FORBIDDEN = (
    "main",
    "app.bootstrap",
    "app.routes.cli.admin",
    "app.routes.cli.local_executor",
    "app.routes.cli.operator_commands",
    "app.repositories",
    "app.services",
    "qdrant_client",
    "tensorrt",
    "onnxruntime",
    "torch",
)

RUN = textwrap.dedent(
    """
    import json, sys
    entry, *argv = sys.argv[1:]
    sys.argv = [entry, *argv]
    if entry == "aximem":
        from app.routes.cli.client import cli
    else:
        from main import cli
    try:
        code = cli()
    except SystemExit as stop:
        code = stop.code
    print(json.dumps({"code": code, "modules": sorted(sys.modules)}), file=sys.stderr)
    """,
)


def _loaded(tmp_path: Path, entry: str, *argv: str) -> tuple[int | None, set[str]]:
    """Run ``entry argv`` in a child interpreter with no server set; the exit code and the modules that it loaded."""
    environment = {
        name: value for name, value in os.environ.items() if not name.upper().startswith(("AXIMEM_", "QDRANT_"))
    }
    result = subprocess.run(  # noqa: S603 - this interpreter and a script written above, no shell
        [sys.executable, "-c", RUN, entry, *argv],
        cwd=tmp_path,
        env={
            **environment,
            "PYTHONPATH": str(_PROJECT_ROOT),
            "HOME": str(tmp_path / "home"),
            "XDG_CONFIG_HOME": str(tmp_path / "config"),
            "QDRANT_URL": "http://127.0.0.1:9",
        },
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    report = json.loads(result.stderr.strip().splitlines()[-1])
    return report["code"], set(report["modules"])


def _forbidden(modules: set[str]) -> list[str]:
    return sorted(name for name in modules if any(name == bad or name.startswith(bad + ".") for bad in FORBIDDEN))


@pytest.mark.parametrize(
    ("argv", "code"),
    [
        (["tools", "list"], 1),  # no server: the login line
        (["memory", "recent", "--json"], 1),
        (["auth", "status"], 1),
        (["backup"], 2),  # moved to aximem-admin
        (["--re-embed"], 2),
        ([], 0),  # the help
        (["--help"], 0),
        (["call", "x", "--local"], 2),  # an unknown flag
    ],
    ids=lambda value: " ".join(value) if isinstance(value, list) else None,
)
def test_a_client_command_never_loads_the_operator_side_nor_qdrant_nor_the_models(tmp_path, argv, code):
    exit_code, modules = _loaded(tmp_path, "aximem", *argv)

    assert exit_code == code
    assert "app.routes.cli.client" in modules  # the run is the client's, so an empty list below means something
    assert _forbidden(modules) == []


def test_the_operator_entry_loads_them_which_is_what_the_check_looks_for(tmp_path):
    exit_code, modules = _loaded(tmp_path, "aximem-admin", "--version")

    assert exit_code == 0
    assert {"main", "app.bootstrap"} <= set(_forbidden(modules))
