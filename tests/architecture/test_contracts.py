# SPDX-FileCopyrightText: 2025 Scott Raisbeck
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only AND MIT

"""Prove the configured import rules using isolated packages and the real checker."""

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import grimp
import pytest

ROOT = Path(__file__).resolve().parents[2]
CASES = [
    ("foundation", "app.models.memory_models", "app.services.memory_service"),
    ("services", "app.services.re_embedding_service", "app.repositories.provider"),
    ("repositories", "app.repositories.provider", "app.services.memory_service"),
    ("external", "app.services.re_embedding_service", "subprocess"),
    ("external", "app.services.memory_service", "qdrant_client"),
    ("qdrant", "app.repositories.qdrant.memory_reads", "qdrant_client"),
    ("qdrant", "app.routes.api.memories", "qdrant_client"),
    ("infisical", "app.services.memory_service", "infisical_sdk"),
    ("metrics", "app.services.memory_service", "prometheus_client"),
    ("metrics", "app.repositories.qdrant.memory_search", "prometheus_client"),
    ("metrics", "app.routes.api.access", "prometheus_client"),
    ("routes", "app.routes.mcp.handler", "app.repositories.provider"),
    ("cli", "app.routes.cli.handler", "app.repositories.provider"),
    ("cli", "app.routes.cli.handler", "app.bootstrap"),
    ("cli-client", "app.routes.cli.client", "app.bootstrap"),
    ("cli-client", "app.routes.cli.client", "app.routes.cli.local_executor"),
    ("cli-client", "app.routes.cli.client", "app.routes.cli.operator_commands"),
    ("cli-client", "app.routes.cli.client", "app.routes.cli.admin"),
    ("cli-client", "app.routes.cli.client", "app.repositories.provider"),
    ("cli-client", "app.routes.cli.client", "qdrant_client"),
]


def configuration():
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["importlinter"]


def write_module(root, name, code=""):
    """Use packages throughout so Grimp sees every fixture module."""
    directory = root
    for part in name.split("."):
        directory /= part
        directory.mkdir(exist_ok=True)
        (directory / "__init__.py").touch()
    (directory / "__init__.py").write_text(code)


def write_config(root, options, contracts):
    lines = ["[tool.importlinter]"]
    lines += [f"{key} = {json.dumps(value)}" for key, value in options.items()
              if key != "contracts"]
    for contract in contracts:
        lines.append("[[tool.importlinter.contracts]]")
        lines += [f"{key} = {json.dumps(value)}" for key, value in contract.items()]
    (root / "pyproject.toml").write_text("\n".join(lines))


def write_startup(root):
    """Keep the permitted startup imports present, including both CLI exceptions."""
    write_module(root, "app.bootstrap", "import app.repositories\nimport app.services\n")
    write_module(root, "app.routes.cli.local_executor", "import app.bootstrap\n")
    write_module(root, "app.routes.cli.operator_commands", "import app.bootstrap\n")
    write_module(root, "app.routes.cli.command", "import app.routes.cli.local_executor\n")
    for allowed in ("client", "schema", "store"):
        write_module(root, f"app.repositories.qdrant.{allowed}", "import qdrant_client\n")
    write_module(root, "app.repositories.metrics.prometheus", "import prometheus_client\n")
    write_module(root, "app.repositories.infisical_secrets", "import infisical_sdk\n")


def check(root):
    result = subprocess.run(
        [sys.executable, "-c",
         "from importlinter.cli import lint_imports_command; lint_imports_command()",
         "--config", "pyproject.toml", "--no-cache", "--no-logo"],
        cwd=root, env={**os.environ, "PYTHONPATH": str(root), "NO_COLOR": "1"},
        text=True, capture_output=True, timeout=15, check=False,
    )
    return result.returncode, result.stdout + result.stderr


def write_app_tree(root, options):
    """Create every internal module that any configured contract names."""
    for configured in options["contracts"]:
        for module in configured["source_modules"] + configured["forbidden_modules"]:
            if module.startswith("app."):
                write_module(root, module)


def contract_by_id(options, contract_id):
    return next(c for c in options["contracts"] if c["id"] == contract_id)


def forbidden_import(style, bridge, target):
    """Source code that reaches ``target`` in the given style."""
    return {
        "direct": f"import {target}\n",
        "indirect": f"import {bridge}\n",
        "type_checking": (
            f"from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import {target}\n"
        ),
        "reexport": f"from {bridge} import exported\n",
        "local": f"def load():\n    import {target}\n",
    }[style]


def write_clean_fixture(root, options, source, target, bridge):
    """Lay out the permitted baseline: both endpoints, a bridge and legal startup wiring."""
    write_app_tree(root, options)
    if target.startswith("app."):
        write_module(root, target)
    write_module(root, bridge, f"import {target} as exported\n")
    write_module(root, source)
    # Legitimate startup wiring and service-to-protocol imports must remain allowed.
    write_startup(root)
    write_module(root, "app.services.allowed", "import app.protocols\n")


def assert_violation_reported(output, contract, source, target, bridge, style):
    assert f'{contract["name"]} BROKEN' in output, output
    assert source in output, output
    assert target in output, output
    if style in ("indirect", "reexport"):
        assert bridge in output, output


@pytest.mark.parametrize(("contract_id", "source", "target"), CASES, ids=[case[0] for case in CASES])
@pytest.mark.parametrize("style", ["direct", "indirect", "type_checking", "reexport", "local"])
def test_contract_rejects_forbidden_dependency(tmp_path, contract_id, source, target, style):
    options = configuration()
    contract = contract_by_id(options, contract_id)
    # This intermediary sits outside both endpoints and every restricted source area.
    bridge = "app.boundary_probe.bridge"
    write_clean_fixture(tmp_path, options, source, target, bridge)

    write_config(tmp_path, options, [contract])
    status, output = check(tmp_path)
    assert status == 0, output

    write_module(tmp_path, source, forbidden_import(style, bridge, target))
    # Isolate each contract because several production rules intentionally overlap.
    write_config(tmp_path, options, [])
    status, output = check(tmp_path)
    # import-linter 2.16 refuses a configuration with no contract (exit 1); before it passed with 0.
    # Either way the planted import is not reported while no contract looks at it.
    assert status == 1, output
    assert "No contracts found" in output, output
    assert "BROKEN" not in output, output

    write_config(tmp_path, options, [contract])
    status, output = check(tmp_path)
    assert status == 1, output
    assert_violation_reported(output, contract, source, target, bridge, style)

    write_module(tmp_path, source)
    status, output = check(tmp_path)
    assert status == 0, output


@pytest.mark.parametrize("startup_module", ["local_executor", "operator_commands"])
def test_http_cannot_reach_bootstrap_through_cli(tmp_path, startup_module):
    options = configuration()
    write_app_tree(tmp_path, options)
    write_startup(tmp_path)
    write_module(tmp_path, "app.routes.mcp.handler")
    write_config(tmp_path, options, options["contracts"])
    status, output = check(tmp_path)
    assert status == 0, output

    startup = f"app.routes.cli.{startup_module}"
    write_module(tmp_path, "app.routes.mcp.handler", f"import {startup}\n")
    status, output = check(tmp_path)
    assert status == 1, output
    assert "HTTP and MCP handlers use services instead of repositories or bootstrap BROKEN" in output
    assert "app.routes.mcp.handler" in output
    assert startup in output
    assert "app.bootstrap" in output


def test_every_app_file_is_visible_to_checker():
    graph = grimp.build_graph("app", cache_dir=None)
    expected = set()
    for path in (ROOT / "app").rglob("*.py"):
        parts = list(path.relative_to(ROOT).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        expected.add(".".join(parts))
    assert expected <= graph.modules, f"Unscanned modules: {sorted(expected - graph.modules)}"
    internal_targets = {
        name for contract in configuration()["contracts"]
        for name in contract["forbidden_modules"] if name.startswith("app.")
    }
    assert internal_targets <= graph.modules, (
        f"Unknown forbidden modules: {sorted(internal_targets - graph.modules)}"
    )


def test_repository_obeys_contracts():
    status, output = check(ROOT)
    assert status == 0, output
