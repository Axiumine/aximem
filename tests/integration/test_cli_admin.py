# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Integration tests for the tool commands of ``aximem-admin``, which run in process (docs/dev/cli_plan.md, "Two CLIs").

``admin.dispatch`` hands ``tools``, ``call`` and ``memory`` to the in-process executor: the real composition root over a
real Qdrant node and the real TensorRT models, with no server in between. Each case drives the dispatch as ``main.cli``
does and reads what the command prints.
"""
import json

import pytest

from app.config.settings import settings
from app.routes.cli import admin


@pytest.fixture(autouse=True)
def operator_line(runtime_settings, monkeypatch):
    """The operator line against the test node, with a server configured that must never be asked."""
    monkeypatch.setattr(settings, "AXIMEM_SERVER", "http://127.0.0.1:9/mcp")
    monkeypatch.delenv("AXIMEM_TOKEN", raising=False)


def run(argv):
    return admin.dispatch(argv, serve_runner=None, reembed_runner=None)


def test_tools_list_runs_in_process_and_prints_the_tools_as_json(capsys):
    assert run(["tools", "list", "--json"]) == 0

    captured = capsys.readouterr()
    assert "memory" in json.loads(captured.out)["tools_by_category"]
    assert captured.err == ""


def test_call_and_memory_commands_work_on_the_same_data_in_process(capsys):
    arguments = {
        "title": "Operator line memory",
        "content": "Saved by aximem-admin call and read back by aximem-admin memory, with no server in between",
        "context": "Proving that the tool commands of the operator line run in process",
        "keywords": ["operator", "admin"],
        "tags": ["testing"],
        "importance": 6,
    }
    assert run(["call", "create_memory", "--args", json.dumps(arguments), "--json"]) == 0
    memory_id = json.loads(capsys.readouterr().out)["id"]

    assert run(["memory", "get", memory_id]) == 0
    assert f"Memory {memory_id}: Operator line memory" in capsys.readouterr().out

    assert run(["memory", "recent", "-n", "5"]) == 0
    assert f"Operator line memory  (memory {memory_id})" in capsys.readouterr().out

    assert run(["tools", "info", "query_memory", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["name"] == "query_memory"


def test_an_unknown_tool_is_exit_code_1_with_the_error_on_stderr(capsys):
    assert run(["call", "no_such_tool", "--args", "{}"]) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Tool 'no_such_tool' not found in registry" in captured.err
