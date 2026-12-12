# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Integration tests for ``aximem``, the client command line (docs/dev/cli_plan.md, "Two CLIs").

The client reaches the data through a server only. These tests drive the real entry point (``client.cli()``, as the
console script does) and prove what an agent that is allowed to run ``aximem`` can and cannot do: every command that
needs the Qdrant key was moved to ``aximem-admin`` and is refused with a hint, ``--local`` is gone, and with no server set
the client says how to set one and never falls back to Qdrant (the Qdrant URL of the settings points at a closed port
in these tests, so a fallback would show as a connection error). The one external boundary, the fastmcp client that
talks HTTP, is replaced with a recording stub where a server has to answer.
"""
import argparse
import re
import sys

import pytest

from app.config.settings import settings
from app.routes.cli import auth_commands, client, remote_executor
from app.routes.cli.parser import build_client_parser

CLOSED_PORT_QDRANT = "http://127.0.0.1:9"
LOGIN_LINE = "Error: no server set: run `aximem auth login --server URL` (or set AXIMEM_SERVER, or pass --server)"
OPERATOR_WORDS = re.compile(r"\b(serve|re-embed|backup|restore|export|import|qdrant-check|aximem-admin|--local)\b")


@pytest.fixture(autouse=True)
def client_without_a_server(monkeypatch, tmp_path):
    """No server in the settings, no token, a working directory without a settings file, and Qdrant at a closed port."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings, "AXIMEM_SERVER", "")
    monkeypatch.setattr(settings, "QDRANT_URL", CLOSED_PORT_QDRANT)
    monkeypatch.delenv("AXIMEM_TOKEN", raising=False)
    monkeypatch.setenv("COLUMNS", "200")  # the help is neither wrapped nor coloured, whatever the terminal
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("FORCE_COLOR", raising=False)


def invoke(monkeypatch, capsys, argv):
    monkeypatch.setattr(sys, "argv", ["aximem", *argv])
    code = client.cli()
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# ---- the commands that moved ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "verb"),
    [
        (["serve"], "serve"),
        (["serve", "--transport", "http", "--port", "9000"], "serve"),
        (["re-embed"], "re-embed"),
        (["re-embed", "--dry-run"], "re-embed"),
        (["backup"], "backup"),
        (["backup", "--force"], "backup"),
        (["restore", "set-1", "--yes"], "restore"),
        (["export", "out.jsonl"], "export"),
        (["import", "in.jsonl"], "import"),
        (["qdrant-check"], "qdrant-check"),
        (["--transport", "http"], "serve"),
        (["--transport=http"], "serve"),
        (["--host", "192.0.2.7"], "serve"),
        (["--port", "9000"], "serve"),
        (["--re-embed"], "re-embed"),
        (["--batch-size", "5"], "re-embed"),
        (["--dry-run"], "re-embed"),
    ],
    ids=lambda value: " ".join(value) if isinstance(value, list) else value,
)
def test_a_command_that_moved_to_the_operator_line_is_refused_with_the_hint_and_exit_code_2(monkeypatch, capsys, argv, verb):
    code, out, err = invoke(monkeypatch, capsys, argv)

    assert code == 2
    assert out == ""
    assert err == f"Error: `aximem {argv[0].partition('=')[0]}` moved to `aximem-admin {verb}`\n"


def test_a_moved_command_runs_nothing_and_needs_no_server(monkeypatch, capsys):
    """Not even the server of the settings is asked: the refusal comes before any executor is built."""
    monkeypatch.setattr(settings, "AXIMEM_SERVER", "http://127.0.0.1:9/mcp")
    monkeypatch.setattr(remote_executor, "_default_client_factory", lambda url, token: pytest.fail("a server was asked"))

    code, out, err = invoke(monkeypatch, capsys, ["backup"])

    assert (code, out) == (2, "")
    assert "moved to `aximem-admin backup`" in err


def test_local_is_an_unknown_flag_of_every_tool_command(monkeypatch, capsys):
    for argv in (["tools", "list"], ["call", "list_projects"], ["memory", "recent"]):
        with pytest.raises(SystemExit) as excinfo:
            invoke(monkeypatch, capsys, [*argv, "--local"])

        assert excinfo.value.code == 2
        assert "unrecognized arguments: --local" in capsys.readouterr().err


def _helps(parser):
    """The help of a parser and of every command under it."""
    yield parser.format_help()
    for action in parser._actions:  # argparse exposes its sub-commands only here
        if isinstance(action, argparse._SubParsersAction):
            for child in action.choices.values():
                yield from _helps(child)


def test_the_help_of_the_client_names_no_operator_command():
    helps = list(_helps(build_client_parser()))

    assert len(helps) == 13  # the client, tools and its 2, call, memory and its 4, auth and its 2
    assert [word for text in helps for word in OPERATOR_WORDS.findall(text)] == []


# ---- bare invocation ------------------------------------------------------------------------------------------


def test_bare_aximem_prints_the_help_and_starts_nothing(monkeypatch, capsys):
    code, out, err = invoke(monkeypatch, capsys, [])

    assert code == 0
    assert err == ""
    assert out == build_client_parser().format_help()
    assert out.startswith("usage: aximem [-h] [--version] {tools,call,memory,auth} ...")
    assert OPERATOR_WORDS.findall(out) == []


# ---- no server -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        ["tools", "list"],
        ["tools", "info", "query_memory"],
        ["call", "list_projects"],
        ["memory", "recent"],
        ["memory", "search", "q", "-c", "why"],
        ["memory", "save", "body", "--title", "T"],
        ["memory", "get", "0b0a5a3e-6f4f-4a36-9d0e-5f3bd6c1a001"],
        ["auth", "status"],
    ],
    ids=lambda argv: " ".join(argv[:2]),
)
def test_with_no_server_the_client_ends_with_exit_code_1_and_the_login_line_not_a_connection_error(monkeypatch, capsys, argv):
    code, out, err = invoke(monkeypatch, capsys, argv)

    assert code == 1
    assert out == ""
    assert err == LOGIN_LINE + "\n"  # one line; a fallback to the closed Qdrant port would say something else


@pytest.mark.parametrize("argv", [["tools", "list"], ["call", "list_projects"], ["memory", "recent"]], ids=lambda argv: argv[0])
def test_with_no_server_and_json_the_error_is_one_json_object_on_stderr(monkeypatch, capsys, argv):
    code, out, err = invoke(monkeypatch, capsys, [*argv, "--json"])

    assert code == 1
    assert out == ""
    assert err == '{"error": "' + LOGIN_LINE.removeprefix("Error: ") + '"}\n'


def test_the_login_line_is_the_only_thing_a_client_without_a_server_prints_even_when_the_token_is_set(monkeypatch, capsys):
    monkeypatch.setenv("AXIMEM_TOKEN", "a-token-that-must-go-nowhere")

    code, out, err = invoke(monkeypatch, capsys, ["tools", "list"])

    assert (code, out, err) == (1, "", LOGIN_LINE + "\n")


# ---- with a server --------------------------------------------------------------------------------------------


class StubResult:
    def __init__(self, data):
        self.data = data
        self.content = []


class StubClient:
    """Stands in for fastmcp.Client: records the tool calls and answers with a canned payload."""

    def __init__(self, response):
        self.calls = []
        self.closed = False
        self._response = response

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        return StubResult(self._response)

    async def close(self):
        self.closed = True


def test_with_a_server_the_answer_comes_from_the_server_while_qdrant_is_at_a_closed_port(monkeypatch, capsys):
    answer = StubClient({"memories": [{"id": 4, "title": "First", "importance": 8}]})
    monkeypatch.setattr(remote_executor, "_default_client_factory", lambda url, token: answer)

    code, out, err = invoke(monkeypatch, capsys, ["memory", "recent", "--server", "http://remote:8020"])

    assert (code, err) == (0, "")
    assert out == "#1  [8]  First  (memory 4)\n"
    assert [name for name, _ in answer.calls] == ["execute_aximem_tool"]
    assert answer.closed


def test_the_server_of_the_settings_is_used_when_no_flag_is_given_and_the_flag_beats_it(monkeypatch, capsys):
    urls = []

    def factory(url, token):
        urls.append(url)
        return StubClient({"tools_by_category": {}})

    monkeypatch.setattr(remote_executor, "_default_client_factory", factory)
    monkeypatch.setattr(settings, "AXIMEM_SERVER", "http://from-settings:1")

    assert invoke(monkeypatch, capsys, ["tools", "list"])[0] == 0
    assert invoke(monkeypatch, capsys, ["tools", "list", "--server", "http://from-flag:2"])[0] == 0

    assert urls == ["http://from-settings:1/mcp", "http://from-flag:2/mcp"]


def test_auth_subcommands_route_and_propagate_exit_codes(monkeypatch, capsys):
    calls = {}

    async def fake_login(server):
        calls["login"] = server
        return 0

    async def fake_status():
        calls["status"] = True
        return 1

    monkeypatch.setattr(auth_commands, "login", fake_login)
    monkeypatch.setattr(auth_commands, "status", fake_status)

    assert invoke(monkeypatch, capsys, ["auth", "login", "--server", "http://remote:8020"])[0] == 0
    assert calls["login"] == "http://remote:8020"
    assert invoke(monkeypatch, capsys, ["auth", "status"])[0] == 1
    assert not hasattr(auth_commands, "logout")


def test_auth_login_needs_a_server_given_on_the_command_line(monkeypatch, capsys):
    with pytest.raises(SystemExit) as excinfo:
        invoke(monkeypatch, capsys, ["auth", "login"])

    assert excinfo.value.code == 2
    assert "the following arguments are required: --server" in capsys.readouterr().err
