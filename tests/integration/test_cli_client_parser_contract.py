# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Integration tests for the command tree of ``aximem``, the client: help text, defaults and usage errors.

The parser is what `aximem --help`, a shell completion and a script read, so the help of every command, the
value every option takes when it is left out, the names the parsed values arrive under and the usage errors are
fixed here. Nothing is stubbed: the tree is built by the production ``build_client_parser``; the terminal is made wide
and colourless so that the help is the same on every machine. The verbs of the operator line are not in this tree:
``aximem`` refuses them (``test_cli_client.py``).
"""
from uuid import UUID

import pytest

from app.routes.cli.parser import build_client_parser
from app.version import get_version

MEMORY_ID = "0b0a5a3e-6f4f-4a36-9d0e-5f3bd6c1a001"

HELP = {
    (): """usage: aximem [-h] [--version] {tools,call,memory,auth} ...

Aximem client - memory commands that go through an Aximem server

positional arguments:
  {tools,call,memory,auth}
    tools               Inspect the available Aximem tools
    call                Execute any Aximem tool by name
    memory              Curated memory commands
    auth                Connect to a remote deployment

options:
  -h, --help            show this help message and exit
  --version             show program's version number and exit
""",
    ("tools",): """usage: aximem tools [-h] {list,info} ...

positional arguments:
  {list,info}
    list       List available tools grouped by category
    info       Show detailed documentation and schema for a tool

options:
  -h, --help   show this help message and exit
""",
    ("tools", "list"): """usage: aximem tools list [-h] [--json] [--server URL] [--category CATEGORY]

options:
  -h, --help           show this help message and exit
  --json               Emit machine-readable JSON (errors become {"error": ...} on stderr)
  --server URL         Execute against a remote Aximem deployment (beats AXIMEM_SERVER)
  --category CATEGORY  Filter by tool category (e.g. memory, linking)
""",
    ("tools", "info"): """usage: aximem tools info [-h] [--json] [--server URL] tool

positional arguments:
  tool          Tool name

options:
  -h, --help    show this help message and exit
  --json        Emit machine-readable JSON (errors become {"error": ...} on stderr)
  --server URL  Execute against a remote Aximem deployment (beats AXIMEM_SERVER)
""",
    ("call",): """usage: aximem call [-h] [--json] [--server URL] [--args ARGS] tool

positional arguments:
  tool          Tool name

options:
  -h, --help    show this help message and exit
  --json        Emit machine-readable JSON (errors become {"error": ...} on stderr)
  --server URL  Execute against a remote Aximem deployment (beats AXIMEM_SERVER)
  --args ARGS   Tool arguments as a JSON object
""",
    ("memory",): """usage: aximem memory [-h] {search,save,get,recent} ...

positional arguments:
  {search,save,get,recent}
    search              Semantic search across memories
    save                Save a new memory
    get                 Show a memory by id
    recent              Show the newest memories

options:
  -h, --help            show this help message and exit
""",
    ("memory", "search"): """usage: aximem memory search [-h] [--json] [--server URL] -c CONTEXT [-n LIMIT] [-p PROJECT] query

positional arguments:
  query                 Search query

options:
  -h, --help            show this help message and exit
  --json                Emit machine-readable JSON (errors become {"error": ...} on stderr)
  --server URL          Execute against a remote Aximem deployment (beats AXIMEM_SERVER)
  -c, --context CONTEXT
                        Why you are searching (required; improves ranking)
  -n, --limit LIMIT     Maximum number of memories to return
  -p, --project PROJECT
                        Project scope (a free-form label) to search in
""",
    ("memory", "save"): """usage: aximem memory save [-h] [--json] [--server URL] --title TITLE [--importance IMPORTANCE] [-p PROJECT] content

positional arguments:
  content               Memory content

options:
  -h, --help            show this help message and exit
  --json                Emit machine-readable JSON (errors become {"error": ...} on stderr)
  --server URL          Execute against a remote Aximem deployment (beats AXIMEM_SERVER)
  --title TITLE         Short scannable title
  --importance IMPORTANCE
                        Importance 1-10 (default: 5)
  -p, --project PROJECT
                        Project scope (a free-form label) to save the memory in
""",  # noqa: E501 - the expected CLI help text, pinned character for character
    ("memory", "get"): """usage: aximem memory get [-h] [--json] [--server URL] memory_id

positional arguments:
  memory_id     Memory id

options:
  -h, --help    show this help message and exit
  --json        Emit machine-readable JSON (errors become {"error": ...} on stderr)
  --server URL  Execute against a remote Aximem deployment (beats AXIMEM_SERVER)
""",
    ("memory", "recent"): """usage: aximem memory recent [-h] [--json] [--server URL] [-n LIMIT] [-p PROJECT]

options:
  -h, --help            show this help message and exit
  --json                Emit machine-readable JSON (errors become {"error": ...} on stderr)
  --server URL          Execute against a remote Aximem deployment (beats AXIMEM_SERVER)
  -n, --limit LIMIT     Number of memories to show (default: 10)
  -p, --project PROJECT
                        Project scope (a free-form label) to list
""",
    ("auth",): """usage: aximem auth [-h] {login,status} ...

positional arguments:
  {login,status}
    login         Check the connection (with AXIMEM_TOKEN, if set); saves AXIMEM_SERVER to the user config
    status        Show the active server and prove the credentials work

options:
  -h, --help      show this help message and exit
""",
    ("auth", "login"): """usage: aximem auth login [-h] --server URL

options:
  -h, --help    show this help message and exit
  --server URL  Server URL
""",
    ("auth", "status"): """usage: aximem auth status [-h]

options:
  -h, --help  show this help message and exit
""",
}

OUTPUT_DEFAULTS = {"json": False, "server": None}


@pytest.fixture(autouse=True)
def plain_wide_terminal(monkeypatch):
    """A terminal that neither wraps the help nor colours it."""
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("FORCE_COLOR", raising=False)


def _parse_error(argv, capsys) -> tuple[int, str]:
    with pytest.raises(SystemExit) as excinfo:
        build_client_parser().parse_args(argv)
    return excinfo.value.code, capsys.readouterr().err


@pytest.mark.parametrize("path", list(HELP), ids=[" ".join(path) or "aximem" for path in HELP])
def test_help_of_every_command_is_the_documented_text(path, capsys):
    with pytest.raises(SystemExit) as excinfo:
        build_client_parser().parse_args([*path, "--help"])

    assert excinfo.value.code == 0
    assert capsys.readouterr().out == HELP[path]


def test_version_flag_prints_the_program_name_and_version(capsys):
    with pytest.raises(SystemExit) as excinfo:
        build_client_parser().parse_args(["--version"])

    assert excinfo.value.code == 0
    assert capsys.readouterr().out == f"aximem {get_version()}\n"


def test_the_commands_of_the_tree_are_exactly_the_four_of_the_client():
    top_level = HELP[()].split("positional arguments:\n  {")[1].split("}")[0].split(",")
    choices = build_client_parser()._subparsers._group_actions[0].choices  # argparse exposes its sub-commands only here

    assert set(top_level) == set(choices)
    assert set(choices) == {"tools", "call", "memory", "auth"}


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (
            ["tools", "list"],
            {"command": "tools", "tools_command": "list", **OUTPUT_DEFAULTS, "category": None},
        ),
        (
            ["tools", "list", "--json", "--server", "http://remote:8020", "--category", "memory"],
            {
                "command": "tools", "tools_command": "list", "json": True, "server": "http://remote:8020",
                "category": "memory",
            },
        ),
        (
            ["tools", "info", "query_memory"],
            {"command": "tools", "tools_command": "info", **OUTPUT_DEFAULTS, "tool": "query_memory"},
        ),
        (["call", "list_projects"], {"command": "call", **OUTPUT_DEFAULTS, "tool": "list_projects", "args": {}}),
        (
            ["call", "get_memory", "--args", '{"memory_id": "x"}', "--json"],
            {"command": "call", "json": True, "server": None, "tool": "get_memory", "args": {"memory_id": "x"}},
        ),
        (
            ["memory", "search", "needle", "-c", "why"],
            {
                "command": "memory", "memory_command": "search", **OUTPUT_DEFAULTS, "query": "needle",
                "context": "why", "limit": None, "project": None,
            },
        ),
        (
            ["memory", "search", "needle", "--context", "why", "--limit", "3", "--project", "alpha"],
            {
                "command": "memory", "memory_command": "search", **OUTPUT_DEFAULTS, "query": "needle",
                "context": "why", "limit": 3, "project": "alpha",
            },
        ),
        (
            ["memory", "search", "needle", "-c", "why", "-n", "4", "-p", "beta"],
            {
                "command": "memory", "memory_command": "search", **OUTPUT_DEFAULTS, "query": "needle",
                "context": "why", "limit": 4, "project": "beta",
            },
        ),
        (
            ["memory", "save", "the content", "--title", "A title"],
            {
                "command": "memory", "memory_command": "save", **OUTPUT_DEFAULTS, "content": "the content",
                "title": "A title", "importance": 5, "project": None,
            },
        ),
        (
            ["memory", "save", "the content", "--title", "A title", "--importance", "9", "-p", "alpha"],
            {
                "command": "memory", "memory_command": "save", **OUTPUT_DEFAULTS, "content": "the content",
                "title": "A title", "importance": 9, "project": "alpha",
            },
        ),
        (
            ["memory", "save", "the content", "--title", "A title", "--project", "beta"],
            {
                "command": "memory", "memory_command": "save", **OUTPUT_DEFAULTS, "content": "the content",
                "title": "A title", "importance": 5, "project": "beta",
            },
        ),
        (
            ["memory", "get", MEMORY_ID],
            {"command": "memory", "memory_command": "get", **OUTPUT_DEFAULTS, "memory_id": UUID(MEMORY_ID)},
        ),
        (
            ["memory", "recent"],
            {"command": "memory", "memory_command": "recent", **OUTPUT_DEFAULTS, "limit": 10, "project": None},
        ),
        (
            ["memory", "recent", "-n", "2", "-p", "alpha"],
            {"command": "memory", "memory_command": "recent", **OUTPUT_DEFAULTS, "limit": 2, "project": "alpha"},
        ),
        (
            ["memory", "recent", "--limit", "7", "--project", "beta"],
            {"command": "memory", "memory_command": "recent", **OUTPUT_DEFAULTS, "limit": 7, "project": "beta"},
        ),
        (
            ["auth", "login", "--server", "http://remote:8020"],
            {"command": "auth", "auth_command": "login", "server": "http://remote:8020"},
        ),
        (["auth", "status"], {"command": "auth", "auth_command": "status"}),
    ],
)
def test_parsed_arguments_carry_the_documented_names_defaults_and_types(argv, expected):
    assert vars(build_client_parser().parse_args(argv)) == expected


@pytest.mark.parametrize(
    ("argv", "problem"),
    [
        ([], "aximem: error: the following arguments are required: command"),
        (["tools"], "aximem tools: error: the following arguments are required: tools_command"),
        (["memory"], "aximem memory: error: the following arguments are required: memory_command"),
        (["auth"], "aximem auth: error: the following arguments are required: auth_command"),
        (["auth", "login"], "aximem auth login: error: the following arguments are required: --server"),
        (["memory", "search", "q"], "aximem memory search: error: the following arguments are required: -c/--context"),
        (["memory", "save", "c"], "aximem memory save: error: the following arguments are required: --title"),
        (["call"], "aximem call: error: the following arguments are required: tool"),
        (["tools", "list", "--local"], "aximem: error: unrecognized arguments: --local"),
        (["memory", "recent", "--local"], "aximem: error: unrecognized arguments: --local"),
        (
            ["memory", "get", "not-a-uuid"],
            "aximem memory get: error: argument memory_id: invalid memory id: 'not-a-uuid' (ids are UUIDs)",
        ),
        (
            ["call", "t", "--args", "not json"],
            "aximem call: error: argument --args: must be valid JSON (Expecting value: line 1 column 1 (char 0))",
        ),
        (
            ["call", "t", "--args", "[1]"],
            "aximem call: error: argument --args: must be a JSON object of tool arguments",
        ),
    ],
)
def test_a_usage_error_names_the_command_and_the_problem(argv, problem, capsys):
    code, err = _parse_error(argv, capsys)

    assert code == 2
    assert err.splitlines()[-1] == problem
    assert err.startswith("usage: aximem")
