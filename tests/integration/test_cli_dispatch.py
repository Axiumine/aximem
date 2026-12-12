# SPDX-FileCopyrightText: 2025 Scott Raisbeck
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only AND MIT

"""Integration tests for the dispatch of ``aximem-admin`` (docs/dev/cli_plan.md phase 2)

main.cli() must keep every documented legacy invocation working (bare -> stdio server,
--transport/--re-embed/--version flags) while routing the new subcommand spellings
(serve, re-embed) to the same runners. Runners are replaced with recording fakes so no
server or re-embed actually starts. The client commands (``auth``, ``--server``) are not
here: they belong to ``aximem`` (``test_cli_client.py``).
"""
import sys

import pytest

import main
from app.config.settings import settings
from app.version import get_version


@pytest.fixture
def recorded_runners(monkeypatch):
    """Replace the serve/re-embed runner seams with recording fakes."""
    calls = {}

    def fake_serve(transport, host, port):
        calls["serve"] = {"transport": transport, "host": host, "port": port}

    async def fake_reembed(args):
        calls["reembed"] = {"batch_size": args.batch_size, "dry_run": args.dry_run}

    monkeypatch.setattr(main, "_serve", fake_serve)
    monkeypatch.setattr(main, "_run_reembed", fake_reembed)
    return calls


def _invoke(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["aximem-admin", *argv])
    return main.cli()


def test_bare_invocation_boots_stdio_server(monkeypatch, recorded_runners):
    _invoke(monkeypatch, [])

    assert recorded_runners["serve"] == {
        "transport": "stdio",
        "host": settings.SERVER_HOST,
        "port": settings.SERVER_PORT,
    }


def test_legacy_http_flags_route_to_serve_runner(monkeypatch, recorded_runners):
    _invoke(monkeypatch, ["--transport", "http", "--port", "9000"])

    assert recorded_runners["serve"]["transport"] == "http"
    assert recorded_runners["serve"]["port"] == 9000


def test_serve_subcommand_routes_to_same_runner(monkeypatch, recorded_runners):
    _invoke(monkeypatch, ["serve", "--transport", "http"])

    assert recorded_runners["serve"]["transport"] == "http"
    assert recorded_runners["serve"]["port"] == settings.SERVER_PORT


def test_legacy_re_embed_flag_routes_to_reembed_runner(monkeypatch, recorded_runners):
    _invoke(monkeypatch, ["--re-embed", "--dry-run"])

    assert recorded_runners["reembed"] == {"batch_size": 20, "dry_run": True}
    assert "serve" not in recorded_runners


def test_re_embed_subcommand_routes_to_reembed_runner(monkeypatch, recorded_runners):
    _invoke(monkeypatch, ["re-embed", "--dry-run"])

    assert recorded_runners["reembed"] == {"batch_size": 20, "dry_run": True}
    assert "serve" not in recorded_runners


def test_re_embed_subcommand_accepts_batch_size(monkeypatch, recorded_runners):
    _invoke(monkeypatch, ["re-embed", "--batch-size", "5"])

    assert recorded_runners["reembed"] == {"batch_size": 5, "dry_run": False}


def test_version_flag_prints_version_and_exits_zero(monkeypatch, recorded_runners, capsys):
    with pytest.raises(SystemExit) as excinfo:
        _invoke(monkeypatch, ["--version"])

    assert excinfo.value.code == 0
    assert capsys.readouterr().out == f"aximem-admin {get_version()}\n"


def test_top_level_help_advertises_subcommands(monkeypatch, recorded_runners, capsys):
    """`aximem-admin --help` must reveal the subcommands, not only the legacy flags.

    --help isn't an ADMIN_KNOWN token, so it falls through to the legacy launcher; the
    launcher's epilog is the only place a bare `aximem-admin --help` can list the verbs.
    """
    with pytest.raises(SystemExit) as excinfo:
        _invoke(monkeypatch, ["--help"])

    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "Subcommands" in out
    for verb in ("memory", "tools", "call", "serve", "re-embed", "backup", "restore", "export", "import", "qdrant-check"):
        assert verb in out, verb
    assert "auth" not in out  # the client's command: `aximem auth`


def test_unknown_token_exits_with_usage_error(monkeypatch, recorded_runners, capsys):
    with pytest.raises(SystemExit) as excinfo:
        _invoke(monkeypatch, ["frobnicate"])

    assert excinfo.value.code == 2
    assert not recorded_runners


def test_serve_subcommand_defaults_to_stdio_transport(monkeypatch, recorded_runners):
    _invoke(monkeypatch, ["serve"])

    assert recorded_runners["serve"] == {
        "transport": "stdio",
        "host": settings.SERVER_HOST,
        "port": settings.SERVER_PORT,
    }


@pytest.mark.parametrize(
    "argv",
    [
        ["auth", "status"],
        ["tools", "list", "--server", "http://remote:8020"],
        ["tools", "list", "--local"],
        ["call", "list_projects", "--server", "http://remote:8020"],
        ["memory", "recent", "--local"],
    ],
)
def test_the_choice_of_a_server_is_not_a_command_of_the_operator_line(monkeypatch, recorded_runners, capsys, argv):
    """The tool commands of ``aximem-admin`` run in process: no ``--server``, no ``--local``, no ``auth``."""
    with pytest.raises(SystemExit) as excinfo:
        _invoke(monkeypatch, argv)

    assert excinfo.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err
    assert not recorded_runners
