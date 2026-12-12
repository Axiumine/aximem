# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Integration tests for how the CLI parsers validate the ``call --args`` option.

``aximem call <tool> --args <json>`` (and ``aximem-admin call``) takes the tool arguments as one
JSON object; anything else is a usage error (exit code 2, message on stderr) before any tool runs.
"""
import pytest

from app.routes.cli.parser import build_admin_parser, build_client_parser


@pytest.fixture(params=[build_client_parser, build_admin_parser], ids=["aximem", "aximem-admin"])
def build_parser(request):
    """The parser of each command line: both carry the same ``call``."""
    return request.param


def test_args_option_parses_a_json_object_into_tool_arguments(build_parser):
    args = build_parser().parse_args(["call", "create_memory", "--args", '{"title": "hi", "n": 3}'])

    assert args.tool == "create_memory"
    assert args.args == {"title": "hi", "n": 3}


def test_args_option_defaults_to_no_arguments(build_parser):
    args = build_parser().parse_args(["call", "list_projects"])

    assert args.args == {}


@pytest.mark.parametrize(
    ("raw", "expected_message"),
    [
        ("not json", "must be valid JSON (Expecting value"),
        ('{"title": ', "must be valid JSON (Expecting value"),
        ("[1, 2]", "must be a JSON object of tool arguments"),
        ('"a string"', "must be a JSON object of tool arguments"),
        ("3", "must be a JSON object of tool arguments"),
        ("null", "must be a JSON object of tool arguments"),
    ],
)
def test_args_option_rejects_anything_but_a_json_object(build_parser, raw, expected_message, capsys):
    with pytest.raises(SystemExit) as excinfo:
        build_parser().parse_args(["call", "create_memory", "--args", raw])

    assert excinfo.value.code == 2
    assert f"argument --args: {expected_message}" in capsys.readouterr().err
