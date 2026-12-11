# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Entry point of ``aximem``, the client command line: it reaches the data through a server only.

This module, and everything it imports, has no path to Qdrant, to the TensorRT models or to
the operator commands (``main``, ``app.bootstrap``, ``app.routes.cli.local_executor``,
``app.routes.cli.operator_commands`` and ``app.repositories``): the ``cli-client``
import-linter contract in ``pyproject.toml`` proves it. With no server set the client ends
with exit code 1 and never falls back to a local run. The commands that need the Qdrant key
moved to ``aximem-admin`` (``main.cli``); the client refuses them with a hint and exit code 2.
"""
import argparse
import asyncio
import sys

from app.protocols.executor import ToolExecutor
from app.routes.cli.parser import (
    LEGACY_FLAGS,
    OPERATOR_VERBS,
    build_client_parser,
    run_auth_command,
    run_tool_command,
)
from app.routes.cli.remote_executor import (
    RemoteExecutor,
    bearer_token_from_env,
    resolve_server,
)

# Exit code of a command that moved to the operator command line (that of a usage error).
MOVED_EXIT_CODE = 2


def moved_hint(argv: list[str]) -> str | None:
    """The line to print when argv starts with an operator verb or a legacy launcher flag.

    Nothing runs: there is no alias that still serves the old spelling.
    """
    name = argv[0].partition("=")[0]  # `--transport=http` is the flag `--transport`
    verb = name if name in OPERATOR_VERBS else LEGACY_FLAGS.get(name)
    if verb is None:
        return None
    return f"Error: `aximem {name}` moved to `aximem-admin {verb}`"


async def open_remote_executor(args: argparse.Namespace) -> ToolExecutor:
    """The executor of a client command, on the server of ``--server`` or ``AXIMEM_SERVER``.

    ``AXIMEM_TOKEN`` is the bearer token; it is read from the shell environment only, which is
    deliberately kept out of config files.
    """
    server = resolve_server(getattr(args, "server", None))
    return RemoteExecutor(server, token=bearer_token_from_env())


def dispatch(argv: list[str]) -> int:
    """Run one client command; a bare invocation prints the help, a moved command is refused."""
    parser = build_client_parser()
    if not argv:
        parser.print_help()
        return 0
    if (hint := moved_hint(argv)) is not None:
        print(hint, file=sys.stderr)
        return MOVED_EXIT_CODE
    args = parser.parse_args(argv)
    if args.command == "auth":
        return asyncio.run(run_auth_command(args))
    return asyncio.run(run_tool_command(args, open_remote_executor))


def cli() -> int:
    """Console-script entry point of ``aximem``."""
    return dispatch(sys.argv[1:])
