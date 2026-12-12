# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Dispatch of ``aximem-admin``, the operator command line: what needs the Qdrant key.

``main.cli`` routes here when argv[0] is in ``ADMIN_KNOWN``; anything else is the legacy
launcher. The tool commands (``tools``, ``call``, ``memory``) always run in process on a
``LocalExecutor``: there is no ``--server`` and no ``--local``, and the way to work against a
running server is the ``aximem`` client.
"""
import argparse
import asyncio
from collections.abc import Callable, Coroutine
from typing import Any

from app.protocols.executor import ToolExecutor
from app.routes.cli.parser import OPERATOR_VERBS, build_admin_parser, run_tool_command


async def open_local_executor(_args: argparse.Namespace) -> ToolExecutor:
    """The in-process executor of an operator tool command."""
    from app.routes.cli.local_executor import LocalExecutor

    return await LocalExecutor.create()


def dispatch(
    argv: list[str],
    *,
    serve_runner: Callable[..., int | None],
    reembed_runner: Callable[[argparse.Namespace], Coroutine[Any, Any, None]],
) -> int | None:
    """Parse an ADMIN_KNOWN-subcommand argv and route it to the injected runners."""
    args = build_admin_parser().parse_args(argv)

    if args.command == "serve":
        return serve_runner(transport=args.transport, host=args.host, port=args.port)
    if args.command == "re-embed":
        return asyncio.run(reembed_runner(args))
    if args.command in OPERATOR_VERBS:  # what is left: backup, restore, export, import, check
        from app.routes.cli.operator_commands import run_operator_command

        return asyncio.run(run_operator_command(args))
    # The subparsers are required and ADMIN_KNOWN lists every one: tools, call, memory are left
    return asyncio.run(run_tool_command(args, open_local_executor))
