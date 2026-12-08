# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The typed FastMCP server that carries the Aximem runtime.

``main.lifespan`` builds the runtime (``app.bootstrap.build_runtime``) and attaches its
services, tool registry and scope ceiling to the server instance; HTTP routes and MCP
tools read them back from it. ``AximemMCP`` declares every attribute that is attached,
so ``mypy`` can check both sides instead of seeing a plain ``FastMCP`` with no such
attributes.

The attributes are declared, not defaulted: they exist only once the lifespan has run,
exactly as before.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

from fastmcp import FastMCP

from app.protocols.metrics_protocol import NO_METRICS, Metrics

if TYPE_CHECKING:
    from fastmcp import Context

    from app.middleware.auth import TokenCache
    from app.routes.mcp.tool_registry import ToolRegistry
    from app.services.memory_service import MemoryService
    from app.services.re_embedding_service import ReEmbeddingService


class AximemMCP(FastMCP[Any]):
    """FastMCP server with the services and registry that ``main.lifespan`` attaches."""

    memory_service: MemoryService
    re_embedding_service: ReEmbeddingService

    token_cache: TokenCache | None
    registry: ToolRegistry
    # Where the REST routes report their calls (the registry reports the MCP ones); records nothing until the lifespan
    # attaches the runtime's sink, so a server that is built without one stays valid
    metrics: Metrics = NO_METRICS
    # Why a local model can no longer serve, one line per model (empty while all can): read by /health
    engine_failures: Callable[[], list[str]]
    _instance_permitted_tools: set[str]
    _instance_scopes: frozenset[str]


def server_of(ctx: Context) -> AximemMCP:
    """The ``AximemMCP`` that a request context belongs to.

    ``ctx.fastmcp`` is typed as a plain ``FastMCP``. It is the ``AximemMCP`` that
    ``main.py`` creates, and the in-process CLI hands adapters a duck-typed shim that
    carries the attributes they read. This is a typing-only narrowing, with no runtime check.
    """
    return cast("AximemMCP", ctx.fastmcp)
