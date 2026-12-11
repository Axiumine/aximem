# SPDX-FileCopyrightText: 2025 Scott Raisbeck
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only AND MIT

"""FastAPI application for a python service
"""
import argparse
import asyncio
import atexit
import contextlib

# NOTE: Logging is configured inside lifespan() to avoid STDIO pollution
# before MCP handshake completes. Do NOT add module-level logging here.
import logging
import signal
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, cast

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.bootstrap import (
    build_runtime,
    check_runtime_start,
    dispose_runtime,
    get_embedding_adapter,
    get_reranker_adapter,
    load_secrets,
    load_token_counter,
    operator_failure,
    start_metrics_server,
)
from app.config.auth import AuthConfigError, build_auth_provider
from app.config.settings import settings
from app.exceptions import SecretsUnavailableError
from app.protocols.memory_protocol import ValidationResult
from app.routes.api import (
    auth,
    health,
    memories,
)
from app.routes.mcp import meta_tools
from app.routes.server_state import AximemMCP
from app.version import get_version

if TYPE_CHECKING:
    # Imported for the annotations only: fastmcp reads the working directory's settings file when it is imported, and
    # that must happen after app.config.settings has refused an unreadable one.
    from fastmcp import FastMCP
    from fastmcp.server.auth import AuthProvider
    from starlette.middleware import Middleware

    from app.bootstrap import Runtime
    from app.protocols.embedding_protocol import EmbeddingsAdapter
    from app.repositories.qdrant.memory_repository import (
        QdrantMemoryRepository,
        QdrantStack,
    )
    from app.services.re_embedding_service import ReEmbeddingService, ReEmbedResult

# Global references - initialized in lifespan()
_queue_listener = None
# The one-line cause when the lifespan refused to start for a reason an operator can fix (set by lifespan(), reported by _serve())
_startup_refusal: str | None = None
logger = logging.getLogger(__name__)


class StartupRefusedError(RuntimeError):
    """The lifespan could not build the runtime for a reason an operator can fix; the message is the one-line cause."""


@asynccontextmanager
async def lifespan(app: FastMCP[Any]) -> AsyncIterator[None]:  # noqa: ARG001 - the lifespan signature
    """Manages application lifecycle.
    """
    global _queue_listener  # noqa: PLW0603 - set by the lifespan, read by serve

    from app.config.logging_config import configure_logging, shutdown_logging
    _queue_listener = configure_logging(
        log_level=settings.LOG_LEVEL,
        log_format=settings.LOG_FORMAT,
    )
    atexit.register(shutdown_logging)

    logger.info("Starting session", extra={"service": settings.SERVICE_NAME})

    global _startup_refusal  # noqa: PLW0603 - set by the lifespan, read by serve
    runtime: Runtime | None = None
    try:
        runtime = await build_runtime()
        stop_metrics_server = start_metrics_server(runtime.metrics)
    except Exception as exc:
        # ``_serve`` checked this before it bound anything; a node that went away since is a race. Without this, the
        # web server would end the start-up with the traceback of the error
        if runtime is not None:  # the runtime stands but the metrics address cannot be served: close what it opened
            await dispose_runtime(runtime)
        cause = operator_failure(exc)
        if cause is None:  # a bug keeps its traceback
            raise
        _startup_refusal = cause
        raise StartupRefusedError(cause) from exc
    services = runtime.services

    mcp.engine_failures = runtime.engine_failures
    mcp.metrics = runtime.metrics
    mcp.memory_service = services.memory
    mcp.re_embedding_service = services.re_embedding

    logger.info("Services initialized and attached to FastMCP instance")

    # Token cache of the REST routes. The introspection verifier already caches its answers for MCP and REST
    # alike, for TOKEN_CACHE_TTL_SECONDS: a second cache on top would add a second TTL to the first, and a
    # revoked token could stay accepted for twice as long as the documented time.
    if settings.TOKEN_CACHE_ENABLED and settings.AUTH_MODE != "introspection":
        from app.middleware.auth import TokenCache
        mcp.token_cache = TokenCache(
            ttl_seconds=settings.TOKEN_CACHE_TTL_SECONDS,
            max_size=settings.TOKEN_CACHE_MAX_SIZE,
        )
        logger.info(f"Token cache initialized (TTL: {settings.TOKEN_CACHE_TTL_SECONDS}s, max: {settings.TOKEN_CACHE_MAX_SIZE})")
    else:
        mcp.token_cache = None
        logger.info("REST token cache not used (disabled, or the introspection verifier caches its own answers)")

    mcp.registry = runtime.registry
    # What a client is told about the size of a memory depends on the tokenizers the models brought: the instructions are
    # built after they loaded and are read when a session starts, which is after the lifespan has run
    mcp.instructions = runtime.instructions
    mcp._instance_permitted_tools = runtime.permitted_tools  # noqa: SLF001 - state of the server
    mcp._instance_scopes = runtime.instance_scopes  # noqa: SLF001 - state of the server
    logger.info("Registry and scope ceiling attached to FastMCP instance")

    yield

    logger.info("Shutting down session", extra={"service": settings.SERVICE_NAME})
    stop_metrics_server()
    await dispose_runtime(runtime)
    logger.info("Qdrant connections closed")
    logger.info("Session shutdown complete")


def _auth_provider_or_refusal() -> tuple[AuthProvider | None, AuthConfigError | None]:
    """The auth provider that FastMCP takes in its constructor, or the reason why the mode cannot build one.

    The provider is built when this module is imported, which every command does. A mode whose settings are
    incomplete (``jwt`` without an issuer and an audience, ``static`` without token hashes, ...) must refuse the
    one thing that needs it, the server, and not turn ``backup``, ``export``, ``re-embed`` or a tool command into
    a traceback. So the refusal is returned and ``_serve`` reports it as ``Error: ...`` with exit code 1, before
    anything is bound. Meanwhile the server object has no provider, and without one every request of a mode
    but ``none`` is refused (``app.middleware.auth``), so nothing is served open.
    """
    try:
        return build_auth_provider(), None
    except AuthConfigError as exc:
        return None, exc
    except ValueError as exc:
        # FastMCP's own provider constructors refuse some combinations too (a JWKS URI together with a public key)
        return None, AuthConfigError(f"AUTH_MODE={settings.AUTH_MODE} cannot be set up: {' '.join(str(exc).split())}")


_auth_provider, _auth_refusal = _auth_provider_or_refusal()

mcp = AximemMCP(settings.SERVICE_NAME, lifespan=lifespan, auth=_auth_provider)


@mcp.custom_route("/", methods=["GET"])
async def root(request: Request) -> JSONResponse:  # noqa: ARG001 - route signature
    """Root endpoint with basic service information."""
    logger.info("Root endpoint accessed")
    return JSONResponse({
        "service": settings.SERVICE_NAME,
        "version": settings.SERVICE_VERSION,
        "status": "running",
        "endpoints": {
            "health": "/health",
        },
    })


health.register(mcp)
auth.register(mcp)
memories.register(mcp)

meta_tools.register(mcp)


def _print_counts(total: int) -> None:
    print(f"  Memories to process: {total}")


def _tolerate_unencodable_output() -> None:
    """Escape, instead of failing on, characters the console codec cannot encode.

    Provider errors, paths and model names can hold any text. A legacy codec (cp1252 on a
    redirected Windows pipe, or PYTHONIOENCODING) would otherwise raise UnicodeEncodeError from
    print(), in the middle of the recovery below.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", _no_reconfigure)
        reconfigure(errors="backslashreplace")


def _no_reconfigure(**_options: Any) -> None:
    """Stand-in for streams that cannot be reconfigured (nothing to do)."""


def _install_stop_handlers(
    loop: asyncio.AbstractEventLoop,
    on_stop: Callable[[], None],
    signals: tuple[signal.Signals, ...] = (signal.SIGINT, signal.SIGTERM),
) -> Callable[[], None]:
    """Call on_stop on the event loop when one of the signals arrives; return an undo callable.

    A plain signal.signal handler runs on the main thread while the loop is running, where it
    cannot drive that loop. loop.add_signal_handler hands the signal to the loop instead; it is
    not implemented on Windows, where signal.signal plus call_soon_threadsafe does the same.
    """
    previous = {sig: signal.getsignal(sig) for sig in signals}
    for sig in signals:
        try:
            loop.add_signal_handler(sig, on_stop)
        except NotImplementedError:
            signal.signal(sig, lambda _signum, _frame: loop.call_soon_threadsafe(on_stop))

    def restore() -> None:
        for sig, handler in previous.items():
            with contextlib.suppress(NotImplementedError):
                loop.remove_signal_handler(sig)
            if handler is not None:
                signal.signal(sig, handler)

    return restore


def _print_reembed_configuration(batch_size: int) -> None:
    """Step 1: show the configuration the re-embed will run with."""
    print("\n[1/4] Validating configuration...")
    model_display = {
        "Azure": settings.AZURE_DEPLOYMENT,
        "gateway": settings.GATEWAY_MODEL,
    }.get(settings.EMBEDDING_PROVIDER, settings.EMBEDDING_MODEL)
    print(f"  Provider: {settings.EMBEDDING_PROVIDER} ({model_display})")
    print(f"  Dimensions: {settings.EMBEDDING_DIMENSIONS}")
    print(f"  Qdrant: {', '.join(settings.qdrant_urls)} (collections {settings.QDRANT_COLLECTION_PREFIX}_*)")
    print(
        f"  Layout of the new collection: {settings.QDRANT_SHARD_NUMBER} shards, replication factor "
        f"{settings.QDRANT_REPLICATION_FACTOR}, write consistency factor {settings.QDRANT_WRITE_CONSISTENCY_FACTOR}",
    )
    print(f"  Batch size: {batch_size}")


async def _dry_run_reembed(stack: QdrantStack, repository: QdrantMemoryRepository) -> None:
    """Report what a re-embed would process, without creating or changing anything in Qdrant."""
    total = await repository.count_all_memories() if await stack.schema.live_exists() else 0
    _print_counts(total)
    print(f"\n[DRY RUN] Would re-embed {total} memories with the above configuration.")
    print("  No changes were made.")


class _ReembedRun:
    """State shared between the re-embed run and the stop signal handler."""

    def __init__(self) -> None:
        # A signal cancels this task; the re-embedding service discards the unfinished collection on the
        # way out. Created inside the running re-embed coroutine, so there is always a current task.
        self.task = cast(asyncio.Task[Any], asyncio.current_task())
        self.interrupted = False

    def request_stop(self) -> None:
        """Signal handler: cancel the run once."""
        if not self.interrupted:
            self.interrupted = True
            self.task.cancel()


def _print_progress(processed: int, total_count: int) -> None:
    pct = int((processed / total_count) * 100) if total_count > 0 else 100
    bar_filled = int(pct / 4)
    gauge = "#" * bar_filled + "-" * (25 - bar_filled)
    print(f"\r  [{gauge}] {processed}/{total_count} memories ({pct}%)", end="", flush=True)


def _print_validation(result: ReEmbedResult) -> None:
    """Step 4: show the outcome of each validation check."""
    validation = cast(ValidationResult, result.validation)  # a finished re-embed always carries its validation
    print(f"  Count check: {result.total_memories} memories, "
          f"{result.total_processed} embeddings "
          f"{'OK' if validation.count_ok else 'FAILED'}")
    print(f"  Dimension check: {'OK' if validation.dimensions_ok else 'FAILED'}")
    print(f"  Search check: {'OK' if validation.search_ok else 'FAILED'}")


def _print_reembed_success(result: ReEmbedResult) -> None:
    print(f"\n  Successfully re-embedded {result.total_processed} memories")
    print(f"  The live collection is now {result.generation}")
    if result.links_rebuilt:
        print(f"  The links collection was rebuilt in the configured layout ({settings.QDRANT_COLLECTION_PREFIX}_links)")
    print(f"  The previous collection {result.previous_generation} still holds the old vectors;")
    print("  delete it with the Qdrant API when satisfied with the results.")


def _what_became_of_the_new_collection(service: ReEmbeddingService) -> str:
    """The sentence for a run that stopped: the new collection is only discarded while it was not made live yet."""
    if service.switch_started is None:
        return "The new collection was discarded; the live collection was not changed."
    return (
        f"The switch to {service.switch_started} had begun, so the live collection may now be that one and the edits "
        "made while it was copied may be missing from it. The previous collection is untouched; run the command "
        "again to copy what is missing. If the links were being moved into another layout, the server will not start "
        "until the command has been run again, which finishes the links first."
    )


async def _rebuild_vectors(service: ReEmbeddingService) -> ReEmbedResult:
    """Step 3: copy every memory, embedded again, into a new collection and make it the live one.

    A signal stops the copy; the service discards the unfinished collection and the live one stays as it was.
    """
    print("\n[3/4] Re-embedding memories into a new collection...")
    run = _ReembedRun()
    restore_signal_handlers = _install_stop_handlers(asyncio.get_running_loop(), run.request_stop)
    try:
        result = await service.re_embed_all(progress_callback=_print_progress)
        print()  # newline after progress bar
    except Exception as exc:
        print(f"\n  ERROR: {exc}")
        print(f"  {_what_became_of_the_new_collection(service)}")
        raise
    except asyncio.CancelledError:
        if not run.interrupted:
            raise
        run.task.uncancel()  # handled here: report, then exit instead of propagating
        print(f"\n\nInterrupted! {_what_became_of_the_new_collection(service)}")
        sys.exit(1)
    finally:
        restore_signal_handlers()
    return result


async def _reembed(stack: QdrantStack, embeddings_adapter: EmbeddingsAdapter, args: argparse.Namespace) -> None:
    from app.services.re_embedding_service import ReEmbeddingService

    repository = stack.memory_repository(embeddings_adapter)
    if args.dry_run:
        await _dry_run_reembed(stack, repository)
        return

    print("\n[2/4] Opening Qdrant...")
    # The live collection may hold vectors of another width or embedder, in another layout: replacing it is what this command is for
    await stack.schema.ensure(replacing=True)
    _print_counts(await repository.count_all_memories())

    service = ReEmbeddingService(
        memory_repository=repository,
        embedding_adapter=embeddings_adapter,
        batch_size=args.batch_size,
    )
    result = await _rebuild_vectors(service)

    print("\n[4/4] Validating...")
    _print_validation(result)
    if not cast(ValidationResult, result.validation).all_passed:  # see _print_validation
        print("\n  Validation FAILED! The new collection was discarded; the live collection was not changed.")
        sys.exit(1)
    _print_reembed_success(result)


async def _run_reembed(args: argparse.Namespace) -> None:
    """Run the re-embedding workflow"""
    _tolerate_unencodable_output()
    from app.config.logging_config import configure_logging, shutdown_logging
    configure_logging(log_level="INFO", log_format="console")
    atexit.register(shutdown_logging)

    from app.bootstrap import create_qdrant_stack, get_embedding_adapter

    try:
        load_secrets()
    except SecretsUnavailableError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    try:
        embeddings_adapter = get_embedding_adapter()
    except Exception as exc:
        cause = operator_failure(exc)
        if cause is None:  # a bug keeps its traceback
            raise
        print(f"Error: the embedder cannot start: {cause}", file=sys.stderr)
        raise SystemExit(1) from exc

    _print_reembed_configuration(args.batch_size)

    stack = create_qdrant_stack()
    try:
        await _reembed(stack, embeddings_adapter, args)
    except Exception as exc:
        cause = operator_failure(exc)
        if cause is None:  # a bug keeps its traceback
            raise
        print(f"\n  ERROR: {cause}", file=sys.stderr)
        raise SystemExit(1) from exc
    finally:
        await stack.close()


def _http_middleware() -> list[Middleware]:
    """The Starlette middleware of the HTTP app, outermost first.

    - The security headers, on every answer: the ``421``/``403`` of the loopback guard, the ``413`` of the body limit and
      the ``401``/``403`` of the routes and of the MCP authentication included, since they are produced further in. With
      ``SERVER_SSL_CERTFILE`` (this process serves TLS) they include ``Strict-Transport-Security``.
    - ``AUTH_MODE=none`` (a loopback bind with no credential): the loopback guard, so that a web page
      cannot reach the server by DNS rebinding or a cross-origin request. With ``CORS_ENABLED`` the origins
      that ``CORS_ORIGINS`` lists by name pass it too (a ``*`` never does), and so do the hosts that
      ``AXIMEM_ALLOWED_HOSTS`` names: naming an origin or a host is the operator's decision.
    - ``CORS_ENABLED``: CORS headers. Credentials are sent only when ``CORS_ALLOW_CREDENTIALS`` asks for them, which
      ``Settings`` allows only with named origins; with ``["*"]`` the answer is ``*`` and carries no credentials header.
    - The body limit (``REQUEST_BODY_MAX_BYTES``), innermost of these, so that its 413 answer carries the CORS headers.
    """
    from starlette.middleware import Middleware

    from app.config.tls import serves_tls
    from app.middleware.body_limit import BodyLimitMiddleware
    from app.middleware.security_headers import SecurityHeadersMiddleware

    middleware = [Middleware(SecurityHeadersMiddleware, tls=serves_tls(), cors=settings.CORS_ENABLED)]
    if settings.AUTH_MODE == "none":
        from app.middleware.loopback_guard import LoopbackGuardMiddleware

        named = [origin for origin in settings.CORS_ORIGINS if origin != "*"] if settings.CORS_ENABLED else []
        middleware.append(
            Middleware(LoopbackGuardMiddleware, allowed_origins=named, allowed_hosts=settings.AXIMEM_ALLOWED_HOSTS),
        )
    if settings.CORS_ENABLED:
        from starlette.middleware.cors import CORSMiddleware

        middleware.append(
            Middleware(
                CORSMiddleware,
                allow_origins=settings.CORS_ORIGINS,
                allow_credentials=settings.CORS_ALLOW_CREDENTIALS,  # never with a "*": Settings refuses that
                allow_methods=["*"],
                allow_headers=[
                    "mcp-protocol-version",
                    "mcp-session-id",
                    "Authorization",
                    "Content-Type",
                ],
                expose_headers=["mcp-session-id"],
            ),
        )
    middleware.append(Middleware(BodyLimitMiddleware, max_bytes=settings.REQUEST_BODY_MAX_BYTES))
    return middleware


def _infisical_refusal() -> str | None:
    """Take the secret settings from Infisical, if configured, or say why that cannot be done.

    The auth provider of the module was built before the secrets were known, so it is built again with them.
    """
    global _auth_refusal  # the refusal belongs to the provider that is replaced here
    from app.config.logging_config import logging_while_starting

    with logging_while_starting(settings.LOG_LEVEL, settings.LOG_FORMAT):
        try:
            in_use = load_secrets()
        except SecretsUnavailableError as exc:
            return str(exc)
    if in_use:
        mcp.auth, _auth_refusal = _auth_provider_or_refusal()
    return None


def _configuration_refusal(transport: str, host: str) -> str | None:
    """Why the configuration must not serve (no authentication mode, an incomplete one, a variable of the old product
    name, an old scope ceiling, a TLS configuration that is half set or unusable), if so."""
    from app.config.auth import AuthConfigError, ensure_startup_allowed
    from app.config.legacy_settings import (
        LegacySettingsError,
        ensure_legacy_scopes_replaced,
        ensure_no_axmem_variables,
    )
    from app.config.tls import TlsConfigError, ensure_tls_usable

    try:
        ensure_startup_allowed(transport, host)
        if _auth_refusal is not None:
            raise _auth_refusal
        ensure_no_axmem_variables()
        ensure_legacy_scopes_replaced()
        ensure_tls_usable(transport)
    except (AuthConfigError, LegacySettingsError, TlsConfigError) as exc:
        return str(exc)
    return None


def _start_refusal() -> str | None:
    """Why the tokenizer, a model or Qdrant cannot start, if one cannot: the line that follows ``Error:``.

    The cheap check comes first (the tokenizer is a few milliseconds from a cache, at most its time limit without
    one), then the engines, which can take minutes to build, then Qdrant and the scope ceiling: inside the
    lifespan a refusal would end as a traceback of the web server.
    """
    for what, start in (
        ("the token counter", load_token_counter),
        ("the embedder", get_embedding_adapter),
        ("the reranker", get_reranker_adapter),
    ):
        try:
            start()
        except Exception as exc:
            cause = operator_failure(exc)
            if cause is None:  # a bug keeps its traceback
                raise
            return f"{what} cannot start: {cause}"
    try:
        asyncio.run(check_runtime_start())
    except Exception as exc:
        cause = operator_failure(exc)
        if cause is None:
            raise
        return cause
    return None


def _kept_startup_refusal() -> str | None:
    """The cause that the lifespan kept when it refused to start, if it did."""
    return _startup_refusal


def _refusals_without_traceback(app: ASGIApp) -> ASGIApp:
    """The app, with a refusal of the lifespan reported to uvicorn without the text of its traceback.

    Starlette answers a lifespan that raised with ``lifespan.startup.failed`` and the traceback as its message, which
    uvicorn logs. ``lifespan()`` has already kept the one-line cause of a failure an operator can fix, and ``_serve``
    prints that after uvicorn has stopped, so the message is left empty. Any other failure keeps its traceback.
    """

    async def guarded(scope: Scope, receive: Receive, send: Send) -> None:
        async def quiet(message: Message) -> None:
            if message["type"] == "lifespan.startup.failed" and _startup_refusal is not None:
                message = {**message, "message": ""}
            await send(message)

        await app(scope, receive, quiet if scope["type"] == "lifespan" else send)

    return guarded


def _run_server(transport: str, host: str, port: int) -> None:
    if transport == "stdio":
        import warnings
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        mcp.run(show_banner=False)
        return
    # Serve the app through uvicorn directly instead of mcp.run(): FastMCP would wrap
    # serve() in its own lifespan, deferring dispose_runtime() until uvicorn has already
    # re-raised SIGTERM/SIGINT, so shutdown cleanup never ran. With uvicorn as the only
    # lifespan owner, teardown completes inside its shutdown phase. The uvicorn options
    # below are the ones mcp.run(transport="http") applied, with or without CORS.
    import fastmcp
    import uvicorn

    from app.config.tls import uvicorn_tls_options

    uvicorn.run(
        _refusals_without_traceback(mcp.http_app(middleware=_http_middleware())),
        host=host,
        port=port,
        timeout_graceful_shutdown=2,
        lifespan="on",
        ws="websockets-sansio",
        log_level=fastmcp.settings.log_level.lower(),
        **uvicorn_tls_options(),  # nothing without SERVER_SSL_CERTFILE: the options of plain HTTP are the same
    )


def _serve(transport: str, host: str, port: int) -> int | None:
    """Run the MCP server on the given transport (shared by legacy and new spellings).

    Fails closed first: a server without a configured authentication mode, one whose mode lacks its
    settings (no issuer and audience for ``jwt``, no token hashes for ``static``, ...), one that
    would serve anonymous requests on a non-loopback address, and one whose old
    ``FORGETFUL_SCOPES`` would turn into the allow-everything ceiling do not start.

    Then the tokenizer, the TensorRT engines, Qdrant and the scope ceiling are checked before the server reports
    ready: a server that cannot count tokens, embed or rerank, or reach Qdrant, refuses to start and says why. A
    failure that still happens inside the lifespan (a node that went away since) ends the same way.
    """
    global _startup_refusal  # noqa: PLW0603 - set by the lifespan, read by serve
    _startup_refusal = None
    refusal = _infisical_refusal() or _configuration_refusal(transport, host)
    if refusal is None:
        from app.config.logging_config import logging_while_starting
        from app.config.tls import plaintext_exposure_warning

        with logging_while_starting(settings.LOG_LEVEL, settings.LOG_FORMAT):
            plaintext_warning = plaintext_exposure_warning(transport, host)
            if plaintext_warning is not None:
                logger.warning(plaintext_warning)
            refusal = _start_refusal()
    if refusal is not None:
        print(f"Error: {refusal}", file=sys.stderr)
        return 1

    try:
        _run_server(transport, host, port)
    except (Exception, SystemExit):
        kept = _kept_startup_refusal()  # set by the lifespan, which ran inside the server: not what this function assigned
        if kept is None:
            raise
        # uvicorn exits with code 3 and FastMCP raises an exception group when the lifespan fails to start
        print(f"Error: {kept}", file=sys.stderr)
        return 1
    return None


def _legacy_launcher(argv: list[str]) -> int | None:
    """Pre-subcommand argument surface, kept working indefinitely (in ``aximem-admin``)."""
    from app.routes.cli.parser import positive_int

    # cli()'s ADMIN_KNOWN-gate sends a bare `--help` here, so this epilog is the only place
    # a top-level `aximem-admin --help` can surface the subcommands. Canonical per-verb
    # help lives in app/routes/cli/parser.py; this is just a discoverability pointer.
    parser = argparse.ArgumentParser(
        prog="aximem-admin",
        description="Aximem operator command line - runs against Qdrant directly "
                    "(bare, or with --transport, it starts the MCP server)",
        epilog=(
            "Subcommands (run 'aximem-admin <command> --help' for details):\n"
            "  serve     Run the Aximem MCP server\n"
            "  re-embed  Re-embed all memories with the configured provider\n"
            "  backup    Snapshot the Qdrant collections of every node\n"
            "  restore   Restore a snapshot set made by 'backup'\n"
            "  export    Write every memory and link to a portable JSON lines file\n"
            "  import    Read such a file back, embedding each memory again\n"
            "  qdrant-check  Compare the Qdrant nodes of a cluster by reading each one\n"
            "  memory    Curated memory commands, run in process (search, save, get, recent)\n"
            "  tools     Inspect the available Aximem tools, run in process (list, info)\n"
            "  call      Execute any Aximem tool by name, in process\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "http"],
        default="stdio",
        help="Transport method (default: stdio for MCP clients)",
    )
    parser.add_argument(
        "--host",
        default=settings.SERVER_HOST,
        # %(default)s, not an f-string: argparse %-expands help, and a host such as
        # "fe80::1%eth0" would otherwise be parsed as a format directive.
        help="HTTP host (default: %(default)s)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=settings.SERVER_PORT,
        help=f"HTTP port (default: {settings.SERVER_PORT})",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {get_version()}",
    )

    # Re-embed arguments
    parser.add_argument(
        "--re-embed",
        action="store_true",
        help="Re-embed all memories with the currently configured provider",
    )
    parser.add_argument(
        "--batch-size",
        type=positive_int,
        default=None,
        help="Batch size for re-embedding (default: 20)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would happen without making changes",
    )

    args = parser.parse_args(argv)

    if args.re_embed:
        if args.batch_size is None:
            args.batch_size = 20
        asyncio.run(_run_reembed(args))
        return None

    # Re-embed-only flags: without --re-embed they would be silently ignored and the
    # real server started instead, unlike `aximem-admin serve`, which rejects them.
    stray = [
        flag
        for flag, given in (
            ("--batch-size", args.batch_size is not None),
            ("--dry-run", args.dry_run),
        )
        if given
    ]
    if stray:
        parser.error(f"{', '.join(stray)} can only be used with --re-embed")

    return _serve(transport=args.transport, host=args.host, port=args.port)


def cli() -> int | None:
    """Entry point of ``aximem-admin``: subcommand dispatch with a permanent legacy fallback."""
    argv = sys.argv[1:]

    from app.routes.cli.admin import dispatch
    from app.routes.cli.parser import ADMIN_KNOWN
    if argv and argv[0] in ADMIN_KNOWN:
        return dispatch(argv, serve_runner=_serve, reembed_runner=_run_reembed)

    return _legacy_launcher(argv)


if __name__ == "__main__":
    # The console script wraps cli() in sys.exit(); direct execution must too,
    # or failed commands would exit 0.
    sys.exit(cli())
