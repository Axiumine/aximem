# SPDX-FileCopyrightText: 2025 Scott Raisbeck
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only AND MIT

"""Composition root for the Aximem runtime.

Extracted from main.lifespan() (docs/dev/cli_plan.md phase 1) so every front door —
MCP server, REST API, and CLI — builds the identical adapter/repo/service/registry
stack from one place. Heavy imports stay inside functions to keep module import cheap.
"""
from __future__ import annotations

import asyncio
import atexit
import functools
import logging
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from app.config.legacy_settings import (
    ensure_legacy_scopes_replaced,
    ensure_no_axmem_variables,
    warn_about_legacy_settings,
    warn_about_old_config_files,
)
from app.config.settings import (
    EMBEDDING_PROVIDERS,
    RERANKING_PROVIDERS,
    SECRET_SETTINGS,
    apply_secrets,
    canonical_choice,
    settings,
)
from app.exceptions import (
    ClusterInconsistentError,
    ConflictError,
    EmbeddingUnavailableError,
    OperatorCommandError,
    QdrantStartupError,
    SecretsUnavailableError,
    TensorRTError,
    TokenizerUnavailableError,
)
from app.protocols.metrics_protocol import (
    NO_METRICS,
    Metrics,
    ReportsMetrics,
    ServesMetrics,
)
from app.routes.mcp.instructions import server_instructions
from app.routes.mcp.tool_metadata_registry import register_all_tools_metadata
from app.routes.mcp.tool_registry import ToolRegistry
from app.utils.token_window import MemorySizeLimit

if TYPE_CHECKING:
    from app.protocols.embedding_protocol import EmbeddingsAdapter
    from app.repositories.embeddings.reranker_adapter import RerankAdapter
    from app.repositories.embeddings.tensorrt_embedder import TensorRTEmbeddingsAdapter
    from app.repositories.embeddings.tensorrt_reranker import TensorRTRerankAdapter
    from app.repositories.qdrant.memory_repository import QdrantStack
    from app.services.backup_service import BackupService
    from app.services.memory_service import MemoryService
    from app.services.re_embedding_service import ReEmbeddingService

logger = logging.getLogger(__name__)


def create_qdrant_stack() -> QdrantStack:
    """The connections to the configured Qdrant nodes (nothing is created on the server yet)."""
    from app.repositories.qdrant.memory_repository import QdrantStack

    return QdrantStack.from_settings()


def create_backup_service(stack: QdrantStack) -> BackupService:
    """Wire the snapshot, export/import and consistency-check workflows to the Qdrant stack."""
    from app.repositories.qdrant.archive import QdrantArchiveAdapter
    from app.repositories.qdrant.backup import QdrantBackupAdapter
    from app.repositories.qdrant.inspector import QdrantClusterInspector
    from app.services.backup_service import BackupService

    return BackupService(
        QdrantBackupAdapter(stack.pool, stack.schema),
        QdrantArchiveAdapter(stack.store, stack.schema, get_embedding_adapter),
        QdrantClusterInspector(stack.pool, stack.schema),
    )


def get_embedding_adapter() -> EmbeddingsAdapter:
    """Create embedding adapter based on settings.

    The default ``TensorRT`` provider runs the model on the NVIDIA GPU of this machine and raises
    ``TensorRTStartupError`` when it cannot start; there is no fallback to another provider. Azure,
    Google, OpenAI and Ollama are remote choices, and the ``gateway`` provider (with its
    ``GATEWAY_*`` settings) is only touched when it is selected.
    """
    provider = canonical_choice("EMBEDDING_PROVIDER", settings.EMBEDDING_PROVIDER, EMBEDDING_PROVIDERS)
    if provider == "TensorRT":
        return _shared_tensorrt_embedder()
    if provider == "gateway":
        from app.repositories.embeddings.gateway_adapter import GatewayEmbeddingsAdapter
        return GatewayEmbeddingsAdapter()
    from app.repositories.embeddings.embedding_adapter import (
        AzureOpenAIAdapter,
        GoogleEmbeddingsAdapter,
        OllamaEmbeddingsAdapter,
        OpenAIEmbeddingsAdapter,
    )

    if provider == "Azure":
        return AzureOpenAIAdapter()
    if provider == "Google":
        return GoogleEmbeddingsAdapter()
    if provider == "OpenAI":
        return OpenAIEmbeddingsAdapter()
    return OllamaEmbeddingsAdapter()  # canonical_choice leaves only Ollama after the branches above


_TENSORRT_ADAPTERS: dict[tuple[Any, ...], Any] = {}


def _shared_tensorrt_embedder() -> TensorRTEmbeddingsAdapter:
    """The process-wide TensorRT embedder for the current settings, built on first use.

    Building one means a GPU probe, a model check and an engine build or load, and every
    instance holds its own device memory, so runtimes built in one process share the engine.
    It is released when the process exits.
    """
    from app.repositories.embeddings.tensorrt_embedder import TensorRTEmbeddingsAdapter

    key = (
        "embedder",
        settings.EMBEDDING_MODEL,
        settings.EMBEDDING_DIMENSIONS,
        settings.EMBEDDING_POOLING,
        settings.EMBEDDING_QUERY_PREFIX,
        settings.EMBEDDING_DOCUMENT_PREFIX,
        settings.MODEL_WINDOW_CAP,
        settings.EMBEDDING_TF32,
        settings.EMBEDDING_MAX_BATCH,
        settings.EMBEDDING_MODEL_DIR,
        settings.EMBEDDING_ENGINE_CACHE_DIR,
    )
    if key not in _TENSORRT_ADAPTERS:
        _TENSORRT_ADAPTERS[key] = TensorRTEmbeddingsAdapter()
    adapter: TensorRTEmbeddingsAdapter = _TENSORRT_ADAPTERS[key]  # the key names the adapter type
    return adapter


def _shared_tensorrt_reranker() -> TensorRTRerankAdapter:
    """The process-wide TensorRT reranker for the current settings, built on first use (see the embedder)."""
    from app.repositories.embeddings.tensorrt_reranker import TensorRTRerankAdapter

    key = (
        "reranker",
        settings.RERANKING_MODEL,
        settings.RERANKING_WORKERS,
        settings.RERANKING_TF32,
        settings.reranking_max_batch,
        settings.RERANKING_MODEL_DIR,
        settings.RERANKING_ENGINE_CACHE_DIR,
    )
    if key not in _TENSORRT_ADAPTERS:
        _TENSORRT_ADAPTERS[key] = TensorRTRerankAdapter()
    adapter: TensorRTRerankAdapter = _TENSORRT_ADAPTERS[key]  # the key names the adapter type
    return adapter


def _release_tensorrt_adapters() -> None:
    adapters = list(_TENSORRT_ADAPTERS.values())
    _TENSORRT_ADAPTERS.clear()
    with ExitStack() as stack:  # the latest adapter closes first, and one that raises keeps no other from closing
        for adapter in adapters:
            stack.callback(adapter.close)


atexit.register(_release_tensorrt_adapters)


def get_reranker_adapter() -> RerankAdapter | None:
    """Create the reranker adapter if enabled.

    The TensorRT provider needs an NVIDIA GPU and raises ``TensorRTStartupError`` when it cannot
    start; there is no fallback to another provider.
    """
    if not settings.RERANKING_ENABLED:
        return None
    provider = canonical_choice("RERANKING_PROVIDER", settings.RERANKING_PROVIDER, RERANKING_PROVIDERS)
    if provider == "HTTP":
        from app.repositories.embeddings.reranker_adapter import HttpRerankAdapter
        return HttpRerankAdapter()
    return _shared_tensorrt_reranker()


def log_tensorrt_models(*adapters: Any, metrics: Metrics = NO_METRICS) -> None:
    """Log what each TensorRT model did at start-up and the GPU memory and CUDA context they share.

    The GPU memory measured here, once the engines have loaded, is also given to ``metrics``.
    """
    reports = [adapter.startup for adapter in adapters if hasattr(adapter, "startup")]
    if not reports:
        return
    from app.repositories.embeddings.tensorrt_runtime import gpu_memory

    for report in reports:
        logger.info(report.summary())
    roles = " and ".join(report.role for report in reports)
    contexts = {report.cuda_context for report in reports}
    if len(contexts) == 1:
        sharing = f"one CUDA context ({contexts.pop():#x}) shared by the {roles}"
    else:
        sharing = f"{len(contexts)} different CUDA contexts for the {roles}, which should not happen"
        logger.warning(sharing)
    memory = gpu_memory()
    metrics.gpu_memory(memory.process_bytes, memory.used_bytes, memory.total_bytes)
    logger.info(f"GPU memory with the {roles} loaded: {memory.describe()}; {sharing}")


def create_metrics() -> Metrics:
    """The sink of the server's own numbers: the Prometheus series with ``METRICS_ENABLED``, else one that records nothing."""
    if not settings.METRICS_ENABLED:
        return NO_METRICS
    from app.repositories.metrics.prometheus import PrometheusMetrics

    return PrometheusMetrics(settings.SERVICE_VERSION)


def start_metrics_server(metrics: Metrics) -> Callable[[], None]:
    """Serve what ``metrics`` recorded on ``METRICS_LISTEN``, if it can; return the function that stops serving.

    ``create_metrics`` hands out a sink that can serve only with ``METRICS_ENABLED``; the sink that records nothing has
    nothing to serve and the answer stops nothing. Only a server calls this: a command that builds a runtime of its own
    (the local CLI) records nothing it could lose and must not take the port of the server that runs beside it.

    Raises:
        ValueError: When the address cannot be bound (``Error:`` and exit code 1 at the start, like any refusal an
            operator can fix)
    """
    if not isinstance(metrics, ServesMetrics):
        return _nothing_to_stop
    host, port = settings.metrics_address
    try:
        endpoint = metrics.serve(host, port)
    except OSError as exc:
        raise ValueError(f"METRICS_LISTEN cannot be served on {host}:{port}: {exc.strerror or exc}") from exc
    logger.info(
        f"Metrics served on {host}:{endpoint.port} (no credential: keep it on loopback or behind a firewall rule)",
    )
    return endpoint.stop


def _nothing_to_stop() -> None:
    """The stop of a metrics endpoint that was never started."""


def _os_error_cause(exc: OSError) -> str:
    return f"{exc.strerror or exc}: {exc.filename}" if exc.filename else str(exc.strerror or exc)


def _missing_package_cause(exc: ImportError) -> str:
    return f"a Python package that this setting needs is not installed ({exc.name or exc})"


def operator_failure(exc: BaseException) -> str | None:
    """One line that says why a command or the start-up failed, when an operator can act on the cause.

    The failures an operator really meets are answered here: a model, an engine or the tokenizer that cannot start, an
    embeddings provider that refuses (its own error, or the error of the OpenAI, Azure OpenAI, Google or Ollama SDK,
    named after the provider), Qdrant down or rejecting the key or the layout, a failed HTTP call (named after the
    server it went to: Qdrant, the embeddings gateway, the rerank service or the introspection endpoint), a file
    that cannot be read or written (permission, a full disk), a value or a JSON file that is wrong, and a
    provider package that is not installed. Anything else is a bug and returns None, so it keeps its traceback.
    """
    from app.repositories.qdrant.client import describe_failure
    from app.repositories.service_failures import describe_service_failure

    causes: tuple[tuple[type | tuple[type, ...], Callable[[Any], str]], ...] = (
        (
            (
                TensorRTError, QdrantStartupError, ClusterInconsistentError, OperatorCommandError,
                TokenizerUnavailableError, ConflictError, SecretsUnavailableError,
            ),
            str,
        ),
        (EmbeddingUnavailableError, lambda error: f"the embeddings provider is unavailable: {error}"),
        (OSError, _os_error_cause),
        (ImportError, _missing_package_cause),
        (ValueError, str),
    )
    cause = next((describe(exc) for kinds, describe in causes if isinstance(exc, kinds)), None)
    if cause is None:
        cause = describe_failure(exc) or describe_service_failure(exc) or ""
    return " ".join(cause.split()) or None


async def check_runtime_start() -> None:
    """Refuse, before a server binds anything, what ``build_runtime`` would refuse for a reason an operator can fix.

    ``build_runtime`` runs inside the server's lifespan, where a refusal ends as a traceback of the web server
    and not as a line: the scope ceiling must parse, and Qdrant must be reachable, accept the key, be recent
    enough and hold collections of the layout the settings describe (the collections are created when missing,
    as the lifespan would). The models are built before this, by the caller.
    """
    from app.routes.mcp.scope_resolver import parse_scopes

    try:
        parse_scopes(settings.AXIMEM_SCOPES)
    except ValueError as exc:
        raise ValueError(f"AXIMEM_SCOPES is not valid: {exc}") from exc
    stack = create_qdrant_stack()
    try:
        await stack.schema.ensure()
    finally:
        await stack.close()


def engine_failures(adapters: Iterable[Any]) -> list[str]:
    """Why a local model can no longer serve, one line per model; empty while every one of them can.

    A TensorRT engine that met a sticky CUDA error refuses all later work until the process restarts. The
    health route reports it, so that a probe or a supervisor restarts the server. Remote providers and a disabled
    reranker (None) have nothing to report.
    """
    reasons = (
        adapter.unusable_reason() for adapter in adapters if callable(getattr(adapter, "unusable_reason", None))
    )
    return [reason for reason in reasons if reason]


@dataclass
class Services:
    """Service layer instances."""

    memory: MemoryService
    re_embedding: ReEmbeddingService


@dataclass
class Runtime:
    """Everything a front door needs to execute tools against the registry."""

    stack: QdrantStack
    services: Services
    registry: ToolRegistry
    permitted_tools: set[str]
    instance_scopes: frozenset[str]
    # What the repository enforces on the size of a memory, and the server instructions that tell it: both are known
    # only once the models have loaded (they depend on which tokenizers the server holds)
    size_limit: MemorySizeLimit
    instructions: str
    adapters: tuple[Any, ...] = ()
    metrics: Metrics = NO_METRICS

    def engine_failures(self) -> list[str]:
        """Why a local model can no longer serve (see ``engine_failures``), one line per model."""
        return engine_failures(self.adapters)


def load_token_counter() -> None:
    """Load the tiktoken encoding of the token counter now, within ``TIKTOKEN_LOAD_TIMEOUT_SECONDS``.

    A query reaches the encoding lazily, and a host that has no tiktoken data and drops the packets of outbound
    connections would leave that first query waiting for the operating system's connect timeout. Start-up loads it
    first, so the wait is bounded and ends the start with a cause (``TokenizerUnavailableError``) that names
    ``TIKTOKEN_CACHE_DIR``. It is a no-op once the shared counter holds its encoding.
    """
    from app.utils.token_counter import preload_token_counter

    preload_token_counter(settings.TIKTOKEN_LOAD_TIMEOUT_SECONDS)


def load_secrets() -> bool:
    """Take the secret settings from Infisical when the ``INFISICAL_*`` settings ask for it; True when they do.

    Call it before anything reads a credential. Infisical is asked once per process, and a failure (not cached, so
    a later call asks again) raises ``SecretsUnavailableError``. Without the settings nothing is contacted.
    """
    if not any((
        settings.INFISICAL_URL.strip(),
        settings.INFISICAL_CLIENT_ID.strip(),
        settings.INFISICAL_CLIENT_SECRET.get_secret_value().strip(),
        settings.INFISICAL_PROJECT_ID.strip(),
    )):
        return False
    _take_infisical_secrets()
    return True


@functools.cache
def _take_infisical_secrets() -> None:
    required = {
        "INFISICAL_URL": settings.INFISICAL_URL.strip(),
        "INFISICAL_CLIENT_ID": settings.INFISICAL_CLIENT_ID.strip(),
        "INFISICAL_CLIENT_SECRET": settings.INFISICAL_CLIENT_SECRET.get_secret_value().strip(),
        "INFISICAL_PROJECT_ID": settings.INFISICAL_PROJECT_ID.strip(),
        "INFISICAL_ENVIRONMENT": settings.INFISICAL_ENVIRONMENT.strip(),
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise SecretsUnavailableError(f"Infisical is only partly configured: set {', '.join(missing)} as well")

    from app.repositories.infisical_secrets import InfisicalConnection, read_secrets

    connection = InfisicalConnection(
        url=required["INFISICAL_URL"],
        client_id=required["INFISICAL_CLIENT_ID"],
        client_secret=required["INFISICAL_CLIENT_SECRET"],
        project_id=required["INFISICAL_PROJECT_ID"],
        environment=required["INFISICAL_ENVIRONMENT"],
        secret_path=settings.INFISICAL_SECRET_PATH.strip() or "/",
    )
    found = read_secrets(connection, SECRET_SETTINGS, settings.INFISICAL_TIMEOUT_SECONDS)
    try:
        apply_secrets(found)
    except ValueError as exc:
        raise SecretsUnavailableError(f"Infisical holds a secret that is not valid: {exc}") from None
    if found:
        # the names come from the settings model, so nothing that Infisical answered reaches the log
        taken = [name for name in sorted(type(settings).model_fields) if name in found]
        logger.info("Settings taken from Infisical: %s", ", ".join(taken))
    else:
        logger.warning("Infisical is configured and its folder holds none of the secret settings")


async def build_runtime() -> Runtime:
    """Build the full runtime stack: adapters -> Qdrant -> repository -> services -> registry -> scopes."""
    ensure_no_axmem_variables()
    ensure_legacy_scopes_replaced()
    warn_about_legacy_settings()
    warn_about_old_config_files()
    await asyncio.to_thread(load_secrets)  # before any adapter reads a credential
    await asyncio.to_thread(load_token_counter)  # a blocked download must not stop the event loop
    metrics = create_metrics()
    embeddings_adapter = get_embedding_adapter()
    reranker_adapter = get_reranker_adapter()
    logger.info("Embedding adapters initialized")
    adapters: tuple[Any, ...] = (embeddings_adapter, reranker_adapter)  # the types of two kinds of adapter, one name
    for adapter in adapters:
        if isinstance(adapter, ReportsMetrics):  # the adapters are shared by the runtimes of the process
            adapter.report_to(metrics)
    log_tensorrt_models(*adapters, metrics=metrics)

    stack = create_qdrant_stack()
    try:
        await stack.schema.ensure()
    except BaseException:
        await stack.close()
        raise
    logger.info("Qdrant collections ready")

    from app.services.memory_service import MemoryService
    from app.services.re_embedding_service import ReEmbeddingService

    repository = stack.memory_repository(embeddings_adapter, reranker_adapter, metrics)
    size_limit = repository.size_limit()
    logger.info(size_limit.startup_line())
    memory_service = MemoryService(repository, metrics)
    re_embedding_service = ReEmbeddingService(repository, embeddings_adapter)

    registry = ToolRegistry(metrics)
    register_all_tools_metadata(
        registry=registry,
        memory_service=memory_service,
        re_embedding_service=re_embedding_service,
        size_limit=size_limit,
    )

    categories = registry.list_categories()
    total_tools = sum(categories.values())
    logger.info(f"Tool registration complete: {total_tools} tools across {len(categories)} categories")
    logger.info(f"Categories: {categories}")

    # Resolve instance-level scope ceiling
    from app.routes.mcp.scope_resolver import parse_scopes, resolve_permitted_tools
    instance_scopes = parse_scopes(settings.AXIMEM_SCOPES)
    permitted_tools = resolve_permitted_tools(instance_scopes, registry)
    logger.info(f"Scoped permissions: scopes={list(instance_scopes)}, permitted_tools={len(permitted_tools)}")

    services = Services(
        memory=memory_service,
        re_embedding=re_embedding_service,
    )

    return Runtime(
        stack=stack,
        services=services,
        registry=registry,
        permitted_tools=permitted_tools,
        instance_scopes=instance_scopes,
        adapters=adapters,
        metrics=metrics,
        size_limit=size_limit,
        instructions=server_instructions(size_limit),
    )


async def dispose_runtime(runtime: Runtime) -> None:
    """Close the Qdrant connections. Safe to call more than once."""
    await runtime.stack.close()
