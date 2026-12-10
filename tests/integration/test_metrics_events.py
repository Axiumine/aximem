# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The code that does the work reports what happened to the metrics sink, and the sink counts it.

The sink is the Prometheus adapter, the node is a real Qdrant, the models are the real TensorRT engines: each test
drives one component (the tool registry, the REST routes, the Qdrant memory repository, the memory service, the engines,
the start-up measurement of the GPU) and reads the series back.
"""
from uuid import uuid4

import httpx
import pytest
from starlette.responses import JSONResponse

from app.bootstrap import log_tensorrt_models
from app.config.settings import settings
from app.exceptions import ConflictError, MemoryTooLongError
from app.models.memory_models import MemoryCreate, MemoryQueryRequest, MemoryUpdate
from app.models.tool_registry_models import ToolCategory
from app.protocols.metrics_protocol import NO_METRICS
from app.repositories.embeddings.tensorrt_runtime import gpu_memory
from app.repositories.metrics.prometheus import PrometheusMetrics
from app.routes.api.access import rest_route
from app.routes.api.request_utils import RequestError
from app.routes.mcp.scope_resolver import parse_scopes, resolve_permitted_tools
from app.routes.mcp.tool_metadata_registry import register_all_tools_metadata
from app.routes.mcp.tool_registry import ToolRegistry
from app.routes.server_state import AximemMCP
from app.services.memory_service import MemoryService
from app.services.re_embedding_service import ReEmbeddingService
from tests.metrics_support import value
from tests.token_limit_support import memory_with_tokens

LIMIT = 445
SECONDS_AT_MOST = 30  # what a call, a step or a batch of these tests takes at most: a clock reading is a million


def assert_a_duration(metrics: PrometheusMetrics, histogram: str, **labels: str) -> None:
    """The time the histogram has summed is the time of work that took no time at all, not a reading of a clock."""
    assert 0 <= value(metrics, f"{histogram}_sum", **labels) < SECONDS_AT_MOST, histogram


@pytest.fixture
def metrics():
    return PrometheusMetrics("test")


@pytest.fixture
def engines_report_to(metrics, monkeypatch, tensorrt_embedder, tensorrt_reranker):
    """The shared engines send their batch times to ``metrics`` for the length of the test."""
    for engine in (tensorrt_embedder, tensorrt_reranker):
        monkeypatch.setattr(engine, "metrics", NO_METRICS)  # puts the sink the engine had back when the test ends
        engine.report_to(metrics)


@pytest.fixture
async def repo(qdrant_stack, tensorrt_embedder, tensorrt_reranker, metrics, monkeypatch):
    """A repository with the real embedder and reranker that reports to ``metrics``, reranking on."""
    monkeypatch.setattr(settings, "RERANKING_ENABLED", True)
    return qdrant_stack.memory_repository(tensorrt_embedder, tensorrt_reranker, metrics)


def small(name: str, **fields) -> MemoryCreate:
    return MemoryCreate(
        title=name, content=f"A short note about the cache, {name}", context="Small", keywords=["cache"], tags=["note"],
        **fields,
    )


# ---- the tool registry --------------------------------------------------------------------------------------


@pytest.fixture
def fake_tools(metrics):
    """A registry that reports to ``metrics``, holding four tools that end in the four ways a call can end."""
    registry = ToolRegistry(metrics)

    async def fine(**_arguments):
        return "done"

    async def refuses(**_arguments):
        raise ValueError("the argument is wrong")

    async def conflicts(**_arguments):
        raise ConflictError("kept changing")

    async def breaks(**_arguments):
        raise RuntimeError("secret detail of the server")

    for name, implementation in (("fine", fine), ("refuses", refuses), ("conflicts", conflicts), ("breaks", breaks)):
        registry.register(
            name=name, category=ToolCategory.MEMORY, description=name, parameters=[], returns="text",
            implementation=implementation,
        )
    return registry


async def test_every_way_a_tool_call_can_end_is_counted_under_the_name_of_the_tool(fake_tools, metrics):
    await fake_tools.execute("fine", {})
    await fake_tools.execute("fine", {})
    for name, error in (("refuses", ValueError), ("conflicts", ConflictError), ("breaks", RuntimeError)):
        with pytest.raises(error):
            await fake_tools.execute(name, {})

    assert value(metrics, "aximem_tool_calls_total", tool="fine", outcome="ok") == 2
    assert value(metrics, "aximem_tool_calls_total", tool="refuses", outcome="rejected") == 1
    assert value(metrics, "aximem_tool_calls_total", tool="conflicts", outcome="conflict") == 1
    assert value(metrics, "aximem_tool_calls_total", tool="breaks", outcome="error") == 1
    assert value(metrics, "aximem_conflicts_total") == 1
    assert value(metrics, "aximem_tool_call_duration_seconds_count", tool="fine") == 2
    assert value(metrics, "aximem_tool_call_duration_seconds_count", tool="breaks") == 1
    assert_a_duration(metrics, "aximem_tool_call_duration_seconds", tool="fine")
    assert_a_duration(metrics, "aximem_tool_call_duration_seconds", tool="breaks")


async def test_a_name_that_is_not_registered_is_never_a_label(fake_tools, metrics):
    with pytest.raises(ValueError, match="not found in registry"):
        await fake_tools.execute("a-name-that-nobody-registered", {})

    assert not [
        sample for family in metrics.registry.collect() for sample in family.samples
        if "a-name-that-nobody-registered" in sample.labels.values()
    ]
    assert value(metrics, "aximem_tool_calls_total", tool="a-name-that-nobody-registered", outcome="error") is None


# ---- the REST routes ----------------------------------------------------------------------------------------


def answer_as(how: str | None, tenant: str) -> JSONResponse:
    """The answer of the test route for one way of ending, or the error it raises."""
    match how:
        case "missing":
            return JSONResponse({"error": "Memory not found"}, status_code=404)
        case "bad":
            raise RequestError("Invalid JSON body")
        case "conflict":
            raise ConflictError("kept changing")
        case "conflict-answer":
            return JSONResponse({"error": "kept changing"}, status_code=409)
        case "conflict-request-error":
            raise RequestError("kept changing", status_code=409)
        case "unavailable":
            return JSONResponse({"error": "down"}, status_code=503)
        case "internal":
            return JSONResponse({"error": "broken"}, status_code=500)
        case "too-long":
            raise MemoryTooLongError(500, LIMIT, "reranker")
        case "broken":
            raise RuntimeError("secret detail of the server")
        case _:
            return JSONResponse({"tenant": tenant})


@pytest.fixture
def server(memory_repository, tensorrt_embedder, metrics):
    """A server whose REST routes answer in the five ways a request can end, and that reports to ``metrics``."""
    registry = ToolRegistry()
    register_all_tools_metadata(
        registry=registry,
        memory_service=MemoryService(memory_repository),
        re_embedding_service=ReEmbeddingService(memory_repository, tensorrt_embedder),
        size_limit=memory_repository.size_limit(),
    )
    mcp = AximemMCP("metrics-rest")
    mcp.registry = registry
    scopes = parse_scopes("*")
    mcp._instance_permitted_tools = resolve_permitted_tools(scopes, registry)
    mcp._instance_scopes = scopes
    mcp.metrics = metrics

    async def answering(request, tenant):
        return answer_as(request.query_params.get("how"), tenant.name)

    rest_route(mcp, "GET", "/api/v1/memories")(answering)
    return mcp


async def asked(mcp: AximemMCP, how: str, *, path: str = "/api/v1/memories") -> httpx.Response:
    transport = httpx.ASGITransport(app=mcp.http_app(), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8123") as http:
        return await http.get(path, params={"how": how})


@pytest.mark.parametrize(
    ("how", "status", "outcome"),
    [
        ("served", 200, "ok"),
        ("missing", 404, "rejected"),
        ("bad", 400, "rejected"),
        ("too-long", 400, "rejected"),
        ("conflict", 409, "conflict"),
        ("conflict-answer", 409, "conflict"),
        ("conflict-request-error", 409, "conflict"),
        ("unavailable", 503, "error"),
        ("internal", 500, "error"),
        ("broken", 500, "error"),
    ],
)
async def test_a_rest_request_is_counted_as_a_call_of_the_tool_its_route_stands_for(server, metrics, how, status, outcome):
    response = await asked(server, how)

    assert response.status_code == status
    assert value(metrics, "aximem_tool_calls_total", tool="get_recent_memories", outcome=outcome) == 1
    assert value(metrics, "aximem_tool_call_duration_seconds_count", tool="get_recent_memories") == 1
    assert_a_duration(metrics, "aximem_tool_call_duration_seconds", tool="get_recent_memories")
    assert value(metrics, "aximem_conflicts_total") == (1 if outcome == "conflict" else 0)


async def test_a_request_that_is_not_authorised_is_not_a_tool_call(server, metrics, monkeypatch):
    scopes = parse_scopes("read")
    server._instance_permitted_tools = resolve_permitted_tools(scopes, server.registry)
    server._instance_scopes = scopes
    rest_route(server, "POST", "/api/v1/memories")(lambda request, tenant: JSONResponse({}))

    transport = httpx.ASGITransport(app=server.http_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8123") as http:
        refused = await http.post("/api/v1/memories", json={})

    assert refused.status_code == 403
    assert value(metrics, "aximem_tool_calls_total", tool="create_memory", outcome="rejected") is None
    assert value(metrics, "aximem_tool_call_duration_seconds_count", tool="create_memory") is None


async def test_a_server_that_was_given_no_sink_counts_nothing_and_still_serves(server):
    del server.metrics  # the class default (the sink that records nothing) stands again

    response = await asked(server, "served")

    assert response.status_code == 200


# ---- the memory repository and the service -----------------------------------------------------------------


async def test_a_memory_the_token_limit_refuses_is_counted_on_create_and_on_update(repo, tensorrt_embedder, metrics):
    tenant = uuid4()
    stored = await repo.create_memory(tenant, memory_with_tokens(tensorrt_embedder, LIMIT))
    assert value(metrics, "aximem_memories_refused_token_limit_total") == 0

    with pytest.raises(MemoryTooLongError):
        await repo.create_memory(tenant, memory_with_tokens(tensorrt_embedder, LIMIT + 1))
    assert value(metrics, "aximem_memories_refused_token_limit_total") == 1

    too_long = memory_with_tokens(tensorrt_embedder, LIMIT + 1)
    with pytest.raises(MemoryTooLongError):
        await repo.update_memory(tenant, stored.id, MemoryUpdate(content=too_long.content))
    assert value(metrics, "aximem_memories_refused_token_limit_total") == 2


async def test_keyed_saves_and_the_versions_they_retire_are_counted(repo, metrics):
    tenant = uuid4()
    await repo.create_memory(tenant, small("no key"))
    assert value(metrics, "aximem_keyed_saves_total") == 0

    for version in ("one", "two", "three"):
        await repo.create_memory(tenant, small(version, key="runbook"))

    assert value(metrics, "aximem_keyed_saves_total") == 3
    assert value(metrics, "aximem_superseded_versions_total") == 2


async def test_a_hybrid_query_is_one_step_and_a_rerank_is_another(repo, metrics, engines_report_to):
    tenant = uuid4()
    for name in ("one", "two", "three"):
        await repo.create_memory(tenant, small(name))
    embedded_before = value(metrics, "aximem_embed_batch_duration_seconds_count")

    await repo.search_scored(tenant, "cache", "checking", 2, None, None, None)  # three candidates, two wanted: reranked

    assert value(metrics, "aximem_search_step_duration_seconds_count", step="hybrid") == 1
    assert value(metrics, "aximem_search_step_duration_seconds_count", step="rerank") == 1
    assert value(metrics, "aximem_search_step_duration_seconds_count", step="dense") is None
    assert value(metrics, "aximem_embed_batch_duration_seconds_count") == embedded_before + 1  # the query, one batch
    assert value(metrics, "aximem_rerank_batch_duration_seconds_count") == 1  # three pairs fit one batch of the engine
    assert_a_duration(metrics, "aximem_search_step_duration_seconds", step="hybrid")
    assert_a_duration(metrics, "aximem_search_step_duration_seconds", step="rerank")
    assert_a_duration(metrics, "aximem_rerank_batch_duration_seconds")
    assert_a_duration(metrics, "aximem_embed_batch_duration_seconds")


async def test_without_the_keyword_leg_the_query_is_the_dense_step(repo, metrics, monkeypatch):
    monkeypatch.setattr(settings, "LEXICAL_SEARCH_ENABLED", False)
    tenant = uuid4()
    await repo.create_memory(tenant, small("one"))

    await repo.search_scored(tenant, "cache", "checking", 5, None, None, None)  # fewer candidates than wanted: no rerank

    assert value(metrics, "aximem_search_step_duration_seconds_count", step="dense") == 1
    assert_a_duration(metrics, "aximem_search_step_duration_seconds", step="dense")
    assert value(metrics, "aximem_search_step_duration_seconds_count", step="hybrid") is None
    assert value(metrics, "aximem_search_step_duration_seconds_count", step="rerank") is None


async def test_a_query_with_nothing_to_search_for_times_no_step(repo, metrics):
    await repo.search_scored(uuid4(), "   ", "checking", 5, None, None, None)

    assert value(metrics, "aximem_search_step_duration_seconds_count", step="hybrid") is None


async def test_the_engines_report_their_batches_only_once_they_are_given_a_sink(
    repo, metrics, tensorrt_embedder, tensorrt_reranker,
):
    await repo.create_memory(uuid4(), small("unreported"))
    assert value(metrics, "aximem_embed_batch_duration_seconds_count") == 0

    tensorrt_embedder.report_to(metrics)
    try:
        await repo.create_memory(uuid4(), small("reported"))
    finally:
        tensorrt_embedder.report_to(NO_METRICS)

    assert value(metrics, "aximem_embed_batch_duration_seconds_count") == 1


async def test_only_a_query_that_was_cut_is_counted(repo, metrics, tensorrt_embedder):
    service = MemoryService(repo, metrics)
    tenant = uuid4()
    await repo.create_memory(tenant, small("one"))

    def asked_with(tokens: int) -> MemoryQueryRequest:
        words = " ".join("abcdefghij"[index % 10] for index in range(tokens))
        return MemoryQueryRequest(query=words, query_context="checking", k=2, include_links=0)

    assert (await service.query_memory(tenant, asked_with(30))).query_cut is None
    assert value(metrics, "aximem_queries_cut_total") == 0

    assert (await service.query_memory(tenant, asked_with(700))).query_cut is not None
    assert value(metrics, "aximem_queries_cut_total") == 1


# ---- the start-up measurement of the GPU -------------------------------------------------------------------


def test_the_gpu_memory_measured_at_start_up_is_reported(metrics, tensorrt_embedder, tensorrt_reranker):
    log_tensorrt_models(tensorrt_embedder, tensorrt_reranker, metrics=metrics)

    measured = gpu_memory()
    assert value(metrics, "aximem_gpu_memory_bytes", kind="device_total") == measured.total_bytes
    assert 0 < value(metrics, "aximem_gpu_memory_bytes", kind="device_used") <= measured.total_bytes
    if measured.process_bytes is not None:
        assert value(metrics, "aximem_gpu_memory_bytes", kind="process") > 0


def test_no_gpu_memory_is_reported_when_no_engine_is_local(metrics):
    log_tensorrt_models(None, None, metrics=metrics)

    assert value(metrics, "aximem_gpu_memory_bytes", kind="device_total") is None
