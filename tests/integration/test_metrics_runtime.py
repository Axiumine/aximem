# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The metrics endpoint in the running server: what the composition root builds, when the lifespan serves it, and that
no label of any series comes from what a request carries.

The server is the real one (``main.lifespan`` on a real Qdrant node and the real TensorRT models); a request reaches it
over REST and over MCP, with a tenant, a project, a key, a tool name and a text that nobody else would ever write, and
the endpoint is then read over HTTP, as Prometheus reads it.
"""
import errno
import logging
import socket

import httpx
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

import main
from app import bootstrap
from app.bootstrap import (
    build_runtime,
    create_metrics,
    dispose_runtime,
    start_metrics_server,
)
from app.config.settings import settings
from app.protocols.metrics_protocol import (
    NO_METRICS,
    GpuMemoryKind,
    MetricsEndpoint,
    SearchStep,
    ToolOutcome,
)
from app.repositories.metrics.prometheus import PrometheusMetrics
from tests.metrics_support import Scraped, scrape

pytestmark = pytest.mark.usefixtures("qdrant_env")

TENANT = "tenant-Zq7Hostile"
PROJECT = "project-Zq7Hostile"
KEY = "key-Zq7Hostile"
TEXT = "text-Zq7Hostile"
QUERY = "query-Zq7Hostile"
TOOL = "tool-Zq7Hostile"
NO_SUCH_MEMORY = "00000000-0000-0000-0000-000000000000"
SECRETS = (TENANT, PROJECT, KEY, TEXT, QUERY, TOOL, "Zq7Hostile")


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def listen(monkeypatch) -> int:
    """Switch the endpoint on, on a free loopback port, and say which."""
    port = free_port()
    monkeypatch.setattr(settings, "METRICS_ENABLED", True)
    monkeypatch.setattr(settings, "METRICS_LISTEN", f"127.0.0.1:{port}")
    return port


@pytest.fixture
def quiet_logging(monkeypatch):
    """Run the lifespan without reconfiguring the test session's logging."""
    import app.config.logging_config

    monkeypatch.setattr(app.config.logging_config, "configure_logging", lambda **_: None)
    monkeypatch.setattr(main.atexit, "register", lambda *_: None)


@pytest.fixture
def pristine_server():
    """The shared FastMCP instance, with whatever a lifespan attached taken off again."""
    before = dict(vars(main.mcp))
    yield main.mcp
    for name in set(vars(main.mcp)) - set(before):
        delattr(main.mcp, name)
    for name, value in before.items():
        setattr(main.mcp, name, value)


# ---- the composition root -----------------------------------------------------------------------------------


def test_the_sink_is_the_one_that_records_nothing_unless_the_setting_asks_for_more(monkeypatch):
    monkeypatch.setattr(settings, "METRICS_ENABLED", False)

    assert create_metrics() is NO_METRICS


def test_the_prometheus_sink_carries_the_version_of_the_server(monkeypatch):
    monkeypatch.setattr(settings, "METRICS_ENABLED", True)

    sink = create_metrics()

    assert isinstance(sink, PrometheusMetrics)
    assert sink.registry.get_sample_value("aximem_build_info", {"version": settings.SERVICE_VERSION}) == 1.0


def test_the_sink_that_records_nothing_has_nothing_to_serve_and_binds_nothing(listen):
    stop = start_metrics_server(NO_METRICS)

    assert stop() is None
    with pytest.raises(OSError, match="refused"):
        scrape(listen)


def test_the_endpoint_is_served_on_the_address_of_the_setting_until_it_is_stopped(listen):
    sink = PrometheusMetrics("test")

    stop = start_metrics_server(sink)
    try:
        assert 'aximem_build_info{version="test"} 1.0' in scrape(listen).text
    finally:
        stop()

    with pytest.raises(OSError, match="refused"):
        scrape(listen)


class RecordingSink(PrometheusMetrics):
    """A sink that serves nothing and notes the address it was asked to serve on (or fails to bind it)."""

    def __init__(self, failure: OSError | None = None) -> None:
        super().__init__("test")
        self.asked: list[tuple[str, int]] = []
        self.failure = failure

    def serve(self, host: str, port: int) -> MetricsEndpoint:
        self.asked.append((host, port))
        if self.failure is not None:
            raise self.failure
        return MetricsEndpoint(host=host, port=port + 1, stop=lambda: None)


@pytest.fixture
def bootstrap_lines(monkeypatch, caplog):
    """What ``app.bootstrap`` says at INFO (logging set up by a server test disables the loggers that exist)."""
    monkeypatch.setattr(bootstrap.logger, "disabled", False)
    caplog.set_level(logging.INFO, logger=bootstrap.logger.name)
    return lambda: [record.getMessage() for record in caplog.records if record.name == bootstrap.logger.name]


def test_the_sink_is_asked_to_serve_on_the_host_and_port_of_the_setting_and_the_start_says_where(
    monkeypatch, bootstrap_lines,
):
    monkeypatch.setattr(settings, "METRICS_LISTEN", "192.168.100.10:9464")
    sink = RecordingSink()

    stop = start_metrics_server(sink)

    assert sink.asked == [("192.168.100.10", 9464)]
    assert stop is not None
    assert bootstrap_lines() == [
        "Metrics served on 192.168.100.10:9465 (no credential: keep it on loopback or behind a firewall rule)",
    ]


@pytest.mark.parametrize(
    ("failure", "cause"),
    [
        (OSError(errno.EADDRINUSE, "Address already in use"), "Address already in use"),
        (OSError("no code of the system"), "no code of the system"),
    ],
)
def test_an_address_that_cannot_be_bound_is_refused_with_the_cause_the_system_gave(monkeypatch, failure, cause):
    monkeypatch.setattr(settings, "METRICS_LISTEN", "127.0.0.1:9464")

    with pytest.raises(ValueError) as refused:
        start_metrics_server(RecordingSink(failure))

    assert str(refused.value) == f"METRICS_LISTEN cannot be served on 127.0.0.1:9464: {cause}"


def test_an_address_that_is_taken_is_refused_with_a_line_that_names_the_setting(listen):
    taken = PrometheusMetrics("test").serve("127.0.0.1", listen)
    try:
        with pytest.raises(ValueError, match=rf"METRICS_LISTEN cannot be served on 127.0.0.1:{listen}: .*in use"):
            start_metrics_server(PrometheusMetrics("test"))
    finally:
        taken.stop()


async def test_a_runtime_reports_to_one_sink_and_serves_nothing_itself(runtime_settings, listen, tensorrt_embedder, tensorrt_reranker):
    """A command that builds a runtime (the local CLI) must not take the port of the server that runs beside it."""
    taken = PrometheusMetrics("test").serve("127.0.0.1", listen)  # the server that runs beside it
    try:
        runtime = await build_runtime()
    finally:
        taken.stop()
    try:
        sink = runtime.metrics
        assert isinstance(sink, PrometheusMetrics)
        assert runtime.registry._metrics is sink
        assert runtime.services.memory._metrics is sink
        assert runtime.services.memory.memory_repo.metrics is sink
        assert tensorrt_embedder.metrics is sink
        assert tensorrt_reranker.metrics is sink
        assert sink.registry.get_sample_value("aximem_gpu_memory_bytes", {"kind": "device_total"}) > 0
    finally:
        await dispose_runtime(runtime)
        tensorrt_embedder.report_to(NO_METRICS)
        tensorrt_reranker.report_to(NO_METRICS)


async def test_a_runtime_of_a_server_without_the_setting_reports_to_the_sink_that_records_nothing(
    runtime_settings, monkeypatch, tensorrt_embedder,
):
    monkeypatch.setattr(settings, "METRICS_ENABLED", False)

    runtime = await build_runtime()
    try:
        assert runtime.metrics is NO_METRICS
        assert runtime.registry._metrics is NO_METRICS
        assert tensorrt_embedder.metrics is NO_METRICS
    finally:
        await dispose_runtime(runtime)


# ---- the lifespan -------------------------------------------------------------------------------------------


async def test_the_lifespan_serves_the_endpoint_for_as_long_as_the_server_runs(
    runtime_settings, quiet_logging, pristine_server, listen, tensorrt_embedder, tensorrt_reranker,
):
    try:
        async with main.lifespan(main.mcp):
            assert isinstance(pristine_server.metrics, PrometheusMetrics)
            assert "aximem_build_info" in scrape(listen).text
        with pytest.raises(OSError, match="refused"):
            scrape(listen)
    finally:
        tensorrt_embedder.report_to(NO_METRICS)
        tensorrt_reranker.report_to(NO_METRICS)


async def test_the_lifespan_serves_no_endpoint_while_the_setting_is_off(
    runtime_settings, quiet_logging, pristine_server, monkeypatch,
):
    monkeypatch.setattr(settings, "METRICS_ENABLED", False)
    monkeypatch.setattr(PrometheusMetrics, "serve", lambda *_: pytest.fail("the endpoint was started"))

    async with main.lifespan(main.mcp):
        assert pristine_server.metrics is NO_METRICS


async def test_the_lifespan_refuses_to_start_when_the_address_is_taken_and_closes_what_it_opened(
    runtime_settings, quiet_logging, pristine_server, listen, monkeypatch,
):
    closed = []
    real_dispose = main.dispose_runtime

    async def watching(runtime):
        closed.append(runtime)
        await real_dispose(runtime)

    monkeypatch.setattr(main, "dispose_runtime", watching)
    monkeypatch.setattr(main, "_startup_refusal", None)
    taken = PrometheusMetrics("test").serve("127.0.0.1", listen)
    try:
        with pytest.raises(main.StartupRefusedError, match="METRICS_LISTEN cannot be served"):
            async with main.lifespan(main.mcp):
                pytest.fail("the server started")
        assert main._startup_refusal.startswith("METRICS_LISTEN cannot be served")
    finally:
        taken.stop()

    assert len(closed) == 1


# ---- no label comes from a request --------------------------------------------------------------------------

async def test_no_label_value_of_any_series_comes_from_what_a_request_carries(
    runtime_settings, quiet_logging, pristine_server, listen, monkeypatch, tensorrt_embedder, tensorrt_reranker,
):
    """Requests carry a tenant, a project, a key, a text and the name of a tool that does not exist; none of it is in the
    answer of the endpoint, and every label value of the server's own series is of one of the fixed sets."""
    monkeypatch.setattr(settings, "DEFAULT_TENANT", TENANT)
    try:
        async with Client(main.mcp) as client:  # entering the client runs the lifespan of the server
            registered = {tool.name for tool in main.mcp.registry.list_all_tools()}
            await _send_requests(client)
            scraped = scrape(listen)
    finally:
        tensorrt_embedder.report_to(NO_METRICS)
        tensorrt_reranker.report_to(NO_METRICS)

    for secret in SECRETS:
        assert secret not in scraped.text
    assert_labels_are_fixed(scraped, registered)
    # What each request did is counted, under the fixed names
    outcomes = {(labels["tool"], labels["outcome"]) for labels in scraped.labels_of("aximem_tool_calls_total")}
    assert {("create_memory", "ok"), ("query_memory", "ok"), ("get_memory", "rejected")} <= outcomes


def fixed_label_values(registered: set[str]) -> dict[str, set[str]]:
    """The label names a series of the server may have, each with the set its values come from."""
    return {
        "tool": registered,
        "outcome": {outcome.value for outcome in ToolOutcome},
        "step": {step.value for step in SearchStep},
        "kind": {kind.value for kind in GpuMemoryKind},
        "version": {settings.SERVICE_VERSION},
    }


def is_fixed(labels: dict[str, str], fixed: dict[str, set[str]]) -> bool:
    """Whether every label of a sample is of a documented name and its value is of that name's set."""
    return all(label == "le" or value in fixed.get(label, ()) for label, value in labels.items())


def assert_labels_are_fixed(scraped: Scraped, registered: set[str]) -> None:
    """Every sample of the server's own series has only the label names it is documented to have, and each value is of its set."""
    ours = [(name, labels) for name, labels, _ in scraped.samples if name.startswith("aximem_")]
    assert {"aximem_tool_calls_total", "aximem_search_step_duration_seconds_count", "aximem_keyed_saves_total"} <= {
        name for name, _ in ours
    }
    fixed = fixed_label_values(registered)
    assert [(name, labels) for name, labels in ours if not is_fixed(labels, fixed)] == []


def test_the_check_of_the_labels_sees_a_value_or_a_name_that_is_not_of_the_fixed_sets():
    fixed = fixed_label_values({"create_memory"})

    assert is_fixed({"tool": "create_memory", "outcome": "ok"}, fixed)
    assert is_fixed({"step": "hybrid", "le": "0.25"}, fixed)
    assert not is_fixed({"tool": TENANT, "outcome": "ok"}, fixed)
    assert not is_fixed({"tool": "create_memory", "outcome": TEXT}, fixed)
    assert not is_fixed({"tenant": TENANT}, fixed)
    assert not is_fixed({"project": PROJECT}, fixed)


async def _send_requests(client: Client) -> None:
    """Every kind of request, over MCP and over REST, each with the hostile names in it."""
    memory = {
        "title": TEXT, "content": TEXT, "context": TEXT, "keywords": [TEXT], "tags": [TEXT], "importance": 5,
        "project": PROJECT, "key": KEY,
    }
    await client.call_tool("execute_aximem_tool", {"tool_name": "create_memory", "arguments": memory})
    await client.call_tool("execute_aximem_tool", {"tool_name": "create_memory", "arguments": {**memory, "content": TEXT + " v2"}})
    await client.call_tool(
        "execute_aximem_tool",
        {"tool_name": "query_memory", "arguments": {"query": QUERY, "query_context": QUERY, "project": PROJECT}},
    )
    for call in (
        {"tool_name": "get_memory", "arguments": {"memory_id": NO_SUCH_MEMORY}},
        {"tool_name": TOOL, "arguments": {"query": QUERY}},
        {"tool_name": "create_memory", "arguments": {TEXT: TEXT}},
        {"tool_name": "create_memory", "arguments": {"title": TEXT}},
    ):
        with pytest.raises(ToolError):
            await client.call_tool("execute_aximem_tool", call)
    await client.call_tool("how_to_use_aximem_tool", {"tool_name": "create_memory"})
    transport = httpx.ASGITransport(app=main.mcp.http_app(), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8123") as http:
        posted = await http.post("/api/v1/memories", json=memory)
        await http.post("/api/v1/memories/search", json={"query": QUERY, "query_context": QUERY, "project": PROJECT})
        await http.get(f"/api/v1/memories/{posted.json()['id']}")
        await http.get(f"/api/v1/memories/{NO_SUCH_MEMORY}")
        await http.get(f"/api/v1/memories/{TENANT}")  # not an id
        await http.put(f"/api/v1/memories/{posted.json()['id']}", json={"content": ""})  # invalid
        await http.post("/api/v1/memories", content=TEXT, headers={"Content-Type": "text/plain"})  # not JSON
        await http.get(f"/api/v1/{TOOL}")  # a path that is no route
