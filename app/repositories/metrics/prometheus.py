# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The Prometheus series of the server, from the standard ``prometheus_client`` library.

``PrometheusMetrics`` turns the events of the ``Metrics`` contract into counters, histograms and gauges in a
registry of its own, and serves that registry over HTTP on an address of its own (``METRICS_LISTEN``), a
server apart from the MCP and REST server: ``prometheus_client.start_http_server`` runs a small WSGI server
on a daemon thread. Counting costs a few microseconds a call; the library's collectors are thread safe, so
the engine threads and the event loop report to it alike.

The series (every one begins ``aximem_``; a counter ends ``_total``):

- ``tool_calls_total{tool,outcome}`` and ``tool_call_duration_seconds{tool}``
- ``search_step_duration_seconds{step}``, ``embed_batch_duration_seconds`` and ``rerank_batch_duration_seconds``
- ``memories_refused_token_limit_total``, ``queries_cut_total``, ``keyed_saves_total``,
  ``superseded_versions_total`` and ``conflicts_total``
- ``gpu_memory_bytes{kind}`` and ``build_info{version}``
- the standard process, garbage collector and platform series of the library

Labels come only from fixed sets: the tool names the registry holds, ``ToolOutcome``, ``SearchStep`` and
``GpuMemoryKind``. No series carries a tenant, a project, a key or any text of a request, so the endpoint
leaks no data and needs no credential.
"""
from typing import NamedTuple

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    Info,
    start_http_server,
)
from prometheus_client.gc_collector import GCCollector
from prometheus_client.platform_collector import PlatformCollector
from prometheus_client.process_collector import ProcessCollector

from app.protocols.metrics_protocol import (
    GpuMemoryKind,
    MetricsEndpoint,
    SearchStep,
    ToolOutcome,
)

NAMESPACE = "aximem"

# Bucket upper bounds, in seconds. A tool call spans a cache hit to a rerank of a whole search; a search step and an
# engine batch are shorter.
TOOL_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)
STEP_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
BATCH_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)


class Series(NamedTuple):
    """A series as the exposition shows it: its name (without the ``aximem_`` prefix), its ``# HELP`` line, its label names."""

    name: str
    help: str
    labels: tuple[str, ...] = ()


BUILD = Series("build", "The version of the running server")
TOOL_CALLS = Series("tool_calls", "Tool calls by tool and how they ended", ("tool", "outcome"))
TOOL_SECONDS = Series("tool_call_duration_seconds", "Time of a tool call, by tool", ("tool",))
CONFLICTS = Series(
    "conflicts",
    "Tool calls that ended in a conflict (HTTP 409 on REST): a write that kept losing to other writers, or whose "
    "outcome cannot be told",
)
SEARCH_SECONDS = Series("search_step_duration_seconds", "Time of a step of a memory query", ("step",))
EMBED_SECONDS = Series(
    "embed_batch_duration_seconds", "Time of one batch on the embedding engine, tokenizing included",
)
RERANK_SECONDS = Series(
    "rerank_batch_duration_seconds", "Time of one batch on the rerank engine, tokenizing included",
)
REFUSED = Series("memories_refused_token_limit", "Memories refused for having more tokens than the models read")
CUT = Series("queries_cut", "Queries longer than the models read, answered with query_cut")
KEYED = Series("keyed_saves", "Memories saved under a key")
SUPERSEDED = Series("superseded_versions", "Older live versions of a key that a save retired")
GPU = Series(
    "gpu_memory_bytes",
    "GPU memory measured when the engines had loaded: held by this process, and used and total on the device",
    ("kind",),
)


class PrometheusMetrics:
    """The ``Metrics`` contract on ``prometheus_client``, in a registry of its own."""

    def __init__(self, version: str) -> None:
        registry = self.registry = CollectorRegistry()
        ProcessCollector(registry=registry)
        PlatformCollector(registry=registry)
        GCCollector(registry=registry)
        Info(BUILD.name, BUILD.help, namespace=NAMESPACE, registry=registry).info({"version": version})
        self._tool_calls = Counter(*TOOL_CALLS, namespace=NAMESPACE, registry=registry)
        self._tool_seconds = Histogram(*TOOL_SECONDS, namespace=NAMESPACE, registry=registry, buckets=TOOL_BUCKETS)
        self._conflicts = Counter(CONFLICTS.name, CONFLICTS.help, namespace=NAMESPACE, registry=registry)
        self._search_seconds = Histogram(*SEARCH_SECONDS, namespace=NAMESPACE, registry=registry, buckets=STEP_BUCKETS)
        self._embed_seconds = Histogram(
            EMBED_SECONDS.name, EMBED_SECONDS.help, namespace=NAMESPACE, registry=registry, buckets=BATCH_BUCKETS,
        )
        self._rerank_seconds = Histogram(
            RERANK_SECONDS.name, RERANK_SECONDS.help, namespace=NAMESPACE, registry=registry, buckets=BATCH_BUCKETS,
        )
        self._refused = Counter(REFUSED.name, REFUSED.help, namespace=NAMESPACE, registry=registry)
        self._cut = Counter(CUT.name, CUT.help, namespace=NAMESPACE, registry=registry)
        self._keyed = Counter(KEYED.name, KEYED.help, namespace=NAMESPACE, registry=registry)
        self._superseded = Counter(SUPERSEDED.name, SUPERSEDED.help, namespace=NAMESPACE, registry=registry)
        self._gpu = Gauge(*GPU, namespace=NAMESPACE, registry=registry)

    def tool_call(self, tool: str, outcome: ToolOutcome, seconds: float) -> None:
        self._tool_calls.labels(tool=tool, outcome=outcome.value).inc()
        self._tool_seconds.labels(tool=tool).observe(seconds)
        if outcome is ToolOutcome.CONFLICT:
            self._conflicts.inc()

    def search_step(self, step: SearchStep, seconds: float) -> None:
        self._search_seconds.labels(step=step.value).observe(seconds)

    def embed_batch(self, seconds: float) -> None:
        self._embed_seconds.observe(seconds)

    def rerank_batch(self, seconds: float) -> None:
        self._rerank_seconds.observe(seconds)

    def memory_refused(self) -> None:
        self._refused.inc()

    def query_cut(self) -> None:
        self._cut.inc()

    def keyed_save(self) -> None:
        self._keyed.inc()

    def superseded_version(self) -> None:
        self._superseded.inc()

    def gpu_memory(self, process_bytes: int | None, used_bytes: int, total_bytes: int) -> None:
        if process_bytes is not None:
            self._gpu.labels(kind=GpuMemoryKind.PROCESS.value).set(process_bytes)
        self._gpu.labels(kind=GpuMemoryKind.DEVICE_USED.value).set(used_bytes)
        self._gpu.labels(kind=GpuMemoryKind.DEVICE_TOTAL.value).set(total_bytes)

    def serve(self, host: str, port: int) -> MetricsEndpoint:
        server, _thread = start_http_server(port, host, self.registry)

        def stop() -> None:
            server.shutdown()
            server.server_close()

        return MetricsEndpoint(host=host, port=server.server_port, stop=stop)
