# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Contract for the numbers the server reports about itself (what the Prometheus endpoint shows).

The code that does the work (the tool registry, the REST routes, the memory service, the Qdrant memory
repository, the TensorRT engines) says what happened through ``Metrics``, in the words of the domain: a tool
call and how it ended, a search step and how long it took, a memory the token limit refused. It names no
metrics library. ``PrometheusMetrics`` (``app.repositories.metrics.prometheus``) is the one implementation
that turns these events into series; ``NoMetrics`` is what every collaborator holds until a composition root
gives it another sink, so nothing records anything unless ``METRICS_ENABLED`` asks for it.

Every value a series can carry as a label comes from a fixed set: the name of a registered tool, a
``ToolOutcome``, a ``SearchStep`` or a ``GpuMemoryKind``. Nothing a request carries (tenant, project, key,
query or memory text, the name of a tool that does not exist) is ever a label value.
"""
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable


class ToolOutcome(StrEnum):
    """How a tool call, or a REST request that stands for one, ended."""

    OK = "ok"
    REJECTED = "rejected"  # the request was refused for what it said: an argument, a missing memory, a memory over the limit
    CONFLICT = "conflict"  # a write kept losing to other writers, or its outcome cannot be told (HTTP 409)
    ERROR = "error"  # anything else, which the server logs


class SearchStep(StrEnum):
    """A step of a memory query that is timed on its own.

    Qdrant runs the dense leg, the keyword legs and their fusion in one request, so the time of a hybrid query
    cannot be split among them: it is one step, ``HYBRID``. ``DENSE`` is the request when the keyword leg is off.
    """

    DENSE = "dense"
    HYBRID = "hybrid"
    RERANK = "rerank"


class GpuMemoryKind(StrEnum):
    """Which GPU memory number a gauge sample is."""

    PROCESS = "process"  # held by this process: the engines and the one CUDA context they share
    DEVICE_USED = "device_used"  # in use on the whole device, by every process
    DEVICE_TOTAL = "device_total"


@dataclass(frozen=True)
class MetricsEndpoint:
    """Where the numbers are served, and how to stop serving them."""

    host: str
    port: int
    stop: Callable[[], None]


class Metrics(Protocol):
    """Contract for the sink of the server's own numbers."""

    def tool_call(self, tool: str, outcome: ToolOutcome, seconds: float) -> None:
        """A call of a registered tool ended with ``outcome`` after ``seconds``."""
        ...

    def search_step(self, step: SearchStep, seconds: float) -> None:
        """One step of a memory query took ``seconds``."""
        ...

    def embed_batch(self, seconds: float) -> None:
        """The embedding engine ran one batch in ``seconds``."""
        ...

    def rerank_batch(self, seconds: float) -> None:
        """The rerank engine ran one batch in ``seconds``."""
        ...

    def memory_refused(self) -> None:
        """A memory was refused because it has more tokens than the models read."""
        ...

    def query_cut(self) -> None:
        """A query was longer than the models read, and the answer says so (``query_cut``)."""
        ...

    def keyed_save(self) -> None:
        """A memory was saved under a ``key``."""
        ...

    def superseded_version(self) -> None:
        """A save under a ``key`` retired an older live version of the key."""
        ...

    def gpu_memory(self, process_bytes: int | None, used_bytes: int, total_bytes: int) -> None:
        """The GPU memory the start-up measured after the engines loaded (``process_bytes`` is None when NVML cannot say)."""
        ...


@runtime_checkable
class ServesMetrics(Protocol):
    """What a sink adds when it can show what it recorded over HTTP (the Prometheus adapter).

    ``NoMetrics`` records nothing and so has nothing to serve.
    """

    def serve(self, host: str, port: int) -> MetricsEndpoint:
        """Start serving what has been recorded, on ``host`` and ``port`` (0 picks a free port).

        Raises:
            OSError: When the address cannot be bound
        """
        ...


class NoMetrics:
    """The sink that records nothing: what the server uses when ``METRICS_ENABLED`` is off."""

    def tool_call(self, tool: str, outcome: ToolOutcome, seconds: float) -> None:
        """Nothing is recorded."""

    def search_step(self, step: SearchStep, seconds: float) -> None:
        """Nothing is recorded."""

    def embed_batch(self, seconds: float) -> None:
        """Nothing is recorded."""

    def rerank_batch(self, seconds: float) -> None:
        """Nothing is recorded."""

    def memory_refused(self) -> None:
        """Nothing is recorded."""

    def query_cut(self) -> None:
        """Nothing is recorded."""

    def keyed_save(self) -> None:
        """Nothing is recorded."""

    def superseded_version(self) -> None:
        """Nothing is recorded."""

    def gpu_memory(self, process_bytes: int | None, used_bytes: int, total_bytes: int) -> None:
        """Nothing is recorded."""


NO_METRICS = NoMetrics()


@runtime_checkable
class ReportsMetrics(Protocol):
    """What an adapter adds when it measures its own work (the local TensorRT embedder and reranker).

    The adapters are built once per process and shared by every runtime built in it, and the server builds them
    before its runtime (to refuse a start that cannot work), so the composition root hands them the sink after
    the fact.
    """

    def report_to(self, metrics: Metrics) -> None:
        """Send the measurements of this adapter to ``metrics`` from now on."""
        ...
