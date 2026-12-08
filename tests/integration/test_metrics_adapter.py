# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The Prometheus adapter of the metrics contract (app/repositories/metrics/prometheus.py), the sink that records
nothing, and the two settings (``METRICS_ENABLED``, ``METRICS_LISTEN``) that switch the endpoint on.
"""
import urllib.error
import urllib.request

import pytest
from prometheus_client import generate_latest
from prometheus_client.parser import text_string_to_metric_families
from pydantic import ValidationError

from app.config.settings import Settings, parse_metrics_listen
from app.protocols.metrics_protocol import (
    NO_METRICS,
    GpuMemoryKind,
    NoMetrics,
    SearchStep,
    ServesMetrics,
    ToolOutcome,
)
from app.repositories.metrics.prometheus import (
    BATCH_BUCKETS,
    STEP_BUCKETS,
    TOOL_BUCKETS,
    PrometheusMetrics,
)
from tests.metrics_support import value


@pytest.fixture
def metrics():
    return PrometheusMetrics("1.2.3")


def build(monkeypatch, **environment: str) -> Settings:
    for name, setting in environment.items():
        monkeypatch.setenv(name, setting)
    return Settings(_env_file=None)


# ---- the series ---------------------------------------------------------------------------------------------


def test_the_build_info_names_the_version(metrics):
    assert value(metrics, "aximem_build_info", version="1.2.3") == 1.0


def test_a_tool_call_is_counted_by_tool_and_outcome_and_timed_by_tool(metrics):
    metrics.tool_call("create_memory", ToolOutcome.OK, 0.02)
    metrics.tool_call("create_memory", ToolOutcome.OK, 0.3)
    metrics.tool_call("create_memory", ToolOutcome.REJECTED, 0.001)
    metrics.tool_call("query_memory", ToolOutcome.ERROR, 1.5)

    assert value(metrics, "aximem_tool_calls_total", tool="create_memory", outcome="ok") == 2
    assert value(metrics, "aximem_tool_calls_total", tool="create_memory", outcome="rejected") == 1
    assert value(metrics, "aximem_tool_calls_total", tool="query_memory", outcome="error") == 1
    assert value(metrics, "aximem_tool_calls_total", tool="query_memory", outcome="ok") is None
    assert value(metrics, "aximem_tool_call_duration_seconds_count", tool="create_memory") == 3
    assert value(metrics, "aximem_tool_call_duration_seconds_sum", tool="create_memory") == pytest.approx(0.321)
    assert value(metrics, "aximem_tool_call_duration_seconds_bucket", tool="create_memory", le="0.025") == 2
    assert value(metrics, "aximem_tool_call_duration_seconds_bucket", tool="create_memory", le="0.5") == 3
    assert value(metrics, "aximem_tool_call_duration_seconds_bucket", tool="query_memory", le="1.0") == 0


@pytest.mark.parametrize("outcome", list(ToolOutcome))
def test_only_a_conflict_counts_as_a_conflict(metrics, outcome):
    metrics.tool_call("update_memory", outcome, 0.01)

    expected = 1 if outcome is ToolOutcome.CONFLICT else 0
    assert value(metrics, "aximem_conflicts_total") == expected


def test_each_search_step_has_its_own_histogram(metrics):
    metrics.search_step(SearchStep.DENSE, 0.004)
    metrics.search_step(SearchStep.HYBRID, 0.02)
    metrics.search_step(SearchStep.HYBRID, 0.03)
    metrics.search_step(SearchStep.RERANK, 0.2)

    assert value(metrics, "aximem_search_step_duration_seconds_count", step="dense") == 1
    assert value(metrics, "aximem_search_step_duration_seconds_count", step="hybrid") == 2
    assert value(metrics, "aximem_search_step_duration_seconds_sum", step="hybrid") == pytest.approx(0.05)
    assert value(metrics, "aximem_search_step_duration_seconds_count", step="rerank") == 1
    assert value(metrics, "aximem_search_step_duration_seconds_bucket", step="rerank", le="0.25") == 1
    assert value(metrics, "aximem_search_step_duration_seconds_bucket", step="rerank", le="0.1") == 0


def test_engine_batches_are_timed_apart(metrics):
    metrics.embed_batch(0.01)
    metrics.embed_batch(0.02)
    metrics.rerank_batch(0.3)

    assert value(metrics, "aximem_embed_batch_duration_seconds_count") == 2
    assert value(metrics, "aximem_embed_batch_duration_seconds_sum") == pytest.approx(0.03)
    assert value(metrics, "aximem_rerank_batch_duration_seconds_count") == 1
    assert value(metrics, "aximem_rerank_batch_duration_seconds_bucket", le="0.5") == 1
    assert value(metrics, "aximem_rerank_batch_duration_seconds_bucket", le="0.25") == 0


def test_the_events_without_a_label_are_counters_of_their_own(metrics):
    metrics.memory_refused()
    metrics.query_cut()
    metrics.query_cut()
    metrics.keyed_save()
    metrics.keyed_save()
    metrics.keyed_save()
    metrics.superseded_version()

    assert value(metrics, "aximem_memories_refused_token_limit_total") == 1
    assert value(metrics, "aximem_queries_cut_total") == 2
    assert value(metrics, "aximem_keyed_saves_total") == 3
    assert value(metrics, "aximem_superseded_versions_total") == 1


def test_nothing_is_counted_that_did_not_happen(metrics):
    for name in (
        "aximem_memories_refused_token_limit_total", "aximem_queries_cut_total", "aximem_keyed_saves_total",
        "aximem_superseded_versions_total", "aximem_conflicts_total", "aximem_embed_batch_duration_seconds_count",
    ):
        assert value(metrics, name) == 0, name


def test_the_gpu_memory_is_a_gauge_by_kind(metrics):
    metrics.gpu_memory(process_bytes=1_400_000_000, used_bytes=2_700_000_000, total_bytes=25_000_000_000)

    assert value(metrics, "aximem_gpu_memory_bytes", kind=GpuMemoryKind.PROCESS.value) == 1_400_000_000
    assert value(metrics, "aximem_gpu_memory_bytes", kind="device_used") == 2_700_000_000
    assert value(metrics, "aximem_gpu_memory_bytes", kind="device_total") == 25_000_000_000


def test_a_process_memory_that_nvml_cannot_report_is_left_out_not_reported_as_zero(metrics):
    metrics.gpu_memory(process_bytes=None, used_bytes=2, total_bytes=3)

    assert value(metrics, "aximem_gpu_memory_bytes", kind="process") is None
    assert value(metrics, "aximem_gpu_memory_bytes", kind="device_used") == 2


def test_the_standard_process_series_of_the_library_are_served_too(metrics):
    assert value(metrics, "python_gc_objects_collected_total", generation="0") is not None
    assert value(metrics, "process_resident_memory_bytes") is not None
    assert [
        sample for family in metrics.registry.collect() if family.name == "python_info" for sample in family.samples
    ]


def test_the_standard_series_are_in_the_registry_of_the_sink_and_not_in_the_global_one():
    from prometheus_client import REGISTRY

    before = {family.name for family in REGISTRY.collect()}

    PrometheusMetrics("1")

    assert {family.name for family in REGISTRY.collect()} == before


def test_two_sinks_do_not_share_a_registry():
    first, second = PrometheusMetrics("1"), PrometheusMetrics("2")

    first.keyed_save()

    assert value(first, "aximem_keyed_saves_total") == 1
    assert value(second, "aximem_keyed_saves_total") == 0


# The series of the server as a dashboard or an alert rule names them: (name, type, label names). A rename, a change of
# type or of labels is a break of that contract, so it must fail here and not be noticed on a Grafana panel.
SERIES = [
    ("aximem_build_info", "gauge", ["version"]),
    ("aximem_tool_calls", "counter", ["outcome", "tool"]),
    ("aximem_tool_call_duration_seconds", "histogram", ["tool"]),
    ("aximem_conflicts", "counter", []),
    ("aximem_search_step_duration_seconds", "histogram", ["step"]),
    ("aximem_embed_batch_duration_seconds", "histogram", []),
    ("aximem_rerank_batch_duration_seconds", "histogram", []),
    ("aximem_memories_refused_token_limit", "counter", []),
    ("aximem_queries_cut", "counter", []),
    ("aximem_keyed_saves", "counter", []),
    ("aximem_superseded_versions", "counter", []),
    ("aximem_gpu_memory_bytes", "gauge", ["kind"]),
]


def exposed_series(metrics: PrometheusMetrics) -> list[tuple[str, str, list[str]]]:
    """The series of the server in the text format (name, type, label names), every sample of every one of them taken in."""
    families = text_string_to_metric_families(generate_latest(metrics.registry).decode())
    return [
        (family.name, family.type, sorted({label for sample in family.samples for label in sample.labels} - {"le"}))
        for family in families
        if family.name.startswith("aximem_")
    ]


def test_the_series_are_exactly_the_ones_of_the_contract_with_their_types_and_label_names(metrics):
    metrics.tool_call("get_memory", ToolOutcome.CONFLICT, 0.1)
    metrics.search_step(SearchStep.HYBRID, 0.1)
    metrics.embed_batch(0.1)
    metrics.rerank_batch(0.1)
    metrics.memory_refused()
    metrics.query_cut()
    metrics.keyed_save()
    metrics.superseded_version()
    metrics.gpu_memory(1, 2, 3)

    exposed = exposed_series(metrics)

    created = [(f"{name}_created", "gauge", labels) for name, kind, labels in SERIES if kind in ("counter", "histogram")]
    assert sorted(exposed) == sorted([*SERIES, *created])  # the library adds a ``_created`` series to each counter and histogram


@pytest.mark.parametrize(
    ("histogram", "buckets"),
    [
        ("aximem_tool_call_duration_seconds", TOOL_BUCKETS),
        ("aximem_search_step_duration_seconds", STEP_BUCKETS),
        ("aximem_embed_batch_duration_seconds", BATCH_BUCKETS),
        ("aximem_rerank_batch_duration_seconds", BATCH_BUCKETS),
    ],
)
def test_each_histogram_has_the_bucket_bounds_made_for_its_durations(metrics, histogram, buckets):
    metrics.tool_call("get_memory", ToolOutcome.OK, 0.1)
    metrics.search_step(SearchStep.HYBRID, 0.1)
    metrics.embed_batch(0.1)
    metrics.rerank_batch(0.1)

    bounds = sorted(
        float(sample.labels["le"]) for family in metrics.registry.collect() if family.name == histogram
        for sample in family.samples if sample.name == f"{histogram}_bucket"
    )

    assert bounds == [*sorted(buckets), float("inf")]


def test_the_label_sets_are_the_fixed_sets_of_the_documentation():
    assert {outcome.value for outcome in ToolOutcome} == {"ok", "rejected", "conflict", "error"}
    assert {step.value for step in SearchStep} == {"dense", "hybrid", "rerank"}
    assert {kind.value for kind in GpuMemoryKind} == {"process", "device_used", "device_total"}


# ---- serving ------------------------------------------------------------------------------------------------


def fetch(port: int, path: str = "/metrics"):
    return urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5)


def test_the_endpoint_serves_the_text_format_until_it_is_stopped(metrics):
    metrics.tool_call("get_memory", ToolOutcome.OK, 0.01)
    endpoint = metrics.serve("127.0.0.1", 0)
    try:
        assert endpoint.host == "127.0.0.1"
        assert endpoint.port > 0
        with fetch(endpoint.port) as response:
            body = response.read().decode()
            assert response.status == 200
            assert response.headers["Content-Type"].startswith("text/plain; version=0.0.4")
        assert 'aximem_tool_calls_total{outcome="ok",tool="get_memory"} 1.0' in body
        assert 'aximem_build_info{version="1.2.3"} 1.0' in body

        metrics.tool_call("get_memory", ToolOutcome.OK, 0.01)  # what happens later is served later
        with fetch(endpoint.port) as response:
            assert 'aximem_tool_calls_total{outcome="ok",tool="get_memory"} 2.0' in response.read().decode()
    finally:
        endpoint.stop()

    with pytest.raises(urllib.error.URLError):
        fetch(endpoint.port)


def test_the_endpoint_is_bound_to_the_address_it_was_given_and_to_no_other(metrics):
    endpoint = metrics.serve("127.0.0.2", 0)  # another address of this machine than the loopback address
    try:
        with urllib.request.urlopen(f"http://127.0.0.2:{endpoint.port}/metrics", timeout=5) as served:
            assert served.status == 200
        with pytest.raises(urllib.error.URLError):
            fetch(endpoint.port)  # 127.0.0.1: the server listens on 127.0.0.2 only
    finally:
        endpoint.stop()


def test_an_address_in_use_is_an_os_error(metrics):
    taken = metrics.serve("127.0.0.1", 0)
    try:
        with pytest.raises(OSError, match="in use"):
            PrometheusMetrics("1").serve("127.0.0.1", taken.port)
    finally:
        taken.stop()


def test_the_sink_that_records_nothing_records_nothing_and_has_nothing_to_serve():
    sink = NoMetrics()

    sink.tool_call("create_memory", ToolOutcome.CONFLICT, 1.0)
    sink.search_step(SearchStep.DENSE, 1.0)
    sink.embed_batch(1.0)
    sink.rerank_batch(1.0)
    sink.memory_refused()
    sink.query_cut()
    sink.keyed_save()
    sink.superseded_version()
    sink.gpu_memory(None, 1, 2)

    assert isinstance(NO_METRICS, NoMetrics)
    assert not isinstance(sink, ServesMetrics)
    assert isinstance(PrometheusMetrics("1"), ServesMetrics)


# ---- the settings -------------------------------------------------------------------------------------------


def test_the_endpoint_is_off_and_on_loopback_by_default(monkeypatch):
    monkeypatch.delenv("METRICS_ENABLED", raising=False)
    monkeypatch.delenv("METRICS_LISTEN", raising=False)

    configured = build(monkeypatch)

    assert configured.METRICS_ENABLED is False
    assert configured.METRICS_LISTEN == "127.0.0.1:9464"
    assert configured.metrics_address == ("127.0.0.1", 9464)


def test_the_endpoint_is_switched_on_by_the_setting(monkeypatch):
    assert build(monkeypatch, METRICS_ENABLED="true").METRICS_ENABLED is True


@pytest.mark.parametrize(
    ("listen", "address"),
    [
        ("127.0.0.1:9464", ("127.0.0.1", 9464)),
        ("192.168.100.10:9464", ("192.168.100.10", 9464)),
        (" 0.0.0.0:65535 ", ("0.0.0.0", 65535)),  # noqa: S104 - the address of a setting, not a bind
        ("localhost:1", ("localhost", 1)),
        ("[::1]:9464", ("::1", 9464)),
        ("[fe80::1]:80", ("fe80::1", 80)),
    ],
)
def test_a_listen_address_is_a_host_and_a_port(monkeypatch, listen, address):
    configured = build(monkeypatch, METRICS_LISTEN=listen)

    assert configured.metrics_address == address
    assert parse_metrics_listen(listen) == address
    assert listen.strip() == configured.METRICS_LISTEN


def test_the_refusal_of_an_address_says_what_an_address_is():
    with pytest.raises(ValueError) as refused:
        parse_metrics_listen("nonsense")

    assert str(refused.value) == (
        "METRICS_LISTEN must be host:port, for example 127.0.0.1:9464 or [::1]:9464, with a port from 1 to 65535"
    )


@pytest.mark.parametrize(
    "listen",
    [
        "", "9464", ":9464", "host:", "host:0", "host:65536", "host:-1", "host:+1", "host:12a", "host:١٢",
        "::1:9464", "[::1:9464", "[]:9464", "a:b:9464",
    ],
)
def test_an_address_that_is_not_a_host_and_a_port_stops_start_up_without_repeating_it(monkeypatch, listen):
    with pytest.raises(ValidationError, match="METRICS_LISTEN must be host:port") as refused:
        build(monkeypatch, METRICS_LISTEN=listen)

    assert "input_value" not in str(refused.value)
