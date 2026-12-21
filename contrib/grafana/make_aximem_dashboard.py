# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Generate ``aximem.json``, the Grafana dashboard of the Aximem metrics endpoint (see README.md in this folder).

Sources, by Prometheus job (the job names are the ones in README.md; change the constants below if yours differ):

- ``aximem``: the endpoint of the server itself (``METRICS_ENABLED``), the ``aximem_*`` series;
- ``qdrant``: ``collection_points{id="aximem_*"}``, counted on each replica, so divided by the replication factor;
- ``node_exporter``: ``aximem_backup_*`` from a textfile that a nightly export writes (panels stay empty without it);
- ``dcgm``: the whole GPU, for scale against what Aximem holds.

Run: ``python contrib/grafana/make_aximem_dashboard.py [--output FILE] [--gpu-hostname NAME]``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPLICAS = 2  # QDRANT_REPLICATION_FACTOR of the aximem collections
JOB = 'job="aximem"'
DAY = 86400
GIB = 2**30
DS = {"type": "prometheus", "uid": "${datasource}"}
OUTPUT = Path(__file__).resolve().parent / "aximem.json"
LINKS = f'sum(collection_points{{job="qdrant",id="aximem_links"}}) / {REPLICAS}'
# A re-embedding leaves the old generation of the memories collection beside the live one until it is discarded, and the live
# one normally holds at least as many points, so the larger of the two on each node is the live one.
MEMORIES = f'sum(max by (instance) (collection_points{{job="qdrant",id=~"aximem_memories_.*"}})) / {REPLICAS}'

Target = dict[str, Any]


def tgt(expr: str, legend: str = "", ref: str = "A") -> Target:
    """One Prometheus query of a panel."""
    return {"datasource": DS, "expr": expr, "refId": ref, "legendFormat": legend}


def quantile(p: float, series: str, by: str) -> str:
    """The p-quantile of a histogram over 5 minutes, summed by the labels in ``by`` (each followed by a comma)."""
    return f"histogram_quantile({p}, sum by ({by}le) (rate({series}_bucket{{{JOB}}}[5m])))"


def value_map(*pairs: tuple[int, str, str]) -> list[dict[str, Any]]:
    """Show a value as a word with a colour."""
    options = {str(v): {"text": t, "color": c, "index": i} for i, (v, t, c) in enumerate(pairs)}
    return [{"type": "value", "options": options}]


def steps(*pairs: tuple[float | None, str]) -> dict[str, Any]:
    """Absolute colour thresholds, the first one with no value."""
    return {"mode": "absolute", "steps": [{"color": c, "value": v} for v, c in pairs]}


def fixed_colors(*pairs: tuple[str, str]) -> list[dict[str, Any]]:
    """One fixed colour per series name."""
    return [
        {"matcher": {"id": "byName", "options": n}, "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": c}}]}
        for n, c in pairs
    ]


class Board:
    """The panels of the dashboard, numbered in the order they are added."""

    def __init__(self) -> None:
        self.panels: list[dict[str, Any]] = []

    def row(self, title: str, y: int) -> None:
        """A full-width row heading."""
        self.panels.append(
            {
                "type": "row",
                "title": title,
                "id": len(self.panels) + 1,
                "collapsed": False,
                "gridPos": {"h": 1, "w": 24, "x": 0, "y": y},
                "panels": [],
            },
        )

    def stat(self, title: str, targets: list[Target], pos: tuple[int, int], **opts: Any) -> None:
        """A single-value panel at (x, y); ``w`` and ``h`` default to 4."""
        defaults: dict[str, Any] = {"unit": opts.get("unit", "none"), "mappings": opts.get("mappings", []),
                                    "thresholds": opts.get("th") or steps((None, "green"))}
        if "decimals" in opts:
            defaults["decimals"] = opts["decimals"]
        reduce = {"calcs": ["lastNotNull"], "fields": "", "values": False}
        self.panels.append(
            {
                "type": "stat",
                "title": title,
                "id": len(self.panels) + 1,
                "datasource": DS,
                "description": opts.get("desc", ""),
                "gridPos": {"h": opts.get("h", 4), "w": opts.get("w", 4), "x": pos[0], "y": pos[1]},
                "targets": targets,
                "options": {"colorMode": opts.get("color", "background"), "graphMode": "none",
                            "textMode": opts.get("text", "auto"), "justifyMode": "center", "reduceOptions": reduce},
                "fieldConfig": {"defaults": defaults, "overrides": []},
            },
        )

    def ts(self, title: str, targets: list[Target], pos: tuple[int, int], **opts: Any) -> None:
        """A time series panel at (x, y); ``w`` and ``h`` default to 8, ``bars`` draws bars, ``stack`` stacks the series,
        ``soft_max`` keeps the axis at least that high (without it Grafana draws a series of zeros up to 100)."""
        custom: dict[str, Any] = {"lineWidth": 2, "fillOpacity": 10, "showPoints": "never", "spanNulls": True}
        if opts.get("stack"):
            custom["stacking"] = {"mode": "normal", "group": "A"}
        if opts.get("bars"):
            custom.update({"drawStyle": "bars", "fillOpacity": 60, "lineWidth": 1})
        defaults: dict[str, Any] = {"unit": opts.get("unit", "short"), "custom": custom, "min": 0}
        if "novalue" in opts:
            defaults["noValue"] = opts["novalue"]
        if "soft_max" in opts:
            custom["axisSoftMax"] = opts["soft_max"]
        self.panels.append(
            {
                "type": "timeseries",
                "title": title,
                "id": len(self.panels) + 1,
                "datasource": DS,
                "description": opts.get("desc", ""),
                "gridPos": {"h": opts.get("h", 8), "w": opts.get("w", 8), "x": pos[0], "y": pos[1]},
                "targets": targets,
                "options": {"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
                            "tooltip": {"mode": "multi", "sort": "desc"}},
                "fieldConfig": {"defaults": defaults, "overrides": opts.get("overrides", [])},
            },
        )


def status(b: Board) -> None:
    """The row of single values on top."""
    b.row("Status", 0)
    b.stat("Aximem", [tgt(f"up{{{JOB}}}")], (0, 1), mappings=value_map((1, "UP", "green"), (0, "DOWN", "red")),
           desc="Prometheus reaches the metrics endpoint of Aximem (no data: the server or its host is off)")
    b.stat("Version", [tgt(f"aximem_build_info{{{JOB}}}", "{{version}}")], (4, 1), text="name", color="none",
           desc="Version of the running server")
    b.stat("Memories", [tgt(MEMORIES)], (8, 1), color="none", decimals=0,
           desc=f"Points of the live memories collection on the Qdrant cluster, divided by the {REPLICAS} replicas; includes obsolete "
                "and superseded versions. The old generation that a re-embedding leaves behind is not counted")
    b.stat("Links", [tgt(LINKS)], (12, 1), color="none", decimals=0,
           desc=f"Points of aximem_links on the Qdrant cluster, divided by the {REPLICAS} replicas")
    b.stat("GPU held by Aximem", [tgt(f'aximem_gpu_memory_bytes{{{JOB},kind="process"}}')], (16, 1), unit="bytes",
           th=steps((None, "green"), (2 * GIB, "orange"), (4 * GIB, "red")),
           desc="Measured when the engines loaded: the TensorRT embedder and reranker and their CUDA context")
    b.stat("Last backup", [tgt("time() - max(aximem_backup_last_success_timestamp_seconds)")], (20, 1), unit="s",
           th=steps((None, "green"), (26 * 3600, "orange"), (2 * DAY, "red")),
           desc="Age of the last nightly export, from the node_exporter textfile that the export writes; alert above 26 h")


def tool_calls(b: Board) -> None:
    """Calls, durations and failures by tool."""
    b.row("Tool calls", 5)
    b.ts("Calls per second, by tool", [tgt(f"sum by (tool) (rate(aximem_tool_calls_total{{{JOB}}}[5m]))", "{{tool}}")],
         (0, 6), unit="reqps", stack=True)
    b.ts("p95 time, by tool", [tgt(quantile(0.95, "aximem_tool_call_duration_seconds", "tool, "), "{{tool}}")], (8, 6),
         unit="s", desc="95th percentile over 5 minutes; MCP and REST calls alike")
    b.ts("p50 time, by tool", [tgt(quantile(0.5, "aximem_tool_call_duration_seconds", "tool, "), "{{tool}}")], (16, 6), unit="s")
    not_ok = f'sum by (outcome) (increase(aximem_tool_calls_total{{{JOB},outcome!="ok"}}[$__rate_interval]))'
    b.ts("Calls that did not end ok, by outcome", [tgt(not_ok, "{{outcome}}")], (0, 14), w=12, bars=True,
         novalue="0 (none so far)",
         desc="rejected: the request was refused for what it said (bad argument, missing memory, memory over the token limit); "
              "conflict: a write kept losing to other writers (HTTP 409); error: anything else, logged by the server",
         overrides=fixed_colors(("rejected", "yellow"), ("conflict", "orange"), ("error", "red")))
    share = (f'(sum(rate(aximem_tool_calls_total{{{JOB},outcome="error"}}[10m])) or vector(0)) / '
             f"sum(rate(aximem_tool_calls_total{{{JOB}}}[10m]))")
    b.ts("Error share", [tgt(share, "errors")], (12, 14), w=12, unit="percentunit", soft_max=0.05,
         desc="Suggested alert: above 5% for 10 minutes, with at least 5 calls")


def agents(b: Board) -> None:
    """How agents follow the size guidance."""
    b.row("How agents use it", 22)
    inc = "increase({0}{{" + JOB + "}}[$__rate_interval])"
    b.ts("Memories refused by the token limit", [tgt(inc.format("aximem_memories_refused_token_limit_total"), "refused")],
         (0, 23), w=6, bars=True,
         desc="create/update over the token limit: refused with the count, never cut. Many = agents ignore the split guidance")
    b.ts("Queries cut", [tgt(inc.format("aximem_queries_cut_total"), "cut")], (6, 23), w=6, bars=True,
         desc="Queries longer than the models read, answered with query_cut. Many = agents send whole paragraphs as a query")
    b.ts("Keyed saves and superseded versions",
         [tgt(inc.format("aximem_keyed_saves_total"), "keyed saves", "A"),
          tgt(inc.format("aximem_superseded_versions_total"), "superseded", "B")],
         (12, 23), w=6, bars=True, desc="Living notes: a save under the same project and key retires the live version")
    b.ts("Conflicts", [tgt(inc.format("aximem_conflicts_total"), "conflicts")], (18, 23), w=6, bars=True,
         desc="Writes that ended in a conflict (HTTP 409 on REST)")


def search(b: Board) -> None:
    """Time spent by each search step and each engine batch."""
    b.row("Search", 31)
    b.ts("p95 time per search step", [tgt(quantile(0.95, "aximem_search_step_duration_seconds", "step, "), "{{step}}")],
         (0, 32), w=12, unit="s",
         desc="dense: the vector query alone; hybrid: dense + keyword fused by RRF in one Qdrant request; rerank: the cross-encoder")
    b.ts("p95 engine batch time",
         [tgt(quantile(0.95, "aximem_embed_batch_duration_seconds", ""), "embed", "A"),
          tgt(quantile(0.95, "aximem_rerank_batch_duration_seconds", ""), "rerank", "B")],
         (12, 32), w=12, unit="s",
         desc="One batch on the TensorRT engine, tokenizing included (embedder up to 8, reranker up to 20 per batch)")


def storage(b: Board, gpu_hostname: str) -> None:
    """Storage, GPU, process and backup."""
    sel = f'{{hostname="{gpu_hostname}"}}' if gpu_hostname else ""
    b.row("Storage, GPU, process", 40)
    b.ts("Memories and links",
         [tgt(MEMORIES, "memories", "A"), tgt(LINKS, "links", "B")], (0, 41))
    b.ts("GPU memory",
         [tgt(f'aximem_gpu_memory_bytes{{{JOB},kind="process"}}', "Aximem (at load)", "A"),
          tgt(f"max(DCGM_FI_DEV_FB_USED{sel}) * 1048576", "card in use (live)", "B"),
          tgt(f"max(DCGM_FI_DEV_FB_USED{sel} + DCGM_FI_DEV_FB_FREE{sel}) * 1048576", "card total", "C")],
         (8, 41), unit="bytes",
         desc="Aximem's share is measured once, when the engines load; the card lines come from DCGM every second")
    cpu = [{"matcher": {"id": "byName", "options": "CPU cores"},
            "properties": [{"id": "unit", "value": "short"}, {"id": "custom.axisPlacement", "value": "right"}]}]
    b.ts("Process",
         [tgt(f"process_resident_memory_bytes{{{JOB}}}", "resident memory", "A"),
          tgt(f"rate(process_cpu_seconds_total{{{JOB}}}[5m])", "CPU cores", "B")], (16, 41), unit="bytes", overrides=cpu)
    b.ts("Backup size", [tgt("max(aximem_backup_last_size_bytes)", "last export")], (0, 49), w=12, unit="bytes")
    b.stat("Backup files kept", [tgt("30")], (12, 49), h=8, color="none", desc="The nightly export keeps the 30 newest files")
    b.stat("Qdrant nodes down", [tgt('count(up{job="qdrant"} == 0) or vector(0)')], (16, 49), h=8,
           th=steps((None, "green"), (1, "orange"), (REPLICAS, "red")),
           desc="Qdrant nodes that Prometheus cannot scrape. One down: the cluster still serves, with a replica fewer. As many "
                "as the replication factor: some shards have no replica left")
    b.stat("Dead replicas (cluster)", [tgt('sum(collection_dead_replicas{job="qdrant"})')], (20, 49), h=8,
           th=steps((None, "green"), (1, "red")), desc="Dead shard replicas on the cluster, every collection")


def build(gpu_hostname: str = "") -> dict[str, Any]:
    """The whole dashboard as a Grafana JSON model."""
    board = Board()
    status(board)
    tool_calls(board)
    agents(board)
    search(board)
    storage(board, gpu_hostname)
    prometheus = {"name": "datasource", "label": "Prometheus", "type": "datasource", "query": "prometheus", "current": {},
                  "hide": 0, "includeAll": False, "multi": False, "options": [], "refresh": 1, "regex": ""}
    return {
        "uid": "aximem",
        "title": "Aximem",
        "tags": ["Axiumine", "aximem", "memory"],
        "editable": False,
        "description": "Aximem, the memory server of Claude sessions: tool calls, search steps, how agents follow the size "
                       "guidance, storage on the Qdrant cluster, GPU, backup. Generated by contrib/grafana/make_aximem_dashboard.py.",
        "timezone": "browser",
        "refresh": "30s",
        "time": {"from": "now-24h", "to": "now"},
        "schemaVersion": 41,
        "version": 1,
        "links": [],
        "templating": {"list": [prometheus]},
        "annotations": {"list": []},
        "panels": board.panels,
    }


def main(argv: list[str] | None = None) -> int:
    """Write the dashboard JSON and say where."""
    parser = argparse.ArgumentParser(description="Generate the Aximem Grafana dashboard.")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="file to write (default: aximem.json beside this script)")
    parser.add_argument("--gpu-hostname", default="",
                        help="value of the DCGM label hostname that picks the card; default: every card (max over them)")
    args = parser.parse_args(argv)
    dashboard = build(args.gpu_hostname)
    args.output.write_text(json.dumps(dashboard, indent=1) + "\n", encoding="utf-8")
    sys.stdout.write(f"{args.output}: {len(dashboard['panels'])} panels\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
