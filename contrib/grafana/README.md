# Grafana dashboard

`aximem.json` is a Grafana dashboard for the Prometheus endpoint of the server (`METRICS_ENABLED`, see the
[Metrics section of docs/configuration.md](../../docs/configuration.md#metrics)). It is generated: edit
`make_aximem_dashboard.py` and run it again, never the JSON.

```bash
python contrib/grafana/make_aximem_dashboard.py                      # writes contrib/grafana/aximem.json
python contrib/grafana/make_aximem_dashboard.py --gpu-hostname NAME  # picks one card of a DCGM exporter shared by several hosts
```

[Screenshots of the dashboard](screenshots/README.md) (three images, 1920x1080) show every row.

## What Prometheus must scrape

| Job | Series | Panels |
|---|---|---|
| `aximem` | the metrics endpoint of the server (`aximem_*`, `process_*`) | status, tool calls, agents, search, process |
| `qdrant` | `collection_points` and `collection_dead_replicas` of every node, and `up` of the job | memories, links, nodes down, dead replicas |
| `dcgm` | `DCGM_FI_DEV_FB_USED` and `DCGM_FI_DEV_FB_FREE` | GPU memory (card lines) |
| `node_exporter` | `aximem_backup_*` from a textfile your nightly export writes | last backup, backup size |

A job that is not scraped leaves its panels empty. The Qdrant counts are divided by `REPLICAS` (2, the
`QDRANT_REPLICATION_FACTOR` of the aximem collections); change that constant if yours differs.

## Install

Pick the Prometheus data source in the `Prometheus` variable at the top of the dashboard. Then either import
`aximem.json` in Grafana (Dashboards, New, Import), or provision it from a folder:

```yaml
apiVersion: 1
providers:
  - name: aximem
    type: file
    options:
      path: /etc/grafana/dashboards/aximem
```

with `aximem.json` in that folder. Grafana rereads it within a minute. The dashboard has the uid `aximem` and is not editable in
the UI, so a change always comes from this folder.
