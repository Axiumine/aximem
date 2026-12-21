# Dashboard screenshots

The Aximem dashboard ([`aximem.json`](../aximem.json)) in Grafana, dark theme, last 6 hours, on a running server (version
1.0.0). Each image is 1920x1080, taken in kiosk mode, scrolled down the page. Back to the
[dashboard README](../README.md).

## Status and tool calls

![Status row (up, version, memories, links, GPU held by Aximem, age of the last backup) and tool calls (calls per second, p95 and p50 time by tool, calls that did not end ok, error share)](01-status-and-tool-calls.png)

## How agents use it, and search

![How agents use it (memories refused by the token limit, queries cut, keyed saves and superseded versions, conflicts) and search (p95 time per search step and per engine batch)](02-agents-and-search.png)

## Storage, GPU, process

![Search, then storage, GPU and process (memories and links, GPU memory, resident memory and CPU, backup size, backup files kept, Qdrant nodes down, dead replicas)](03-storage-gpu-process.png)
