<p align="center">
  <img src="docs/images/logo.svg" alt="Aximem logo" width="160">
</p>

<h1 align="center">Aximem</h1>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.14-blue" alt="Python 3.14">
  <img src="https://img.shields.io/badge/license-AGPL--3.0-blue" alt="License: AGPL-3.0">
  <img src="https://img.shields.io/badge/CLI-first-purple" alt="CLI first">
  <a href="https://github.com/jlowin/fastmcp">
    <img src="https://img.shields.io/badge/FastMCP-powered-orange" alt="FastMCP">
  </a>
  <a href="https://developer.nvidia.com/tensorrt">
    <img src="https://img.shields.io/badge/TensorRT-powered-orange" alt="TensorRT">
  </a>
  <a href="https://scorecard.dev/viewer/?uri=github.com/Axiumine/aximem">
    <img src="https://api.scorecard.dev/projects/github.com/Axiumine/aximem/badge" alt="OpenSSF Scorecard">
  </a>
  <a href="https://www.bestpractices.dev/projects/16062">
    <img src="https://www.bestpractices.dev/projects/16062/badge" alt="OpenSSF Best Practices">
  </a>
</p>


**Aximem** is a standalone memory server for AI agents, used from the command line with [`aximem`](#cli). Coding agents, your own custom agents and you at a terminal store and retrieve information from the same knowledge base. The CLI is the preferred way in; the same server also speaks the Model Context Protocol (MCP, built on the FastMCP framework) and REST for clients that connect that way. The server is one process and one [Qdrant](https://qdrant.tech/) database: the embeddings model and the reranking model run inside the server on an NVIDIA GPU, so no other service is needed.

> **Aximem** is maintained by [Axiumine](https://github.com/Axiumine). It starts from the
> [Forgetful](https://github.com/ScottRBK/forgetful) codebase by Scott Raisbeck (MIT) and goes
> in directions an upstream-tracking fork cannot. Shipped so far: fewer features, and embeddings and reranking
> computed in this process on an NVIDIA GPU with TensorRT (see [GPU models](docs/gpu-models.md)), so Aximem needs no
> model service on the network, and **Qdrant as the only store** (SQLite, PostgreSQL and Alembic are gone, and
> memory ids are UUIDs). Every change, its reason and its status are listed in
> [docs/changes-from-forgetful.md](docs/changes-from-forgetful.md) and [CHANGELOG.md](CHANGELOG.md).
>
> See [License](#license) for attribution.

---

## Table of Contents

- [Overview](#overview)
- [Aximem and Semantica](#aximem-and-semantica)
- [Features](#features)
- [Quick Start](#quick-start)
- [CLI](#cli)
- [Usage Examples](#usage-examples)
- [How It Works](#how-it-works)
- [Every word you save can be found](#every-word-you-save-can-be-found)
- [Configuration](#configuration)
- [Documentation](#documentation)
- [Contributing](#contributing)
- [License](#license)

---

## Overview
Many of us now work with AI agents, especially in software development. Work and decisions move fast, which makes it hard to keep up with notes and context persistence.

So if you are following something like the [BMAD Method](https://github.com/bmad-code-org/BMAD-METHOD) for example and you want to take the brainstorming session you've just had with Claude on your desktop or phone and use it as the basis of your next Claude Code session, then having a shared knowledge base across the two agents can help with this.

This is just one example. As more agentic applications appear, so will the use cases for sharing data across them.

Knowledge bases are becoming a key infrastructure component for interactions with AI. There are many excellent knowledge base solutions available (many of them free on GitHub), so check them out and find one that works for you, even if it isn't Aximem. Interactions with agents get easier and more rewarding once they know more about you, your work and your previous interactions with them or other AI systems.

What makes **Aximem** different from other memory services is that it takes an opinionated view on how AI agents should store and retrieve data.

**Aximem** imposes the [Zettelkasten principle](https://en.wikipedia.org/wiki/Zettelkasten) when clients wish to record memories, that is, each memory must be atomic (one concept per note). Along with the note (title and content), we also ask the client / agent to provide context around what it was doing when creating the note, along with keywords and tags. With this information we create semantic embeddings and store these to aid with later retrieval and in addition to this we also automatically link the memory to existing memories that have a particular similarity score, allowing for the automatic construction of a knowledge graph.

In this sense **Aximem** becomes a little like Obsidian for AI agents, where the auto linking nudges them in building up a graph of the knowledge.

We find, [as do others (A-MEM: Agentic Memory for LLM Agents)](https://arxiv.org/abs/2502.12110), all this helps in ensuring that when the agent requires relevant information from the memory system later, the correct information is returned.

Memories belong to a **tenant**, the owner of a set of memories, and a tenant never sees another tenant's memories. A memory can also carry an optional **project** scope, a free-form label that groups memories and narrows a search.

### Standalone

Aximem is complete without any other system. With its defaults it needs an NVIDIA GPU with the model files (fetched once from Hugging Face, or copied in), a Qdrant server and a value for `AUTH_MODE`. Remote embeddings (Azure, Google, OpenAI, Ollama or an HTTP gateway), a remote rerank service and JWT or introspection authentication are optional integrations: nothing contacts them unless you select them. The standalone end-to-end test runs the whole memory workflow with only the GPU, the model files and a Qdrant node, and it refuses every other network connection.

Aximem does one job: store, link, rank and retrieve memories. It has no task or plan tracker, document or file store, skills, entity graph or activity stream, and it keeps no user or project registry. A tenant is a name taken from the credential and a project is a label on a memory. Keep the other kinds of information in the tools built for them, such as [Semantica](https://github.com/semantica-agi/semantica) for decision records and for knowledge graphs built from documents and data (see [Aximem and Semantica](#aximem-and-semantica)), and let an agent save the conclusions it draws from them as memories.


```mermaid
flowchart TD
    Client["aximem CLI (preferred), MCP client or HTTP client"] --> Tools["Three meta-tools: discover, how to use, execute"]
    Tools --> Services["Memory services"]
    Services --> Repo["Memory repository"]
    Repo --> Qdrant[("Qdrant: one node or a cluster")]
    Repo --> Models["TensorRT embedder and reranker on the NVIDIA GPU"]
```

[architecture.md](architecture.md) describes the layers, the Qdrant store and the optional integrations in detail.

## Aximem and Semantica

[Semantica](https://github.com/semantica-agi/semantica) is a separate open-source project for knowledge graphs, decision
intelligence and reasoning. Its job is not Aximem's job, and the two fit side by side. Aximem keeps the notes and facts that
agents save and find again. It does not record decisions, extract entities, parse documents or reason over a graph, and it
does not plan to ([roadmap](docs/roadmap.md#not-planned)): use Semantica for those.

| You need | Use | Why |
|---|---|---|
| Notes and facts that agents save and find again, across sessions and clients | Aximem | Atomic memories, automatic links to similar ones, cross-encoder reranking, results trimmed to a token budget |
| Many agents or users writing to one store at once | Aximem | Conditional writes (a lost race answers 409, nothing is overwritten), a tenant per credential |
| Everything on one GPU host, no model service on the network | Aximem | Embedder and reranker run in the server with TensorRT |
| Every saved word findable (no silent truncation) | Aximem | A memory over the models' token window (445 tokens of text with the default models; the server says the exact number for the models it runs) is refused with its count, never cut, so search reads all of what is stored; the agent splits it into linked memories |
| Decision records with reasoning, precedents and causal chains | Semantica | Decision intelligence and provenance are core features |
| A knowledge graph built from your documents and data (ingest, parse, entities, relations) | Semantica | Ingestion pipelines, entity and relation extraction, ontologies |
| Reasoning, graph analytics, RDF and property graphs, W3C standards | Semantica | Reasoning engines (Rete, Datalog, SPARQL), graph analytics, polyglot graph storage |
| No NVIDIA GPU | Semantica, or Aximem with a remote embeddings provider and reranking off or remote | Aximem has no CPU path; Semantica runs on the CPU, with optional GPU support |
| Both | Both | Agents save conclusions in Aximem and decisions in Semantica; a decision can carry memory ids in its metadata |

| | Aximem | Semantica |
|---|---|---|
| Job | Store, link, rank and retrieve memories | Context and knowledge graphs, decision intelligence, reasoning, provenance |
| Store | Qdrant only (one node or a cluster) | Several graph, RDF and vector backends (Neo4j, FalkorDB and others; Qdrant, pgvector and others) |
| Retrieval | Dense vectors plus a BM25 keyword index, fused by RRF, then cross-encoder reranking | Graph traversal, vector search and hybrid search (dense and sparse, fused by RRF) |
| Interfaces | CLI (`aximem` for clients, `aximem-admin` for operators), MCP (stdio or HTTP), REST | Python library, MCP (stdio), REST server, CLI, Explorer UI |
| Authentication | JWT, token introspection or static bearer tokens, one tenant per credential | An API key (`X-API-Key`) on the REST API |
| Runtime | Python 3.14, Linux, NVIDIA GPU | Python 3.11.5 to 3.13, CPU (a GPU is optional) |
| License | AGPL-3.0 | MIT |

The Semantica column follows its own README and `pyproject.toml` on its main branch (December 2026, ahead of its latest PyPI release); check them for what it does today.

## Features
- Configure either **STDIO** or **HTTP** transport mechanism (or stand up two services to support both)
- Fail-closed authentication: JWT, token introspection or static bearer tokens, one tenant per credential; a server with no `AUTH_MODE` refuses to start
- Tenant isolation: a tenant reads and changes only its own memories, over MCP, REST and the CLI
- Meta-tool discovery: only three tools are exposed to the client application to preserve the context window. The server also sends short instructions with its MCP `initialize` answer: when to look something up and how to save.
- Living notes: `create_memory` takes an optional `key`. Saving again with the same project and key stores the new memory as the live one and marks the earlier one obsolete, so the history is kept, search returns only the latest, and two saves at the same moment never leave two live memories ([tool reference](docs/tool_reference.md#living-notes-key)).
- One datastore: [Qdrant](https://qdrant.tech/) 1.20 or newer holds the memories, their links and their vectors, on a single node or on a cluster. No SQL database, no migrations. Every write waits for the server and is made conditional where two writers could meet, so concurrent updates never silently lose one another (a lost race answers 409).
- Stores memories as vectors so they can be retrieved with natural-language queries from AI agents.
- Hybrid search: a keyword leg (a Qdrant full-text index with BM25 scoring on the content) runs beside the vector search, the two are fused by reciprocal rank fusion, and the cross-encoder reranks the result. Exact tokens such as `#2335`, `db2` or `ADR-0042`, which a dense embedding blurs, are found as well as paraphrases. `LEXICAL_SEARCH_ENABLED=false` turns the keyword leg off; see [Search](docs/search.md).
- Cross-encoder reranking to improve recall and precision of memory retrieval. It runs on an NVIDIA GPU with TensorRT 11 in strict fp32 and has no CPU path; see [GPU models](docs/gpu-models.md). A remote rerank service (`RERANKING_PROVIDER=HTTP`) or `RERANKING_ENABLED=false` runs without a GPU.
- Standalone embeddings: the default `TensorRT` provider runs `BAAI/bge-small-en-v1.5` (or any other embedder of the [supported models](docs/gpu-models.md#supported-models): bge, e5, nomic, mxbai, arctic, MiniLM, mpnet, bge-m3) in this process on an NVIDIA GPU (strict fp32; the default pools by CLS and gives unit-length vectors) with no model service on the network. It has no CPU path; see [GPU models](docs/gpu-models.md). Other providers are explicit choices: the optional HTTP embeddings gateway (`EMBEDDING_PROVIDER=gateway`, nothing reads a `GATEWAY_*` setting unless it is selected), Azure, Google, OpenAI or Ollama. Switching providers, models, dimensions, pooling or prefixes needs a re-embed, see [Embedding Migration](docs/embedding_migration.md)
- Automatic linking of semantically similar memories, automating the creation of the knowledge graph.
- No silent truncation: a memory that does not fit the models' 512-token window is refused, not cut, and the reranker shortens the query, never the memory.
- Prometheus metrics, off by default: with `METRICS_ENABLED=true` a small HTTP server of its own (`METRICS_LISTEN`, `127.0.0.1:9464` by default) serves the standard `prometheus_client` text format: tool calls by tool and outcome with their duration, the time of each search step and of each engine batch, the memories refused by the token limit, the queries cut, the keyed saves and the versions they retire, the conflicts, the GPU memory the engines hold and the version. Labels come from fixed sets; no tenant, project, key or text is ever a label, so it needs no credential (see [Metrics](docs/configuration.md#metrics)).

For the complete roadmap, see [Features Roadmap](docs/features_roadmap.md).

---

## Quick Start

### Option 1: From Source

Aximem runs alone: the embeddings model and the reranking model both run in the server process on an
NVIDIA GPU (driver R580 or newer, CUDA 13), so besides Qdrant no other service is needed. The CUDA
runtime and TensorRT 11 come from `uv sync`; nothing else is installed system-wide. Without a visible
GPU, or without the TensorRT libraries or the model files, the server refuses to start and names the
cause; there is no CPU path and no fallback. The first start downloads the two models from Hugging Face
(about 260 MB) and builds one TensorRT engine for each (about 6 to 8 seconds each); later starts load the
cached engines in well under a second. On a host without internet access, copy the model directories
beforehand and set `HF_HUB_OFFLINE=1` ([Model files and offline hosts](docs/gpu-models.md#model-files-and-offline-hosts)). The explicit ways to run
without a GPU are another `EMBEDDING_PROVIDER` and `RERANKING_PROVIDER=HTTP` or `RERANKING_ENABLED=false`.
Details: [GPU models](docs/gpu-models.md).

```bash
git clone -b main https://github.com/Axiumine/aximem.git
cd aximem

# Install dependencies with uv (downloads about 4 GB of TensorRT and CUDA libraries)
uv sync

# Qdrant must be running (see "Qdrant" below). Run the server. It fails closed: with no AUTH_MODE it
# refuses to start. AUTH_MODE=none serves one local tenant and is accepted only on stdio or
# when the HTTP server binds a loopback address (an address of 127.0.0.0/8, or ::1)
QDRANT_URL=http://127.0.0.1:6333 AUTH_MODE=none uv run main.py
```
The memories live in Qdrant. The models and engines are kept in platform-appropriate locations (`~/.local/share/aximem/models` on Linux).

The server starts with stdio transport, which is what MCP clients expect. For HTTP on this machine: `AUTH_MODE=none uv run main.py --transport http --host 127.0.0.1 --port 8020`. To keep `AUTH_MODE=none` out of every command, put it in `~/.config/aximem/.env`.

`uv run main.py` is the operator program: `aximem-admin` (the console script of the installed package) runs the same code, so `aximem-admin serve --transport http` starts the same HTTP server. The `aximem` command is the client and starts no server (see [CLI](#cli)).

**Standalone HTTP server with a static bearer token**, using nothing but the GPU, the model files and Qdrant:

```bash
# the token stays secret; the server is configured with its SHA-256 hash only
TOKEN=$(openssl rand -hex 24)
echo "Authorization: Bearer $TOKEN"
AUTH_MODE=static \
AUTH_STATIC_TOKEN_HASHES="{\"me\": \"$(printf %s "$TOKEN" | sha256sum | cut -d' ' -f1)\"}" \
uv run main.py --transport http --host 0.0.0.0 --port 8020
```

No `EMBEDDING_PROVIDER`, `EMBEDDING_*` or `GATEWAY_*` setting is needed: the defaults are the TensorRT embedder
and the TensorRT reranker. The `/health` route answers without a token once both engines are loaded.

> **Note**: The first `aximem` release is pending: the earlier name of this project, `axmem`, holds `0.6.0rc1` and `0.6.0rc2` on PyPI (they are not Aximem releases and are to be yanked). Until the first `aximem` release is out, install from a checkout (`uv tool install .` puts the `aximem` and `aximem-admin` commands on the `PATH`), a Git URL or a built wheel, and replace `uvx --from aximem aximem-admin` in the client guides with `aximem-admin`. After it, `uv tool install --extra-index-url https://pypi.nvidia.com aximem` puts both commands on the `PATH` and `uvx --from aximem aximem-admin` runs the server without installing, so the commands in the client guides work as written. All the routes are described in [Installing the package](#installing-the-package).

### Installing the package

Aximem is installed from a checkout, a Git URL or a built wheel, and from PyPI once its first release is out (the two PyPI rows below work from then on). The package pins three TensorRT packages (`tensorrt-cu13`, `tensorrt-cu13-bindings`, `tensorrt-cu13-libs`), and a wheel cannot say where they live: NVIDIA's index (`https://pypi.nvidia.com`) holds the real files of all three. On PyPI, `tensorrt-cu13` and `tensorrt-cu13-libs` are placeholders (source packages that fetch the 3.8 GB of libraries from that index while they are built); only `tensorrt-cu13-bindings` is a real wheel there. `--extra-index-url` points the install at NVIDIA's files (no other package of Aximem is on that index, so everything else still comes from PyPI):

| Install from | Command |
|---|---|
| PyPI, with uv | `uv tool install --extra-index-url https://pypi.nvidia.com aximem` |
| PyPI, with pip | `pip install --extra-index-url https://pypi.nvidia.com aximem` |
| a checkout | `uv tool install .` (uv reads the index from `pyproject.toml`) |
| a Git URL, with uv | `uv tool install "git+https://github.com/Axiumine/aximem@main"` (the same) |
| a built wheel (`uv build`), with uv | `uv tool install --extra-index-url https://pypi.nvidia.com dist/aximem-*.whl` |
| a built wheel, with pip | `pip install --extra-index-url https://pypi.nvidia.com dist/aximem-*.whl` |
| a Git URL, with pip | `pip install --extra-index-url https://pypi.nvidia.com "git+https://github.com/Axiumine/aximem@main"` |

The environment needs Python 3.14. The first `aximem` release will be a release candidate; while PyPI holds no stable release of `aximem`, uv and pip pick it without `--pre`. Without the flag the two placeholders still install, but only while `pypi.nvidia.com` is reachable during the install.

### Option 2: Native setup for a shared server

Aximem runs directly on the host; there are no container images or compose files of its own. You need:

- [uv](https://docs.astral.sh/uv/) (it installs the Python 3.14 the project pins in `.python-version`)
- a Qdrant server of version 1.20.0 or newer (the tests run 1.20.3). The server checks the version of every node at start and refuses an older one

```bash
git clone -b main https://github.com/Axiumine/aximem.git
cd aximem
uv sync --locked

# Settings come from environment variables; copy the reference file and edit it
cp .env.example .env
# In it set at least:
#   QDRANT_URL=http://127.0.0.1:6333   QDRANT_API_KEY=...
#   AUTH_MODE=jwt | introspection | static   (a shared server needs a credential, see below)

# Run the HTTP server (stdio is the default transport). Bound to all interfaces by default, it
# needs AUTH_MODE=jwt, introspection or static; AUTH_MODE=none needs SERVER_HOST=127.0.0.1
uv run main.py --transport http --port 8020
```

The HTTP server speaks plain HTTP unless it is given a certificate: set `SERVER_SSL_CERTFILE` and `SERVER_SSL_KEYFILE` (both or
neither; the start refuses one without the other, or a file it cannot load) to serve TLS 1.2 or later itself, or bind to a loopback
address behind a TLS-terminating reverse proxy. A server that is reachable beyond one machine and speaks plain HTTP logs a warning at
start. See [Serve TLS](docs/configuration.md#serve-tls).

To run it as a service, follow [Run Aximem as a systemd service](docs/systemd.md): an example unit that keeps the NVIDIA GPU
working under systemd's hardening, the template of its settings file and a daily export timer, in
[`contrib/systemd/`](contrib/systemd/). Under another service manager, start `aximem-admin serve --transport http` the same way.
Environment variables set in the unit take precedence over the settings files.

**Note**: If no settings file exists, the application uses defaults from `app/config/settings.py`, except
`AUTH_MODE`, which has no default. For all configuration options, see [Configuration Guide](docs/configuration.md).

### Qdrant

Aximem keeps everything in Qdrant, in two collections: `<prefix>_memories` (an alias onto the live generation of the
memories and their vectors) and `<prefix>_links`. `QDRANT_COLLECTION_PREFIX` defaults to `aximem`. The collections are
created at start; an existing collection whose layout differs from the settings, or whose vectors another embedder
made, stops the server with an explanation and is never changed silently (`aximem-admin re-embed` moves the data to a new
layout or embedder).

**One node** is the default (`QDRANT_URL=http://127.0.0.1:6333`). Give the node an API key (`QDRANT__SERVICE__API_KEY`)
and put the same value in `QDRANT_API_KEY`; it is a secret and is never logged. The key admits every tenant of the
instance, so tenant isolation is Aximem's job: use one Qdrant per trust domain.

**A three-node cluster** is the verified profile for availability: list the node URLs in `QDRANT_URL` separated by
commas, and set `QDRANT_SHARD_NUMBER=3`, `QDRANT_REPLICATION_FACTOR=3`, `QDRANT_WRITE_CONSISTENCY_FACTOR=2` before the
first start. Run the nodes with `QDRANT__CLUSTER__ENABLED=true`, the same API key on every node and
`QDRANT__SERVICE__ENFORCE_INTERNAL_AUTH=true`, so the nodes also authenticate to each other. Aximem sends every write
with strong ordering, waits for it, and reads back at quorum consistency. `aximem-admin qdrant-check` reads each node on
its own and reports any node whose points differ; it only reports, repair is the operator's decision.

**Other cluster sizes** are supported: list every node in `QDRANT_URL` and choose the shard number, the replication factor
and the write consistency factor (never above the replication factor) for the nodes you have, see
[docs/configuration.md](docs/configuration.md#qdrant-configuration). Three nodes is the profile the cluster tests verify.

**Backups** have two lines. Qdrant snapshots (`aximem-admin backup`) are the fast restore. The JSONL export
(`aximem-admin export`, restored with `aximem-admin import`) is the second line: it holds the memories and links without
vectors, and an import computes the vectors again with the configured model, so it also moves memories between
embedding models and between Qdrant versions. On a cluster a snapshot is per node and per shard: stop the writers,
check that the nodes agree (`aximem-admin qdrant-check`), snapshot every node, and restore every node's file on the node it
came from (`QDRANT_URL` lists the same nodes in the same order; a node's snapshot holds only the shards it stores), then
check for leftover partial replicas. Aliases are not part of a snapshot. Details:
[Configuration Guide](docs/configuration.md#qdrant-configuration).

> **Warning: three operator commands replace data. Read this before you run them.**
>
> - **`aximem-admin restore <dir> --yes` replaces the memories and links of every tenant in Qdrant with the snapshot's.** What was
>   written after the snapshot was taken is no longer in the live data, and the command keeps no copy of it. Stop every server
>   and take a fresh `aximem-admin backup` (and `aximem-admin export`) first. Without `--yes` it changes nothing.
> - **`aximem-admin export <file>` replaces a file that already has that name, and `<file>.partial`, without asking.** Give it a
>   new name.
> - **`aximem-admin re-embed` starts at once, with no confirmation, and needs every server stopped.** It keeps the previous memory
>   collection, but when the `QDRANT_SHARD_NUMBER`, `QDRANT_REPLICATION_FACTOR` or `QDRANT_WRITE_CONSISTENCY_FACTOR` settings
>   changed it moves the links into a new collection and removes the old links collection. Run `--dry-run` first, and take
>   an `aximem-admin backup` if you want to be able to go back.

### Authentication and tenants

Every request acts as one tenant. `AUTH_MODE` decides how the tenant is found, and the server will not start without it:

| `AUTH_MODE` | Credential | Tenant |
|---|---|---|
| `jwt` | Signed JWT as `Authorization: Bearer` | Claim `tenant_id`, else `tenant`, else `sub` |
| `introspection` | Opaque bearer token checked at an RFC 7662 endpoint | Same claim order |
| `static` | Fixed bearer token per tenant; only its SHA-256 hash is configured (`AUTH_STATIC_TOKEN_HASHES`) | The tenant the token is configured for |
| `none` | None | `DEFAULT_TENANT` |

`AUTH_MODE=none` is accepted only on stdio or on a loopback bind (any address of `127.0.0.0/8`, such as `127.0.0.1`, or `::1`; a host name such as `localhost` does not count); on any other address the server refuses to
start. The check sees the bind address only: if a proxy, a tunnel or a port mapping forwards to the loopback port, every caller
is the default tenant, so use `jwt`, `introspection` or `static` for anything that is not strictly local. A credential-free HTTP server also
answers `421` to a `Host` that is not a loopback name and `403` to a foreign `Origin`, so a web page cannot drive it by DNS rebinding or a
cross-origin POST. `jwt` needs `FASTMCP_SERVER_AUTH_JWT_ISSUER` and `FASTMCP_SERVER_AUTH_JWT_AUDIENCE` (the server refuses to start without them) and a
token with an `exp` claim. `AXIMEM_SCOPES` and the scopes of a token limit the REST routes as they limit the MCP tools (`403` for a tool that is not
permitted). The GitHub and Google OAuth providers and the CLI browser login are removed. See the
[Configuration Guide](docs/configuration.md#authentication-configuration) for the details and for generating a static token hash.

### Connecting to an Agent

For detailed connection guides (Claude Code, Claude Desktop, other clients that support MCP), see [Connectivity Guide](docs/connectivity_guide.md).

- [Claude Code](docs/connectivity_guide.md#claude-code)
- [VS Code](docs/connectivity_guide.md#vs-code)
- [Copilot CLI](docs/connectivity_guide.md#copilot-cli) (includes [custom agents and skills](docs/copilot-cli/README.md))
- [Cursor](docs/connectivity_guide.md#cursor)
- [Codex](docs/connectivity_guide.md#codex)
- [Gemini CLI](docs/connectivity_guide.md#gemini-cli) (includes [custom commands](docs/gemini-cli/README.md))
- [Opencode](docs/connectivity_guide.md#opencode) (includes [custom commands and skills](docs/opencode/README.md))

Add Aximem to your MCP client configuration (replace `/path/to/aximem` with your clone):

**stdio transport (recommended for local use):**
```json
{
  "mcpServers": {
    "aximem": {
      "type": "stdio",
      "command": "uv",
      "args": ["run", "--directory", "/path/to/aximem", "main.py"],
      "env": { "AUTH_MODE": "none" }
    }
  }
}
```

**HTTP transport (for remote or shared use):**
```json
{
  "mcpServers": {
    "aximem": {
      "type": "http",
      "url": "https://aximem.example.com/mcp",
      "headers": { "Authorization": "Bearer <token>" }
    }
  }
}
```

A local HTTP server started with `AUTH_MODE=none` needs no header (`http://localhost:8020/mcp`).

A stdio entry starts the server as the user of the MCP client, with the Qdrant key in that user's reach: it is the single-user
setup, and nothing stands between the agent and the data. For a wall, run the HTTP server under its own OS user and give the
agent an HTTP entry or the `aximem` client ([Security: Two CLIs](docs/security.md#two-clis)).


---

## CLI

Two commands come from the one package:

| Command | For | Reaches the data |
|---|---|---|
| `aximem` | clients and agents: `memory`, `tools`, `call`, `auth` | through a server only, over HTTP |
| `aximem-admin` | operators: `serve`, `re-embed`, `backup`, `restore`, `export`, `import`, `qdrant-check`, and `memory`, `tools`, `call` run in process | Qdrant directly |

`aximem` is a terminal client over the same tool registry the MCP meta-tools use. It talks to a server and never opens Qdrant:
there is no `--local` and no fallback. With neither `--server URL` nor `AXIMEM_SERVER` set it ends with exit code 1 and a line
that names `aximem auth login --server URL`. Its `--help` lists no operator command, so a permission rule can allow `aximem` and
deny `aximem-admin` ([Security: Two CLIs](docs/security.md#two-clis)).

```bash
# From PyPI, once the first aximem release is out (before it: `uv tool install .` in a checkout)
uv tool install --extra-index-url https://pypi.nvidia.com aximem

# Point the client at a server (bearer token from the environment; saves AXIMEM_SERVER to ~/.config/aximem/.env)
export AXIMEM_TOKEN="<token>"
aximem auth login --server https://aximem.example.com
aximem auth status

# Curated verbs for daily use
aximem memory save "Set generateResolvConf false to fix WSL2 DNS" \
    --title "WSL2 DNS fix" --importance 7
aximem memory search "wsl dns" -c "wsl networking" -n 5
aximem memory get 018f2c3e-0000-7000-8000-000000000042
aximem memory recent -n 10 -p my-project

# Generic passthrough to any available tool
aximem tools list --category memory
aximem tools info query_memory
aximem call get_recent_memories --args '{"limit": 5, "project": "homelab"}'

# One server for one call: --server URL
aximem memory search "wsl dns" -c "wsl networking" --server https://aximem.example.com

# Scripting: --json emits machine-readable output
aximem memory search "wsl dns" -c "wsl networking" --json | jq '.primary_memories[0].id'
```

`aximem-admin` is the operator's command, for the host that holds the Qdrant key (see "Qdrant" above):

```bash
aximem-admin serve --transport http --port 8020   # the MCP and REST server
aximem-admin backup                     # snapshot every node into the backup directory
aximem-admin restore <backup-dir> --yes # replaces every tenant's memories and links, see the warning above; stop every server first
aximem-admin export memories.jsonl      # portable, without vectors; replaces a file of that name
aximem-admin import memories.jsonl      # embeds each memory again
aximem-admin qdrant-check               # compare the nodes of a cluster, report only
aximem-admin re-embed --dry-run         # see what a change of model or layout would do
aximem-admin memory search "wsl dns" -c "wsl networking"   # in process, with no server: repair while the server is down
```

The tool commands of `aximem-admin` (`memory`, `tools`, `call`) always run in process, as the `DEFAULT_TENANT` tenant, with no
`--server`. The bare `aximem-admin`, `aximem-admin --transport` and `aximem-admin --re-embed` are the older launcher and keep
working, as does `uv run main.py`, so an MCP client entry that starts the server itself needs no change beyond the command name.

**Moved from `aximem` to `aximem-admin`.** `aximem backup`, `restore`, `export`, `import`, `qdrant-check`, `serve` and
`re-embed`, and the flags `--transport` and `--re-embed`, are refused by `aximem` with exit code 2 and the line "moved to `aximem-admin <verb>`"; nothing runs. `--local` is removed
([Changelog](CHANGELOG.md)). A remote deployment is reached with the bearer token in `AXIMEM_TOKEN`; there is no browser login. See the
[Configuration Guide](docs/configuration.md#cli-configuration) for precedence rules, or walk
through the [`aximem-cli-setup`](skills/aximem-cli-setup/SKILL.md) skill for install,
auth, and verification steps end-to-end.


---

## Usage Examples

Aximem exposes only three meta-tools to MCP clients. The tools available through
`execute_aximem_tool` depend on the permitted scopes. Use
`discover_aximem_tools` for the current runtime catalog.

### Example 1: Project-Scoped Memory

Give a memory a project scope for better organization and scoped retrieval. A project is just a label;
it is created the first time it is used, so there is nothing to set up first.

```python
# Create a memory in the "ecommerce-redesign" project scope
memory = execute_aximem_tool(
    "create_memory",
    {
        "title": "Payment gateway: Stripe chosen over PayPal",
        "content": "Selected Stripe for its API, fees, and fraud detection.",
        "context": "Choosing the payment provider for the redesign",
        "keywords": ["payment", "stripe", "paypal"],
        "tags": ["payment", "decision"],
        "importance": 9,
        "project": "ecommerce-redesign"
    }
)

# Later, query within project scope
results = execute_aximem_tool(
    "query_memory",
    {
        "query": "payment processing implementation",
        "query_context": "Implementing payments for the redesign",
        "project": "ecommerce-redesign"
    }
)
# Returns: Stripe decision + auto-linked related memories
```

### Tool Categories

The catalog covers memories, with an optional project scope on create, update, query and recent.

For complete documentation with extensive examples, see [Complete Tool Reference](docs/tool_reference.md).

---

## How It Works

### Atomic Memory Principle

Inspired by Zettelkasten, each memory stores **one concept**, about 1,200 characters of technical text (the models that search read a fixed window of tokens, see below):
- **Easily titled** – Forces clarity (200 char limit)
- **Self-contained** – Understandable without external context
- **Linkable** – Small units enable precise knowledge graphs

For detailed content, split it into 3-7 atomic memories and link them to each other.

### Automatic Knowledge Graph

When you create a memory:
1. **Embedding generated** – the embeddings model (`bge-small-en-v1.5` on the GPU by default) converts content to a 384-dimensional unit-length vector
2. **Similarity search** – Finds related memories (similarity ≥0.7 by default)
3. **Auto-linking** – Creates bidirectional links to top 3-5 matches (configurable)
4. **Graph traversal** – Queries return primary results + 1-hop linked memories

### Token Budget Management

Prevents context window overflow:
- Configurable budget (default 8K tokens)
- Search finds relevant memories; primary results are then sorted by importance (high first)
- Equal-importance primary results keep their search order, even when nothing is truncated
- Truncates gracefully if over budget
- Respects max memory count (default 20)

This keeps query results within the LLM's context budget.

For vector search and optional cross-encoder reranking, see
[Search Documentation](docs/search.md).

---

## Every word you save can be found

**Every word you save can be found.** Small embedding and reranking models read a fixed window of tokens, 512 for the models Aximem runs, and silently ignore the rest. Technical notes are dense: on a real corpus of 294 agent notes we measured about 3 characters per token, so 2,000 characters already come to 650 to 810 tokens, and 168 of the 294 notes (57%) ran past the window. A memory server that accepts such a note stores all of it, but its end can never be found by meaning.

Aximem never accepts a memory it cannot read in full. It counts each memory with the tokenizer of each local model that reads it and refuses one that does not fit, naming the model that counted, the count and the limit, so the agent splits it into atomic, linked memories. The reranker always reads the whole memory: when a query and a memory do not fit the window together, the query is shortened, never the memory, and the response says how much of the query each step read. A query longer than the window is shortened, and the response says how much of it each step read.

In numbers, with the default models the limit is **445 tokens**, the reranker's 512-token window minus 64 tokens kept for its query (`MEMORY_QUERY_RESERVED_TOKENS`) minus the 3 special tokens of a query and memory pair, counted with the reranker's tokenizer on the labelled text it reads. With a local reranker of another tokenizer family (`BAAI/bge-reranker-base`, whose pair has 4 special tokens) it is **444**. The embedder checks the embedding text it reads against its own window less the special tokens around the text and the tokens of its document prefix: **510** for the default `bge-small`, **508** for e5 (`passage: `), **254** for MiniLM-L6 (window 256), **2042** for nomic read up to 2048 tokens (`MODEL_WINDOW_CAP`). A longer window gives a longer limit and a shorter one a shorter limit, and the number told is the **smaller** of the limits the server holds. A remote embedder or rerank service is counted too when its tokenizer is named: tiktoken knows the OpenAI and Azure OpenAI embedding models (`cl100k_base`, 8191 tokens), and `EMBEDDING_TOKENIZER` or `RERANKING_TOKENIZER` names a tiktoken encoding or the path of a `tokenizer.json` for any other (with `EMBEDDING_WINDOW` or `RERANKING_WINDOW` for the tokens it reads). With no tokenizer named for a remote model there is no token limit for it and only the character limits apply (the 2,000-character limit of the content stays as a first, cheap check in every setup), and the start-up line says so. The server works out which of these it is once its models have loaded, tells clients exactly that number in its instructions and in the descriptions of `create_memory` and `update_memory`, and logs it in one line at start-up (`memory size limit: 445 tokens, counted with the reranker's tokenizer`): look for that line on each machine to confirm it. See [the size of a memory](docs/gpu-models.md#the-size-of-a-memory).

The limit applies to `create_memory` and `update_memory` for each model whose tokenizer the server holds (the local TensorRT embedder and reranker, and a remote model with a tokenizer named). A remote embeddings provider or reranking service with none named tokenizes on its own side, so only the character limits apply to its view. An edit that leaves the text alone (importance, project) is not refused, so memories stored before the limit existed stay editable. `aximem-admin import` and `re-embed` copy the memories they are given and do not check their size.

A query is not refused, since it is the agent's question and not stored data: `query_memory` answers it, and adds `query_cut` (the query's tokens, how many the embedder read, the fewest the reranker read) and a plain warning, only when something was cut. Keep the query a short phrase, under about 50 words, and put the reason in `query_context`, one sentence.

---

## Configuration

**No configuration required** – Aximem uses sensible defaults out of the box.

### Key Settings (Optional)

- `MEMORY_TOKEN_BUDGET` – Max tokens for query results (default: `8000`)
- `MEMORY_QUERY_RESERVED_TOKENS` – Tokens of the reranker's window kept for its query; a memory may have the window (512) minus this minus the special tokens of the reranker's pair, 3 for a BERT reranker (default: `64`, so 445; 444 for `BAAI/bge-reranker-base`)
- `EMBEDDING_TOKENIZER`, `EMBEDDING_WINDOW`, `RERANKING_TOKENIZER`, `RERANKING_WINDOW` – The tokenizer and the window of a remote embedder or of the HTTP reranker, so that their memories are counted too (blank: tiktoken for the OpenAI models, none for another model)
- `EMBEDDING_PROVIDER` – `TensorRT` (default, in-process on the GPU), `Azure`, `Google`, `OpenAI`, `Ollama` or `gateway`
- `EMBEDDING_MODEL` – For `TensorRT`, the Hugging Face repository of the ONNX model: the default `BAAI/bge-small-en-v1.5` or any other embedder of the [supported models](docs/gpu-models.md#supported-models); switching needs a re-embed
- `EMBEDDING_DIMENSIONS` – Vector width (default: `384`); checked against the model at startup (`TensorRT`; a model that can be cut also accepts its narrower widths) and against every reply of a remote provider
- `EMBEDDING_POOLING`, `EMBEDDING_QUERY_PREFIX`, `EMBEDDING_DOCUMENT_PREFIX`, `MODEL_WINDOW_CAP` – How the local embedder pools its vectors, the text written before a search query and before a stored text (every embeddings provider), and the most tokens a local model reads; blank leaves the first three to the model's own files (default: blank, and `512`)
- `RERANKING_ENABLED` – Rerank search results (default: `true`; needs an NVIDIA GPU unless `RERANKING_PROVIDER=HTTP`)
- `RERANKING_PROVIDER` – `TensorRT` (default, local GPU) or `HTTP`
- `LEXICAL_SEARCH_ENABLED`, `LEXICAL_SEARCH_FIELDS`, `LEXICAL_SEARCH_DENSE_WEIGHT` – The keyword leg of search, the memory fields it searches and how much the dense leg counts against it in the fusion (default: on, `["content"]`, `2.0`; a leg can also search `title`, `context` and `keywords`)
- `EMBEDDING_MAX_BATCH`, `RERANKING_MAX_BATCH` – The largest batch of each TensorRT engine, which sets its GPU memory (defaults: `8`, and the value of `DENSE_SEARCH_CANDIDATES`, `20`); see [Choosing the batch sizes](#choosing-the-batch-sizes)
- `MEMORY_NUM_AUTO_LINK` – Auto-link count (default: `3`, set `0` to disable)
- `MEMORY_SIMILARITY_THRESHOLD` – Minimum cosine similarity for auto-links (default: `0.7`)
- `SERVER_PORT` – HTTP server port (default: `8020`)
- `SERVER_SSL_CERTFILE`, `SERVER_SSL_KEYFILE`, `SERVER_SSL_KEYFILE_PASSWORD` – PEM files that make the HTTP server serve TLS (default: empty, plain HTTP); both files or neither
- `AUTH_MODE` – `none`, `jwt`, `introspection` or `static`; no default, the server will not start without it

### Choosing the batch sizes

Each engine reserves GPU memory for its largest batch, so the largest batch is the main lever on GPU memory. Search results are
the same at every value: the golden tests check every score within their tolerance, and a test compares the vectors and scores
of engines with different largest batches (the largest difference measured was 2e-7 in a vector component and 3e-6 in a rerank
score, and the order of the candidates did not change).

| Setting | Default | Lower it | Raise it |
|---|---|---|---|
| `EMBEDDING_MAX_BATCH` (embedder largest batch) | 8 | Less GPU memory. Import and re-embedding take more passes and are a little slower (1,000 memories: 2.8 s at 1, 2.3 s at 8). Search and saving are not affected (1 text per call) | No gain measured above 8 for import and re-embedding. Costs more GPU memory |
| `RERANKING_MAX_BATCH` (reranker largest batch) | Follows `DENSE_SEARCH_CANDIDATES` (20) | Below the candidate count a search takes several passes. Measured, two passes of 10 took 48 ms against 55 ms for one pass of 20, so it saved memory and no time | No gain above the candidate count. Costs more GPU memory |

| Embedder largest batch | GPU memory | Time to embed 1,000 memories |
|---|---|---|
| 1 | 0.38 GiB | 2.8 s |
| 8 (default) | 0.58 GiB | 2.3 s |
| 16 | 0.81 GiB | 2.5 s |
| 32 | 1.26 GiB | 2.7 s |
| 64 (before this change) | 2.18 GiB | 2.9 s |

| Reranker largest batch | GPU memory | One search, 20 candidates |
|---|---|---|
| 10 | 0.63 GiB | 48 ms (2 passes) |
| 20 (default) | 0.91 GiB | 55 ms |
| 32 | 1.24 GiB | 54 ms |
| 64 (before this change) | 2.13 GiB | 55 ms |

The memory is what a server process holds with only that engine loaded, including its 0.22 GiB CUDA context; with the defaults the
embedder and the reranker together hold 1.26 GiB (4.09 GiB before this change), because they share one context. The embedder times
embed 1,000 memory-sized texts (about 360 tokens each) in one call; the reranker times a query against 20 memory-sized
candidates (about 380 tokens a pair). Each time is the fastest of two or three runs on a card that was nearly idle when the run began (an embedder
run is the median of five passes, a reranker run the median of 50 searches). Measured on an RTX PRO 4000 Blackwell (24 GiB), NVIDIA driver
620.70.10, TensorRT 11.4.0.106, strict fp32, on 2026-12-06. The full matrix and the method are in
[GPU models](docs/gpu-models.md#choosing-the-batch-sizes). Changing either value builds a new engine once (about 6 to 8 seconds);
later starts load it from the cache.

For all environment variables with detailed explanations, see [Configuration Guide](docs/configuration.md).

---

## Documentation

### Guides

- [Core Concepts](docs/concepts.md) – Memories, tenants and project scopes explained
- [Complete Tool Reference](docs/tool_reference.md) – Runtime tools and examples
- [REST API Reference](docs/api_reference.md) – HTTP endpoints for web UI integration
- [Configuration Guide](docs/configuration.md) – All environment variables explained
- [Connectivity Guide](docs/connectivity_guide.md) – Connect Claude and other MCP clients
- [Nix Guide](docs/nix.md) – Reproducible dev shell and builds with Nix flakes
- [systemd service](docs/systemd.md) – Run the server as a hardened systemd service: the example unit, the settings file, exports and metrics
- [Search Documentation](docs/search.md) – Embedding pipeline and retrieval architecture
- [Embedding Migration](docs/embedding_migration.md) – Switch embedding providers safely
- [GPU models](docs/gpu-models.md) – NVIDIA host requirements, the embedder and the reranker, TensorRT engine cache, TF32 and GPU memory
- [Features Roadmap](docs/features_roadmap.md) – Planned features and priorities
- [Changelog](CHANGELOG.md) – Notable changes to Aximem by section
- [Changes from Forgetful](docs/changes-from-forgetful.md) – Every difference from upstream, the reason and its status

### Security and project

- [Security policy](SECURITY.md) – How to report a vulnerability privately
- [Security guide](docs/security.md) – The security model of Aximem and how to run it securely
- [Assurance case](docs/assurance-case.md) – Why the security claims of the project hold, and the evidence for each
- [Roadmap](docs/roadmap.md) – What the project plans to do next
- [Governance](GOVERNANCE.md) and [Maintainers](MAINTAINERS.md) – Who decides, who has access and what happens if the lead maintainer is unavailable
- Releases are signed with cosign (keyless) and carry SLSA level 3 provenance and, since `v0.6.0rc2`, a signed CycloneDX SBOM; PyPI files carry a PEP 740 attestation. To check one, see [Checking a release](docs/release.md#checking-a-release).

### External Resources

- [MCP Protocol Specification](https://modelcontextprotocol.io/) – Model Context Protocol docs
- [Qdrant](https://qdrant.tech/) – vector database, the only datastore
- [TensorRT](https://developer.nvidia.com/tensorrt) – GPU inference for the embedder and the reranker
- [Zettelkasten Principle](https://en.wikipedia.org/wiki/Zettelkasten) – Atomic note-taking method

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) first. Aximem runs on NVIDIA GPUs only and will not be made to run on other devices on
request; the one exception is a pull request that adds Apple silicon with an MLX backend. Report a vulnerability as
[SECURITY.md](SECURITY.md) says, not in an issue.

We welcome contributions! Aximem uses integration + E2E testing on a real NVIDIA GPU (the embedder and reranker tests run the actual TensorRT engines; there is no CPU or skip path). Docker is needed to start the real Qdrant node (and the three-node cluster) the suites run against.

See [Contributors Guide](docs/contributors.md) for:
- Testing workflows (integration tests, E2E tests, GitHub Actions)
- Development setup and running from source
- CI/CD pipeline details
- Release process

### Development

Python 3.14 is the supported version. After `uv sync --locked --all-extras --dev`, enable the
Git hooks with `uv run python -m scripts.quality install`. Commits and pushes then run every check of the project as a
gate (lint, shell and workflow lint, type, security, package and wheel, snapshot, coverage (100 %), memory-budget and
mutation gates) described in
[docs/quality-gates.md](docs/quality-gates.md), which also explains how to run or bypass a single gate.

The `pre-push` hook is the GPU gate: hosted GitHub Actions runners have no GPU and run only the static checks, so the
integration, end-to-end and cluster suites, the 100 % coverage gate, the memory budgets and
Qodana run on the machine that pushes, and a push is refused when one fails or when the machine has no NVIDIA GPU or no
Docker daemon.

The maintainer's own GPU machine also runs the GPU checks as a self-hosted runner for pull requests from branches of
this repository ([docs/ci-runner.md](docs/ci-runner.md)).

Before changing code, read the [architecture overview](architecture.md).

---

## License

Copyright (C) 2026 Giovanni Manzoni <dev@giovannimanzoni.com>

Aximem is released under the [GNU Affero General Public License, version 3](LICENSE) (`AGPL-3.0-only`), the skills in
[skills/](skills/) included. If you modify Aximem and let others use it over a network, section 13 of the license
requires you to offer those users the source code of your modified version.

It is derived from [Forgetful](https://github.com/ScottRBK/forgetful), Copyright (c) 2025 Scott Raisbeck, which is
released under the MIT License. The original copyright and permission notice is kept unchanged in
[LICENSE-FORGETFUL-MIT.md](LICENSE-FORGETFUL-MIT.md), as that license requires; the MIT License allows the derived
work to be released under the AGPL.

The models and the NVIDIA libraries that Aximem uses are not part of this release and have licenses of their own: see
[Licenses of the models and libraries](docs/gpu-models.md#licenses-of-the-models-and-libraries). The wheel and the sdist
hold Aximem's source and nothing else: the `package` quality gate, which also checks the files `publish.yml` uploads, refuses
a build that carries model weights, TensorRT engines or NVIDIA libraries.
