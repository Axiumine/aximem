---
name: aximem-cli-setup
description: >-
  Set up the Aximem CLI and connect from a terminal — install, local or remote mode,
  auth, and verification. Use when connecting a human or headless agent via shell, wiring
  CI with token auth, or operating a local server (serve, Qdrant connection, auth mode,
  re-embedding, backup). Also covers the machine contract: --json output, exit codes, and
  the discovery ladder.
license: AGPL-3.0-only
disable-model-invocation: true
tags: [cli, setup, auth, operations, terminal]
allowed-tools:
  - Bash(aximem:*)
---

# Setting up the Aximem CLI

The CLI is the shell-native surface: same tool registry as MCP, reachable by anything that
can run a command. Setup ends with a verified round-trip, not an installed binary.

## Install

```bash
uv tool install --extra-index-url https://pypi.nvidia.com aximem   # from PyPI, after the first release: puts `aximem` on the PATH
aximem --version
```

The first `aximem` release is pending on PyPI (the earlier name `axmem` holds `0.6.0rc1` and `0.6.0rc2`); until it is out, install from a checkout. Python 3.14 is required, and after the first release `uvx aximem` runs it without installing. `--extra-index-url` takes the TensorRT packages from NVIDIA's index. From a checkout of the repository (development), `uv tool install .` installs the working tree.
A built wheel (`uv build`) or a pip install needs the NVIDIA index for the TensorRT packages: `uv tool install --extra-index-url https://pypi.nvidia.com dist/aximem-*.whl` or the same flag with `pip install` (the README, section Installing the package, lists every way).
`aximem` is the only console script.

## Choose a mode

Connection precedence: `--local` > `--server URL` > `AXIMEM_SERVER` env > local default.

- **Local** (default): runs in-process against the locally configured Qdrant, with no server
  to start. It builds the same runtime as the server, so the machine needs an NVIDIA GPU
  (driver R580 or newer) and the model files, and the command exits with the cause when they
  are missing (see `docs/gpu-models.md`; `EMBEDDING_PROVIDER` and `RERANKING_PROVIDER=HTTP` or
  `RERANKING_ENABLED=false` are the explicit ways to run without one). Right for a personal
  knowledge base on one machine.
- **Remote**: drives a deployed server. Set `AXIMEM_TOKEN` (a bearer token: JWT,
  introspected or static, as the server is configured) in the environment, then
  `aximem auth login --server <url>` checks the connection and saves the server to the
  user config; or set `AXIMEM_SERVER` as well and skip the login. The token is read from
  the environment only and never stored; there is no browser flow. The token names the
  tenant, and a tenant sees only its own memories. Local mode is the `DEFAULT_TENANT` tenant.

Config merges shell env over `~/.config/aximem/.env`. A `.env` in the working directory cannot
choose the server: the CLI ignores `AXIMEM_SERVER` there (a cloned repository must not decide where
the token goes), stays local and prints a `Note: ./.env sets AXIMEM_SERVER` line on stderr. Check
state anytime with `aximem auth status`.

## Verify — the completion criterion

```bash
aximem tools list                          # registry categories come back
aximem memory recent --json                # one real call round-trips
```

Done when: both succeed against the intended target (local or the remote URL).

## The machine contract

For scripts and agents, pass `--json` on data commands — `tools`, `call` and `memory`
verbs: results are machine JSON, errors arrive as `{"error": ...}` on stderr. `auth`
subcommands are human-oriented and don't take `--json`. Exit codes are contractual — `0`
success, `1` tool or runtime error, `2` usage error. Parse output, branch on exit code.

## The discovery ladder

1. **Curated verbs** for the common paths: `aximem memory search|save|get|recent`
   (`-p/--project <label>` scopes them to a project).
2. **`aximem tools list [--category <c>]`** to discover every registry operation.
3. **`aximem tools info <operation>`** for the schema.
4. **`aximem call <operation> --args '<JSON>'`** to invoke anything the registry has.

The judgment for what to store, query, and link lives in the domain skills
(`aximem-remember`, `aximem-recall`, ...) — the ladder is how the CLI reaches the
same operations.

## Operating a local server

- The server and local CLI mode start the TensorRT embedder and reranker first and refuse to start, printing
  `Error: the embedder cannot start: ...` or `the reranker`, when the GPU, the driver or the model files are
  unusable (`docs/gpu-models.md` lists each cause).
- The server refuses to start without `AUTH_MODE`. `AUTH_MODE=none` serves one local tenant and is
  accepted only on stdio or on a loopback bind: `AUTH_MODE=none aximem serve --transport http
  --host 127.0.0.1 --port 8020` (or `--transport stdio` for MCP clients that spawn a process). A
  server bound to another address needs `AUTH_MODE=jwt`, `introspection` or `static`. A credential-free HTTP
  server also answers `421` to a `Host` that is not `localhost` or a loopback address and `403` to a foreign
  `Origin`, so point `AXIMEM_SERVER` at `http://127.0.0.1:<port>` (or `localhost`), not at another name for the machine.
- The HTTP server speaks plain HTTP unless both `SERVER_SSL_CERTFILE` and `SERVER_SSL_KEYFILE` name PEM files (TLS 1.2 or
  later; the password of an encrypted key is `SERVER_SSL_KEYFILE_PASSWORD`). One without the other, a file that cannot be
  loaded, or a password alone refuses the start with `Error: ...`; plain HTTP beyond loopback logs a warning. Behind a
  TLS-terminating proxy bind to loopback instead. A server certificate from a private authority needs
  `SSL_CERT_FILE=<authority.pem>` in the environment of a command that uses `--server https://...`.
- Storage via env: Qdrant is the only store. `QDRANT_URL` (one node or a comma-separated cluster, default
  `http://127.0.0.1:6333`), `QDRANT_API_KEY`, and `QDRANT_COLLECTION_PREFIX` to keep several deployments apart.
- Operator commands against the configured Qdrant: `aximem backup`, `aximem restore <dir> --yes` (stop the
  server first; every node's file goes back to the node it came from, so `QDRANT_URL` must list the same nodes
  in the same order), `aximem export <file>` (complete or it fails; refuses when writers made it miss memories and warns when
  the data changed meanwhile: stop the writers for an exact copy), `aximem import <file>`, `aximem qdrant-check` (compares the
  nodes of a cluster; a node it cannot read is reported as such, not as a disagreement).
- Memory ids are UUIDs: `aximem memory get <uuid>`; a number is refused.
- After changing embedding provider, model, precision or the `QDRANT_SHARD_NUMBER`,
  `QDRANT_REPLICATION_FACTOR` or `QDRANT_WRITE_CONSISTENCY_FACTOR` layout (the server refuses to start on
  either mismatch): stop every server (one left running refuses writes with a 409 once the alias has moved to another
  embedder, and must be restarted; a create or edit that the switch overtook says it may be in the previous generation, so look for the memory before repeating it; an import that it overtook ends with an error that says it was written, wholly or in part, and is repeated after the restart), `aximem re-embed --dry-run` to preview, then `aximem re-embed` (batch size
  tunable via `--batch-size`); it also rebuilds the links collection in the new layout. If a run was stopped while it moved
  the links, `serve`, `import`, `backup` and `export` refuse and name `<prefix>_links_relayout`: run `aximem re-embed` again, which copies
  the links back before it embeds anything.

Done when: `/health` answers (HTTP) or an MCP client lists the three meta-tools (stdio).
