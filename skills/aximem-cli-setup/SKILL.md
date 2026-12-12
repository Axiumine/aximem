---
name: aximem-cli-setup
description: >-
  Set up the Aximem CLI and connect from a terminal — install, point it at a server,
  auth, and verification. Use when connecting a human or headless agent via shell, wiring
  CI with token auth, or (for the operator, with the separate aximem-admin command)
  running a server (serve, Qdrant connection, auth mode, re-embedding, backup). Also
  covers the machine contract: --json output, exit codes, and the discovery ladder.
license: AGPL-3.0-only
disable-model-invocation: true
tags: [cli, setup, auth, operations, terminal]
allowed-tools:
  - Bash(aximem:*)
---

# Setting up the Aximem CLI

The CLI is the shell-native surface: same tool registry as MCP, reachable by anything that
can run a command. Setup ends with a verified round-trip, not an installed binary.

Two commands come from the one package. `aximem` is the client: it talks to a running server over HTTP
and never opens Qdrant. `aximem-admin` is the operator's command: it starts the server, runs backups and
reads the Qdrant key. This skill is about `aximem`; an agent is given `aximem` only (its `allowed-tools`
above names no other command). The last section is for the operator, who runs `aximem-admin` by hand.

## Install

```bash
uv tool install --extra-index-url https://pypi.nvidia.com aximem   # from PyPI, after the first release: puts `aximem` and `aximem-admin` on the PATH
aximem --version
```

The first `aximem` release is pending on PyPI (the earlier name `axmem` holds `0.6.0rc1` and `0.6.0rc2`); until it is out, install from a checkout. Python 3.14 is required, and after the first release `uvx aximem` runs the client without installing. `--extra-index-url` takes the TensorRT packages from NVIDIA's index. From a checkout of the repository (development), `uv tool install .` installs the working tree.
A built wheel (`uv build`) or a pip install needs the NVIDIA index for the TensorRT packages: `uv tool install --extra-index-url https://pypi.nvidia.com dist/aximem-*.whl` or the same flag with `pip install` (the README, section Installing the package, lists every way).
The package has two console scripts: `aximem` (the client) and `aximem-admin` (the operator's command, see the last section).

## Point it at a server

The client has no local mode: it never reaches Qdrant. Connection precedence: `--server URL` > `AXIMEM_SERVER` env >
the user config file. With none of them set, `aximem` ends with exit code 1 and one line that names
`aximem auth login --server URL`. There is no `--local`.

- Set `AXIMEM_TOKEN` (a bearer token: JWT, introspected or static, as the server is configured) in the environment, then
  `aximem auth login --server <url>` checks the connection and saves the server to the user config; or set
  `AXIMEM_SERVER` as well and skip the login. The token is read from the environment only and never stored; there is no
  browser flow. The token names the tenant, and a tenant sees only its own memories. A server on this machine that
  runs `AUTH_MODE=none` needs no token: `aximem auth login --server http://127.0.0.1:8020`.
- The server is started by the operator (`aximem-admin serve`, last section) or is already deployed.

Config merges shell env over `~/.config/aximem/.env`. A `.env` in the working directory cannot
choose the server: the client ignores `AXIMEM_SERVER` there (a cloned repository must not decide where
the token goes), so it names no server and ends as above. Check state anytime with `aximem auth status`.

An old command that moved is refused: `aximem backup`, `restore`, `export`, `import`, `qdrant-check`, `serve`, `re-embed`,
`--transport` and `--re-embed` end with exit code 2 and the line "moved to `aximem-admin <verb>`". Do not run
`aximem-admin` on behalf of the user unless they ask: it needs the Qdrant key, and it is the operator's.

## Verify — the completion criterion

```bash
aximem tools list                          # registry categories come back
aximem memory recent --json                # one real call round-trips
```

Done when: both succeed against the intended server.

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

## Operating a server (the operator's, with `aximem-admin`)

These commands need the Qdrant key and run as the user that holds it. Do not put `aximem-admin` in an agent's allowed
commands; give the agent `aximem` and an HTTP server ([Security: Two CLIs](../../docs/security.md#two-clis)).

- The server starts the TensorRT embedder and reranker first and refuses to start, printing
  `Error: the embedder cannot start: ...` or `the reranker`, when the GPU, the driver or the model files are
  unusable (`docs/gpu-models.md` lists each cause). The in-process commands `aximem-admin memory|tools|call` build the same
  runtime and refuse alike; they are for repair while the server is down, not for daily work.
- The server refuses to start without `AUTH_MODE`. `AUTH_MODE=none` serves one local tenant and is
  accepted only on stdio or on a loopback bind: `AUTH_MODE=none aximem-admin serve --transport http
  --host 127.0.0.1 --port 8020` (or `--transport stdio` for MCP clients that spawn a process, which is the single-user
  setup with no wall). A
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
- Operator commands against the configured Qdrant: `aximem-admin backup`, `aximem-admin restore <dir> --yes` (stop the
  server first; every node's file goes back to the node it came from, so `QDRANT_URL` must list the same nodes
  in the same order), `aximem-admin export <file>` (complete or it fails; refuses when writers made it miss memories and warns when
  the data changed meanwhile: stop the writers for an exact copy), `aximem-admin import <file>`, `aximem-admin qdrant-check` (compares the
  nodes of a cluster; a node it cannot read is reported as such, not as a disagreement).
- Memory ids are UUIDs: `aximem memory get <uuid>`; a number is refused.
- After changing embedding provider, model, precision or the `QDRANT_SHARD_NUMBER`,
  `QDRANT_REPLICATION_FACTOR` or `QDRANT_WRITE_CONSISTENCY_FACTOR` layout (the server refuses to start on
  either mismatch): stop every server (one left running refuses writes with a 409 once the alias has moved to another
  embedder, and must be restarted; a create or edit that the switch overtook says it may be in the previous generation, so look for the memory before repeating it; an import that it overtook ends with an error that says it was written, wholly or in part, and is repeated after the restart), `aximem-admin re-embed --dry-run` to preview, then `aximem-admin re-embed` (batch size
  tunable via `--batch-size`); it also rebuilds the links collection in the new layout. If a run was stopped while it moved
  the links, `serve`, `import`, `backup` and `export` refuse and name `<prefix>_links_relayout`: run `aximem-admin re-embed` again, which copies
  the links back before it embeds anything.

Done when: `/health` answers (HTTP) or an MCP client lists the three meta-tools (stdio).
