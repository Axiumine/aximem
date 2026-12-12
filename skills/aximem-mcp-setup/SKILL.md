---
name: aximem-mcp-setup
description: >-
  Set up an MCP client for Aximem — wire Claude Code, Cursor, Copilot, Codex, Gemini, or
  OpenCode to the server and verify the connection behaves. Covers stdio vs HTTP transport,
  auth and scopes, the three meta-tools every client sees, and delegation to subagents.
license: AGPL-3.0-only
disable-model-invocation: true
tags: [mcp, setup, clients, transport, auth]
allowed-tools:
  - mcp__aximem__discover_aximem_tools
  - mcp__aximem__how_to_use_aximem_tool
  - mcp__aximem__execute_aximem_tool
---

# Setting up an MCP client

Every MCP client sees the same three tools fronting the full registry:
`discover_aximem_tools` (what exists, by category), `how_to_use_aximem_tool` (one
tool's docs and schema), `execute_aximem_tool` (invoke by name with a JSON arguments
object). Roughly 500 tokens of surface, with everything else disclosed at runtime.

## Pick a transport

- **stdio** — the client spawns the server per session: command `aximem-admin serve --transport stdio` with
  `AUTH_MODE=none`, because the server refuses to start without an auth mode and stdio carries no bearer
  token. The first `aximem` release is pending on PyPI; until it is out, `uv tool install .` in a checkout puts `aximem-admin` on the PATH. After it,
  `uvx --from aximem aximem-admin serve --transport stdio` runs it without installing, and `uv tool install --extra-index-url https://pypi.nvidia.com aximem` does the same as the checkout.
  Right for a personal, local setup. The server then runs as the user of the client, with the Qdrant key in that user's reach:
  the single-user setup, with no wall between the agent and the data ([Security: Two CLIs](../../docs/security.md#two-clis)).
- **HTTP** — the client connects to a running server at `<server>/mcp`, e.g.
  `http://localhost:8020/mcp`. Right for a shared or deployed instance; send
  `Authorization: Bearer <token>` unless the server runs `AUTH_MODE=none` on a loopback bind. Use an `https://`
  endpoint for a server that is reachable beyond one machine: the server serves TLS itself when it has
  `SERVER_SSL_CERTFILE` and `SERVER_SSL_KEYFILE`, or a reverse proxy does. With the server under its own OS user, this
  is the setup where the agent cannot read the Qdrant key.

Claude Code, as the worked example:

```bash
claude mcp add aximem -e AUTH_MODE=none -- aximem-admin serve --transport stdio      # stdio (aximem-admin on the PATH)
claude mcp add --transport http aximem https://aximem.example.com/mcp \
  --header "Authorization: Bearer $AXIMEM_TOKEN"                  # HTTP, token
```

Other clients follow the same two shapes (spawn command, or HTTP endpoint) in their own
config format — full per-client walkthroughs live in `docs/connectivity_guide.md` in the
Aximem repo.

## Auth and scopes

The server fails closed: it will not start without `AUTH_MODE`. `AUTH_MODE=none` is the
no-auth single-tenant mode for stdio and loopback binds; deployed servers use bearer tokens
(`jwt`, `introspection` or `static`). The token names the tenant, and a tenant sees only its own
memories. `AXIMEM_SCOPES` on the server
side sets a capability ceiling (e.g. read-only) that both MCP and CLI honour; a client that
should only recall can be scoped so writes are refused. A bearer token's own `scope`/`scp`
claim narrows access further, on the REST routes as well as in the MCP tools (a route answers `403`
for a tool that is not permitted; unrelated scopes such as `openid` are ignored); a token whose
scopes include no Aximem scope (`*`, `read`, `write`, `read:<category>`, `write:<category>`)
is refused every tool.

## Verify — the completion criterion

Behavioural, not configurational:

1. `discover_aximem_tools` returns the tool categories.
2. One `execute_aximem_tool` round-trip returns real data — `get_recent_memories`
   works as a smoke call (an empty `memories` list on a fresh tenant is a pass).

Done when: both pass in the client that was just wired, in a fresh session.

## Delegation boundary

Run Aximem MCP calls in the main conversation — subagents do not inherit MCP tool
access. When work must be delegated to a subagent, give it the CLI surface instead
(`Bash` with the `aximem` client command travels into subagents, against an HTTP server; see `aximem-cli-setup`). Give a
subagent `aximem` and never `aximem-admin`, which is the operator's.
