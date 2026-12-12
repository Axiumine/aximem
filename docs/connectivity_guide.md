This section provides more detailed instructions on how to connect aximem to various AI Agent applications.

> **Install first.** The first `aximem` release is pending: the earlier name of this project, `axmem`, holds `0.6.0rc1` and `0.6.0rc2` on PyPI (they are not Aximem releases and are to be yanked). Until the first `aximem` release is out, install from a checkout (`uv tool install .`),
> a Git URL or a built wheel (see the README) and replace `uvx --from aximem aximem-admin` with `aximem-admin` in every example
> (Python 3.14 is required). After it, the `uvx --from aximem aximem-admin` commands below work as written, and
> `uv tool install --extra-index-url https://pypi.nvidia.com aximem` puts `aximem` (the client) and `aximem-admin` (the operator's
> command, which starts the server) on the `PATH`. `uvx aximem` alone runs the client, not the server.

- [Claude Code](#claude-code)
- [VS Code](#vs-code)
- [Copilot CLI](#copilot-cli)
- [Cursor](#cursor)
- [Codex](#codex)
- [Gemini CLI](#gemini-cli)
- [OpenCode](#opencode)
- [Aximem CLI](#aximem-cli)

## Authentication

Aximem fails closed: a server with no `AUTH_MODE` refuses to start (see the
[Configuration Guide](configuration.md#authentication-configuration)). What that means for a client:

- **STDIO** (the MCP client launches `uvx --from aximem aximem-admin serve --transport stdio` itself): there is no network
  listener and no bearer token, so the server needs `AUTH_MODE=none`. Set it once for every launch in the user config file, or
  add it to the `env` of a client entry:

  ```bash
  mkdir -p ~/.config/aximem && echo "AUTH_MODE=none" >> ~/.config/aximem/.env
  ```

  Every STDIO example below assumes this. All requests are then the one local tenant (`DEFAULT_TENANT`). The server runs as
  the user of the MCP client, with the Qdrant key in that user's reach: this is the single-user setup and nothing stands
  between the agent and the data. For a wall, run the HTTP server under an OS user of its own and use the HTTP examples or the
  `aximem` client ([Security: Two CLIs](security.md#two-clis)).
- **HTTP on this machine**: start the server with `AUTH_MODE=none` and `SERVER_HOST=127.0.0.1`. `AUTH_MODE=none`
  is refused on any other bind address, so the server cannot be exposed without a credential. Reach it as `127.0.0.1`,
  `::1` or `localhost` (or a name listed in `AXIMEM_ALLOWED_HOSTS`): a request with any other `Host` answers `421`, and one with an `Origin` that is not a loopback
  origin (or one named in `CORS_ORIGINS` while `CORS_ENABLED=true`) answers `403`, which keeps a web page from driving it.
- **HTTP on a network**: the server runs `AUTH_MODE=jwt`, `introspection` or `static`, and the client sends
  `Authorization: Bearer <token>`. The token names the tenant, and a tenant sees only its own memories.
  Examples that pass the header are under Claude Code and VS Code; any client that can set a request
  header on a remote MCP server works the same way.

## Claude Code

### STDIO Transport
```bash
claude mcp add --scope user aximem -- uvx --from aximem aximem-admin serve --transport stdio
```

### STDIO with Environment Variables (Google)
```bash
claude mcp add --scope user \
  -e QDRANT_URL=http://localhost:6333 \
  -e QDRANT_API_KEY=your-qdrant-api-key \
  -e EMBEDDING_PROVIDER=Google \
  -e EMBEDDING_MODEL=models/gemini-embedding-001 \
  -e GOOGLE_AI_API_KEY=your-api-key \
  aximem -- uvx --from aximem aximem-admin serve --transport stdio
```

### STDIO with Environment Variables (OpenAI)
```bash
claude mcp add --scope user \
  -e EMBEDDING_PROVIDER=OpenAI \
  -e OPENAI_API_KEY=sk-your-openai-api-key \
  -e EMBEDDING_MODEL=text-embedding-3-small \
  -e EMBEDDING_DIMENSIONS=256 \
  aximem -- uvx --from aximem aximem-admin serve --transport stdio
```

### STDIO with Environment Variables (Ollama)
```bash
claude mcp add --scope user \
  -e EMBEDDING_PROVIDER=Ollama \
  -e OLLAMA_BASE_URL=http://localhost:11434 \
  -e EMBEDDING_MODEL=nomic-embed-text \
  -e EMBEDDING_DIMENSIONS=768 \
  aximem -- uvx --from aximem aximem-admin serve --transport stdio
```

### STDIO with Environment Variables (llama.cpp / OpenAI-compatible)
```bash
claude mcp add --scope user \
  -e EMBEDDING_PROVIDER=OpenAI \
  -e OPENAI_BASE_URL=http://localhost:8080/v1 \
  -e EMBEDDING_MODEL=my-model \
  -e OPENAI_SUPPORTS_DIMENSIONS=false \
  -e EMBEDDING_DIMENSIONS=384 \
  aximem -- uvx --from aximem aximem-admin serve --transport stdio
```

### HTTP Transport
```bash
claude mcp add --transport http --scope user aximem http://localhost:8020/mcp
```

### HTTP Transport with a bearer token
```bash
claude mcp add --transport http --scope user aximem https://aximem.example.com/mcp \
  --header "Authorization: Bearer $AXIMEM_TOKEN"
```


## VS Code

VS Code has built-in MCP support through GitHub Copilot Chat. Configure MCP servers in `.vscode/mcp.json` (workspace-level) or via the command palette (`Ctrl+Shift+P` → `MCP: Open User Configuration`) for user-level configuration.

See [VS Code MCP docs](https://code.visualstudio.com/docs/copilot/customization/mcp-servers) for more info.

### STDIO Transport

```json
{
  "servers": {
    "aximem": {
      "type": "stdio",
      "command": "uvx",
      "args": ["--from", "aximem", "aximem-admin", "serve", "--transport", "stdio"]
    }
  }
}
```

### STDIO with Environment Variables

```json
{
  "servers": {
    "aximem": {
      "type": "stdio",
      "command": "uvx",
      "args": ["--from", "aximem", "aximem-admin", "serve", "--transport", "stdio"],
      "env": {
        "QDRANT_URL": "http://localhost:6333",
        "QDRANT_API_KEY": "${input:qdrant-api-key}",
        "EMBEDDING_PROVIDER": "Google",
        "EMBEDDING_MODEL": "models/gemini-embedding-001",
        "GOOGLE_AI_API_KEY": "${input:google-api-key}"
      }
    }
  },
  "inputs": [
    {
      "type": "promptString",
      "id": "qdrant-api-key",
      "description": "Qdrant API Key",
      "password": true
    },
    {
      "type": "promptString",
      "id": "google-api-key",
      "description": "Google AI API Key",
      "password": true
    }
  ]
}
```

### STDIO with Provenance Tracking

Tag all objects written by this server instance with agent and model identity. Set `ENFORCE_ENV_OVERWRITE=true` to ensure these values cannot be overridden by individual agents.

```json
{
  "servers": {
    "aximem": {
      "type": "stdio",
      "command": "uvx",
      "args": ["--from", "aximem", "aximem-admin", "serve", "--transport", "stdio"],
      "env": {
        "ENCODING_AGENT": "VS Code Copilot",
        "ENCODING_VERSION": "1.0",
        "AGENT_ID": "my-coding-agent",
        "AGENT_VERSION": "1.0",
        "AGENT_MODEL": "claude-sonnet-4-6",
        "ENFORCE_ENV_OVERWRITE": "true"
      }
    }
  }
}
```

### HTTP Transport

```json
{
  "servers": {
    "aximem": {
      "type": "http",
      "url": "http://localhost:8020/mcp"
    }
  }
}
```

### HTTP Transport with a bearer token

```json
{
  "servers": {
    "aximem": {
      "type": "http",
      "url": "https://aximem.example.com/mcp",
      "headers": { "Authorization": "Bearer ${input:aximem-token}" }
    }
  },
  "inputs": [
    {
      "type": "promptString",
      "id": "aximem-token",
      "description": "Aximem bearer token",
      "password": true
    }
  ]
}
```


## Copilot CLI

### STDIO Transport (via /mcp add)

```bash
# Start Copilot CLI
copilot

# Use the /mcp add command interactively
/mcp add
# Enter: Name: aximem, Command: uvx, Arguments: --from aximem aximem-admin serve --transport stdio
# Press Ctrl+S to save
```

### Manual Configuration (~/.copilot/mcp-config.json)

```json
{
  "mcpServers": {
    "aximem": {
      "command": "uvx",
      "args": ["--from", "aximem", "aximem-admin", "serve", "--transport", "stdio"]
    }
  }
}
```

### HTTP Transport

```json
{
  "mcpServers": {
    "aximem": {
      "url": "http://localhost:8020/mcp"
    }
  }
}
```

### Custom Agents & Skills

For enhanced workflows with Aximem, we provide ready-to-use Copilot CLI agents and skills for memory management, search, and knowledge graph exploration.

See [Copilot CLI Integration](copilot-cli/README.md) for installation and usage.


## Cursor
Pasting the following configuration into your Cursor `~/.cursor/mcp.json` file is the recommended approach. You may also install in a specific project by creating `.cursor/mcp.json` in your project folder. See [Cursor MCP docs](https://docs.cursor.com/context/model-context-protocol) for more info.


### STDIO Transport

```json
{
  "mcpServers": {
    "aximem": {
      "command": "uvx",
      "args": ["--from", "aximem", "aximem-admin", "serve", "--transport", "stdio"]
      }
    }
}
```

### HTTP Transport
```json
{
  "mcpServers": {
    "aximem": {
      "url": "http://localhost:8020/mcp"
      }
    }
}
```

[![Install MCP Server](https://cursor.com/deeplink/mcp-install-dark.svg)](cursor://anysphere.cursor-deeplink/mcp/install?name=aximem&config=eyJjb21tYW5kIjoidXZ4IiwiYXJncyI6WyItLWZyb20iLCJheGltZW0iLCJheGltZW0tYWRtaW4iLCJzZXJ2ZSIsIi0tdHJhbnNwb3J0Iiwic3RkaW8iXX0=)


## Codex

### STDIO Transport

```bash
codex mcp add aximem -- uvx --from aximem aximem-admin serve --transport stdio
```

### HTTP Transport

```bash
codex mcp add aximem --url http://localhost:8020/mcp
```



## Gemini CLI

### STDIO Transport

```bash
gemini mcp add aximem -- uvx --from aximem aximem-admin serve --transport stdio
```
### HTTP Transport

```bash
gemini mcp add -t http aximem http://localhost:8020/mcp
```

### Custom Commands

For enhanced workflows with Aximem, we provide ready-to-use Gemini CLI commands for memory management, search, and repository encoding.

See [Gemini CLI Commands](gemini-cli/README.md) for installation and usage.


## OpenCode

Add to your `opencode.json` or `opencode.jsonc` configuration file.

### STDIO Transport

```jsonc
{
  "mcp": {
    "aximem": {
      "type": "local",
      "command": ["uvx", "--from", "aximem", "aximem-admin", "serve", "--transport", "stdio"]
    }
  }
}
```

### STDIO with Provenance Tracking

```jsonc
{
  "mcp": {
    "aximem": {
      "type": "local",
      "command": ["uvx", "--from", "aximem", "aximem-admin", "serve", "--transport", "stdio"],
      "env": {
        "ENCODING_AGENT": "OpenCode",
        "ENCODING_VERSION": "1.3.13",
        "AGENT_ID": "my-coding-agent",
        "AGENT_VERSION": "1.0",
        "AGENT_MODEL": "claude-sonnet-4-6",
        "ENFORCE_ENV_OVERWRITE": "true"
      }
    }
  }
}
```

### HTTP Transport

```jsonc
{
  "mcp": {
    "aximem": {
      "type": "remote",
      "url": "http://localhost:8020/mcp"
    }
  }
}
```

### Custom Commands & Skills

For enhanced workflows with Aximem, we provide ready-to-use OpenCode commands and skills for memory management, search, and repository encoding.

See [OpenCode Integration](opencode/README.md) for installation and usage.

## Aximem CLI

Aximem ships two terminal commands. `aximem` is the client: it executes the same tool registry the meta-tools use, against a
running server, and needs no MCP client. It never opens Qdrant, so there is no local mode. `aximem-admin` is the operator's
command (it starts the server and runs backups); it is not for agents ([Security: Two CLIs](security.md#two-clis)).

### Install

Once the first `aximem` release is on PyPI, this puts `aximem` and `aximem-admin` on the `PATH` (before it, `uv tool install .` in a checkout does):

```bash
uv tool install --extra-index-url https://pypi.nvidia.com aximem
aximem auth login --server https://aximem.example.com     # or: export AXIMEM_SERVER=...
aximem memory search "wsl dns" -c "wsl networking"
aximem memory save "content" --title "Title" --importance 7
```

With neither `--server URL` nor `AXIMEM_SERVER`, `aximem` ends with exit code 1 and a line that names `aximem auth login --server URL`.

### Without installing it

`uvx aximem memory recent --server URL` runs the client from PyPI without installing it (add `--extra-index-url https://pypi.nvidia.com` after `uvx` to take the TensorRT files from NVIDIA's index; a built wheel or a pip install needs that flag too, see [Installing the package](../README.md#installing-the-package)). `uv tool install .` from a
clone installs the checkout instead. To exercise the CLI from a checkout without installing, run the console script through the
project venv - edits apply immediately:

```bash
uv run aximem --help          # top-level help lists the client subcommands
uv run aximem tools list --server URL
uv run aximem memory recent --server URL
```

To keep the `aximem` on your PATH in step with the source you edit, install the checkout editable:

```bash
uv tool install --editable .     # run from the repo root
aximem memory recent
uv tool uninstall aximem   # to remove
```

Bare `aximem` prints its help and starts no server. The MCP server is started by `aximem-admin serve` (or the bare
`aximem-admin`, or `uv run main.py`); `uvx --from . aximem-admin` runs it from a checkout. An old `aximem serve`,
`aximem --transport ...` or `aximem backup` ends with exit code 2 and the line "moved to `aximem-admin <verb>`".

### Remote deployment with a bearer token

Against a server that requires a credential (see
[Configuration Guide](configuration.md#authentication-configuration)). There is no
interactive sign-in: the client sends the bearer token in `AXIMEM_TOKEN` (a JWT, an
introspected token or a static token, as the server is configured). The token is read from the
environment only and is never written to a file.

```bash
export AXIMEM_TOKEN="<token>"

aximem auth login --server https://aximem.example.com
# Checks the connection and credentials, then saves AXIMEM_SERVER to
# ~/.config/aximem/.env

aximem auth status    # server, whether the credentials work (read-only)
aximem memory search "deployment checklist" -c "release prep"   # runs on the server
```

The token names the tenant, so the client reaches only that tenant's memories. Memories can be
grouped under a free-form scope label with `-p/--project` (for example
`aximem memory save "..." --title "..." -p billing`); the label is created on first use.

A server that runs `AUTH_MODE=none` on this machine needs no token: `aximem auth login --server http://127.0.0.1:8020`.

Per-invocation override: `--server URL` targets any deployment. There is no `--local`. `--json` on any tool command emits
machine-readable output for scripting.

### In process, for the operator

`aximem-admin memory`, `aximem-admin tools` and `aximem-admin call` run the same tools in process, against the Qdrant of the
settings, as the `DEFAULT_TENANT` tenant, with no server. They are for repair while the server is down, and they need the
Qdrant key; for daily work use `aximem` against the server.
