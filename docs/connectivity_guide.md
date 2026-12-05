This section provides more detailed instructions on how to connect aximem to various AI Agent applications.

> **Install first.** The first `aximem` release is pending: the earlier name of this project, `axmem`, holds `0.6.0rc1` and `0.6.0rc2` on PyPI (they are not Aximem releases and are to be yanked). Until the first `aximem` release is out, install from a checkout (`uv tool install .`),
> a Git URL or a built wheel (see the README) and replace `uvx aximem` with `aximem serve --transport stdio` (or just `aximem`
> for the CLI) in every example (Python 3.14 is required). After it, the `uvx aximem` commands below work as written, and
> `uv tool install --extra-index-url https://pypi.nvidia.com aximem` puts `aximem` on the `PATH`.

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

- **STDIO** (the client launches `uvx aximem` itself): there is no network listener and no bearer
  token, so the server needs `AUTH_MODE=none`. Set it once for every launch in the user config file, or
  add it to the `env` of a client entry:

  ```bash
  mkdir -p ~/.config/aximem && echo "AUTH_MODE=none" >> ~/.config/aximem/.env
  ```

  Every STDIO example below assumes this. All requests are then the one local tenant (`DEFAULT_TENANT`).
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
claude mcp add --scope user aximem uvx aximem
```

### STDIO with Environment Variables (Google)
```bash
claude mcp add --scope user aximem uvx aximem \
  -e QDRANT_URL=http://localhost:6333 \
  -e QDRANT_API_KEY=your-qdrant-api-key \
  -e EMBEDDING_PROVIDER=Google \
  -e EMBEDDING_MODEL=models/gemini-embedding-001 \
  -e GOOGLE_AI_API_KEY=your-api-key
```

### STDIO with Environment Variables (OpenAI)
```bash
claude mcp add --scope user aximem uvx aximem \
  -e EMBEDDING_PROVIDER=OpenAI \
  -e OPENAI_API_KEY=sk-your-openai-api-key \
  -e EMBEDDING_MODEL=text-embedding-3-small \
  -e EMBEDDING_DIMENSIONS=256
```

### STDIO with Environment Variables (Ollama)
```bash
claude mcp add --scope user aximem uvx aximem \
  -e EMBEDDING_PROVIDER=Ollama \
  -e OLLAMA_BASE_URL=http://localhost:11434 \
  -e EMBEDDING_MODEL=nomic-embed-text \
  -e EMBEDDING_DIMENSIONS=768
```

### STDIO with Environment Variables (llama.cpp / OpenAI-compatible)
```bash
claude mcp add --scope user aximem uvx aximem \
  -e EMBEDDING_PROVIDER=OpenAI \
  -e OPENAI_BASE_URL=http://localhost:8080/v1 \
  -e EMBEDDING_MODEL=my-model \
  -e OPENAI_SUPPORTS_DIMENSIONS=false \
  -e EMBEDDING_DIMENSIONS=384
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
      "args": ["aximem"]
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
      "args": ["aximem"],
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
      "args": ["aximem"],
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
# Enter: Name: aximem, Command: uvx, Arguments: aximem
# Press Ctrl+S to save
```

### Manual Configuration (~/.copilot/mcp-config.json)

```json
{
  "mcpServers": {
    "aximem": {
      "command": "uvx",
      "args": ["aximem"]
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
      "args": ["aximem"]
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

[![Install MCP Server](https://cursor.com/deeplink/mcp-install-dark.svg)](cursor://anysphere.cursor-deeplink/mcp/install?name=aximem&config=eyJjb21tYW5kIjoidXZ4IGF4bWVtIn0=)


## Codex

### STDIO Transport

```bash
codex mcp add aximem uvx aximem 
```

### HTTP Transport

```bash
codex mcp add aximem --url http://localhost:8020/mcp
```



## Gemini CLI

### STDIO Transport

```bash
gemini mcp add aximem uvx aximem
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
      "command": ["uvx", "aximem"]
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
      "command": ["uvx", "aximem"],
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

Aximem ships its own terminal client alongside the MCP server - no MCP client
required. It executes the same tool registry the meta-tools use.

### Local (default)

Once the first `aximem` release is on PyPI, this puts `aximem` on the `PATH` (before it, `uv tool install .` in a checkout does):

```bash
uv tool install --extra-index-url https://pypi.nvidia.com aximem
aximem memory search "wsl dns" -c "wsl networking"
aximem memory save "content" --title "Title" --importance 7
```

Local mode uses the same Qdrant and settings as a locally launched server
(`~/.config/aximem/.env` is shared by both).

### Without installing it

`uvx aximem memory recent` runs the CLI from PyPI without installing it (add `--extra-index-url https://pypi.nvidia.com` after `uvx` to take the TensorRT files from NVIDIA's index; a built wheel or a pip install needs that flag too, see [Installing the package](../README.md#installing-the-package)). `uv tool install .` from a
clone installs the checkout instead. To exercise the CLI from a checkout without installing, run the console script through the
project venv - edits apply immediately:

```bash
uv run aximem --help          # top-level help lists the subcommands
uv run aximem tools list
uv run aximem memory recent
```

To keep the `aximem` on your PATH in step with the source you edit, install the checkout editable:

```bash
uv tool install --editable .     # run from the repo root
aximem memory recent
uv tool uninstall aximem   # to remove
```

Bare `aximem` (and `uvx --from . aximem`) still boots the MCP server for
back-compat, so lead with a verb - `aximem memory --help`, `aximem tools
--help` - to explore the CLI.

### Remote deployment with a bearer token

Against a remote deployment that requires a credential (see
[Configuration Guide](configuration.md#authentication-configuration)). There is no
interactive sign-in: the CLI sends the bearer token in `AXIMEM_TOKEN` (a JWT, an
introspected token or a static token, as the server is configured). The token is read from the
environment only and is never written to a file.

```bash
export AXIMEM_TOKEN="<token>"

aximem auth login --server https://aximem.example.com
# Checks the connection and credentials, then saves AXIMEM_SERVER to
# ~/.config/aximem/.env

aximem auth status    # server, whether the credentials work (read-only)
aximem memory search "deployment checklist" -c "release prep"   # runs remotely
```

The token names the tenant, so the CLI reaches only that tenant's memories. Memories can be
grouped under a free-form scope label with `-p/--project` (for example
`aximem memory save "..." --title "..." -p billing`); the label is created on first use.

Local mode needs no token and is the `DEFAULT_TENANT` tenant. A local CLI invocation never
starts a network listener, so it works whatever `AUTH_MODE` is set to.

Per-invocation overrides: `--server URL` targets any deployment, `--local` forces
local mode. `--json` on any tool command emits machine-readable output for scripting.
