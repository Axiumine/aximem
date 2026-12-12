# OpenCode Integration for Aximem

Custom commands and skills for using Aximem with [OpenCode](https://opencode.ai).

## Prerequisites

Ensure you have:
- [OpenCode](https://opencode.ai) installed
- Aximem installed. Its first PyPI release is pending (before it, `uv tool install .` in a checkout puts the `aximem` and `aximem-admin` commands
  on your `PATH`); after it, `uv tool install --extra-index-url https://pypi.nvidia.com aximem` does, and `uvx --from aximem aximem-admin`
  runs the server without installing (`aximem-admin` starts it)
- A Qdrant server and an NVIDIA GPU for the default embedder, as in the [README](../../README.md#quick-start)

## MCP Server Configuration

Add Aximem to your OpenCode configuration file (`opencode.json` or `opencode.jsonc`).

A server started by the client runs over STDIO, which carries no bearer token, and Aximem fails closed: without
`AUTH_MODE` it exits at start. For a local server set `AUTH_MODE=none` (every request is then the one local tenant,
`DEFAULT_TENANT`), once for every launch in the user config file or in the `environment` of the entry:

```bash
mkdir -p ~/.config/aximem && echo "AUTH_MODE=none" >> ~/.config/aximem/.env
```

### Standard Setup (Recommended)

Setup against a Qdrant on its default address (`http://127.0.0.1:6333`; see the
[Qdrant configuration](../configuration.md#qdrant-configuration)):

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "aximem": {
      "type": "local",
      "command": ["aximem-admin", "serve", "--transport", "stdio"],
      "enabled": true,
      "environment": {
        "AUTH_MODE": "none"
      }
    }
  }
}
```

Your memories are stored in that Qdrant (collections `aximem_memories` and `aximem_links`).

### Custom Setup (Advanced)

For another Qdrant, custom embeddings, or remote servers:

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "aximem": {
      "type": "local",
      "command": ["aximem-admin", "serve", "--transport", "stdio"],
      "enabled": true,
      "environment": {
        "AUTH_MODE": "none",
        "QDRANT_URL": "http://qdrant.internal:6333",
        "QDRANT_API_KEY": "your-qdrant-api-key",
        "EMBEDDING_PROVIDER": "Google",
        "EMBEDDING_MODEL": "models/gemini-embedding-001",
        "GOOGLE_AI_API_KEY": "your-google-api-key"
      }
    }
  }
}
```

### Remote HTTP Server

For connecting to an Aximem instance running elsewhere. A server on this machine started with `AUTH_MODE=none` and
`SERVER_HOST=127.0.0.1` needs no credential (`http://localhost:8020/mcp`). A server on a network runs
`AUTH_MODE=jwt`, `introspection` or `static`, and the client sends the token as a header (the token names the tenant):

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "aximem": {
      "type": "remote",
      "url": "https://aximem.example.com/mcp",
      "headers": { "Authorization": "Bearer <token>" },
      "enabled": true
    }
  }
}
```

See [configuration.md](../configuration.md) for all available environment variables.

## Installation

### Commands

Copy command files to your OpenCode commands directory:

```bash
# Global installation
cp docs/opencode/commands/*.md ~/.config/opencode/command/

# Or project-specific
cp docs/opencode/commands/*.md .opencode/command/
```

### Skills

Skills are maintained once, in the canonical [`skills/`](../../skills/) directory at the
repository root. Copy them to your OpenCode skills directory:

```bash
# Global installation
cp -r skills/aximem-* ~/.config/opencode/skill/

# Or project-specific
cp -r skills/aximem-* .opencode/skill/
```

## Available Commands

| Command | Description |
|---|---|
| `/aximem-setup` | Configure the Aximem MCP server |
| `/memory-search` | Search memories semantically |
| `/memory-save` | Save current context as an atomic memory with curation workflow |
| `/memory-list` | List recent memories from Aximem |
| `/memory-explore` | Deep exploration of the Aximem knowledge graph |
| `/encode-repo` | Bootstrap a repository into Aximem's knowledge base |

## Available Skills

Skills are automatically discovered by OpenCode and loaded on-demand via the `skill` tool.

The OpenCode-specific skills previously documented here have been superseded by the global
skill set. See [`skills/README.md`](../../skills/README.md) for the full catalog.

## Usage Examples

### Search Memories

Find relevant context from your knowledge base:

```
/memory-search authentication patterns
```

### Save a Memory

After a conversation with important insights:

```
/memory-save
```

The command analyzes the conversation, checks for related memories, and proposes an atomic memory with proper curation.

### List Recent Memories

See what's been added recently:

```
/memory-list 10
```

### Explore the Knowledge Graph

Deep traversal of related memories:

```
/memory-explore payment processing
```

### Encode a Repository

Bootstrap a new project into Aximem:

```
/encode-repo my-project
```

## Command Format

OpenCode commands are Markdown files with YAML frontmatter:

```markdown
---
description: Brief description shown in TUI
---
Template text with $ARGUMENTS placeholder
```

Supported placeholders:
- `$ARGUMENTS` - All passed arguments combined
- `$1`, `$2`, `$3` - Individual positional arguments
- `` !`command` `` - Shell command output injection
- `@path/to/file` - File content injection

See the [OpenCode commands documentation](https://opencode.ai/docs/commands/) for more details.

## Skill Format

OpenCode skills are `SKILL.md` files in named folders:

```markdown
---
name: skill-name
description: What the skill does and when to use it
---
# Skill Content
Detailed guidance for the agent...
```

See the [OpenCode skills documentation](https://opencode.ai/docs/skills/) for more details.

## Troubleshooting

### MCP Server Not Found

Verify the `aximem-admin` command (it starts the server) is on your `PATH`:
```bash
which aximem-admin
```

If not found, install it from PyPI with `uv tool install --extra-index-url https://pypi.nvidia.com aximem` (needs
[uv](https://docs.astral.sh/uv/getting-started/installation/)).

### Server Exits at Start

Run the command by hand to read the reason; it is one `Error:` line. The usual causes: no `AUTH_MODE` (set
`AUTH_MODE=none` as above), a Qdrant that does not answer at `QDRANT_URL`, or no visible NVIDIA GPU.
```bash
AUTH_MODE=none aximem-admin serve --transport stdio
```

### Connection Timeout

Increase the timeout in your configuration:
```jsonc
{
  "mcp": {
    "aximem": {
      "type": "local",
      "command": ["aximem-admin", "serve", "--transport", "stdio"],
      "timeout": 60000
    }
  }
}
```

### Check Server Status

For HTTP servers, verify the endpoint is accessible:
```bash
curl http://localhost:8020/health
```

### View Logs

Aximem writes its log to standard error and keeps no log file. For a server that OpenCode starts over STDIO, read
what the client records of the server's stderr; for an HTTP server, read the console or the journal of the process
that runs it. `LOG_LEVEL=DEBUG` (in the `environment` of the entry, or in the HTTP server's environment) makes it more
talkative; see [configuration.md](../configuration.md).
