# Gemini CLI Commands for Aximem

Custom commands for using Aximem with [Gemini CLI](https://github.com/google-gemini/gemini-cli).

> **Credits**: These commands were contributed by [@CharlieBytesX](https://github.com/CharlieBytesX) to the project Aximem is derived from.

## Prerequisites

Ensure Aximem MCP server is configured. The first `aximem` release is pending on PyPI; until it is out, `uv tool install .` in a checkout puts the `aximem` and `aximem-admin` commands on your `PATH`.
After it, `uv tool install --extra-index-url https://pypi.nvidia.com aximem` does, and `uvx --from aximem aximem-admin`
runs the server without installing. Aximem also fails closed: a server with no `AUTH_MODE` exits at start. A server that Gemini CLI starts
runs over STDIO, which carries no bearer token, so set `AUTH_MODE=none` for it once, in the user config file (every
request is then the one local tenant, `DEFAULT_TENANT`):

```bash
mkdir -p ~/.config/aximem && echo "AUTH_MODE=none" >> ~/.config/aximem/.env

# STDIO transport (recommended for local use); a bare `aximem-admin` serves over STDIO
gemini mcp add aximem aximem-admin

# Or HTTP transport. A server on this machine started with AUTH_MODE=none and SERVER_HOST=127.0.0.1 needs no credential
gemini mcp add -t http aximem http://localhost:8020/mcp

# A server on a network runs AUTH_MODE=jwt, introspection or static and needs the token as a header
gemini mcp add -t http --header "Authorization: Bearer $AXIMEM_TOKEN" aximem https://aximem.example.com/mcp
```

## Installation

Copy all commands to your Gemini CLI commands directory:

```bash
cp docs/gemini-cli/commands/*.toml ~/.gemini/commands/
```

Or copy individual commands as needed.

## Available Commands

| Command | Description |
|---|---|
| `/encode-repo` | Bootstrap a repository into Aximem's knowledge base using a 7-phase protocol |
| `/aximem-setup` | Configure the Aximem MCP server |
| `/memory-explore` | Deep exploration of the Aximem knowledge graph |
| `/memory-list` | List recent memories from Aximem |
| `/memory-save` | Save current context as an atomic memory with curation workflow |
| `/memory-search` | Search memories semantically |

## Usage Examples

### Encode a Repository

Bootstrap a new project into Aximem:

```
/encode-repo my-project
```

The command walks through 7 phases: discovery, foundation, architecture, patterns, features, decisions, and validation.

### Save a Memory

After a conversation where you learned something important:

```
/memory-save
```

The command will analyze the conversation, check for existing related memories, and propose a new atomic memory with proper curation.

### Search Memories

Find relevant context from your knowledge base:

```
/memory-search authentication patterns
```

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

## Command Format

Gemini CLI commands are TOML files supporting:

- `{{args}}` - Argument injection from user input
- `@{path}` - File content injection
- `!{command}` - Shell command output injection

See the [Gemini CLI documentation](https://github.com/google-gemini/gemini-cli/blob/main/docs/cli/custom-commands.md) for more details.
