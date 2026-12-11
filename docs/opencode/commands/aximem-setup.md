---
description: Configure Aximem MCP server for OpenCode
---
# Aximem Setup

Configure the Aximem semantic memory MCP server for OpenCode.

## Step 1: Check Existing Configuration

First, check if Aximem is already configured in your `opencode.json`:

```bash
!`cat opencode.json 2>/dev/null | grep -A5 aximem || echo "Not configured"`
```

If already configured:
- Ask user if they want to reconfigure
- If no, exit with message: "Aximem is already configured."
- If yes, proceed to modify the configuration

## Step 2: Choose Setup Type

Ask the user which setup they prefer:

**Question**: "How would you like to configure Aximem?"

**Options**:
1. **Standard (Recommended)** - Runs the installed `aximem-admin` command against a Qdrant on `http://127.0.0.1:6333`, as the one local tenant (`AUTH_MODE=none`). Perfect for most users.
2. **Custom** - For advanced setups: remote HTTP server, another Qdrant, custom embeddings, a bearer token, etc.

The first `aximem` release is pending on PyPI; once it is out, `uvx --from aximem aximem-admin` runs the server without installing. To have `aximem-admin` on the `PATH`
(`which aximem-admin`), install it from a checkout with `uv tool install .` or, after the first release, with
`uv tool install --extra-index-url https://pypi.nvidia.com aximem`.

## Step 3a: Standard Setup

If user chose Standard, add this to their `opencode.json`:

```jsonc
{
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

Aximem refuses to start without `AUTH_MODE`; `none` is right for a local STDIO server (every request is the one local tenant).

Report: "Aximem is now configured! Your memories are stored in the Qdrant at `http://127.0.0.1:6333` (start one first if none runs). Restart OpenCode to activate."

## Step 3b: Custom Setup

If user chose Custom:

1. Fetch the configuration docs:
```
WebFetch: https://github.com/Axiumine/aximem/blob/main/docs/configuration.md
```

2. Ask what they need:
   - **Remote HTTP server** - Connect to Aximem running elsewhere
   - **Qdrant address** - Use a Qdrant on another host (`QDRANT_URL`, `QDRANT_API_KEY`)
   - **Custom embeddings** - Use different embedding model/provider
   - **Authentication** - A bearer token for a server on a network (`AUTH_MODE=jwt`, `introspection` or `static`, see the configuration docs); there is no OAuth sign-in

3. Based on their answers, build the appropriate configuration:

**For HTTP remote server** (a server on a network needs the token; one on this machine with `AUTH_MODE=none` needs no `headers`):
```jsonc
{
  "mcp": {
    "aximem": {
      "type": "remote",
      "url": "https://HOST:PORT/mcp",
      "headers": { "Authorization": "Bearer <token>" },
      "enabled": true,
      "timeout": 30000
    }
  }
}
```

**For another Qdrant with custom embeddings:**
```jsonc
{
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

4. Help the user update their `opencode.json` with the configuration.

## Troubleshooting

If setup fails:
- Check that `aximem-admin` is installed: `which aximem-admin` (`uv tool install --extra-index-url https://pypi.nvidia.com aximem`)
- Run `AUTH_MODE=none aximem-admin serve --transport stdio` by hand: a start that is refused prints one `Error:` line with the cause
- For HTTP: verify the server is running and accessible
- Restart OpenCode after configuration changes

## Notes

- Memories live in Qdrant, in the collections `aximem_memories` and `aximem_links` (`QDRANT_COLLECTION_PREFIX`)
- For full configuration reference: https://github.com/Axiumine/aximem/blob/main/docs/configuration.md
