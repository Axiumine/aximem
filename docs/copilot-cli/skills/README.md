# Superseded

The Copilot CLI-specific skill copies that lived here have been retired. Skills are now
maintained once, in the canonical [`skills/`](../../../skills/) directory at the repository
root — single-file and surface-neutral (MCP and CLI).

| Was here | Now covered by |
|----------|----------------|
| `using-aximem-memory` | `aximem-remember`, `aximem-recall` |
| `curating-memories` | folded into `aximem-remember` |
| `exploring-knowledge-graph` | `aximem-explore` |

See [`skills/README.md`](../../../skills/README.md) for the full catalog. Install for
Copilot CLI by copying from the canonical set:

```bash
# Global installation (all projects)
cp -r skills/aximem-* ~/.copilot/skills/

# Or repository-specific
mkdir -p .github/skills
cp -r skills/aximem-* .github/skills/
```
