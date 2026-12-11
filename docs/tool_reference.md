# Aximem MCP Server - Complete Tool Reference

This guide documents the ten tools of the Aximem MCP server: `create_memory`, `query_memory`, `get_memory`,
`update_memory`, `link_memories`, `unlink_memories`, `mark_memory_obsolete`, `unobsolete_memory`,
`get_recent_memories` and `rebuild_embeddings`.

---

## Table of Contents

- [Meta-Tools Pattern](#meta-tools-pattern)
- [Tool Categories Overview](#tool-categories-overview)
- [Memory Tools](#memory-tools)
- [Project Scope](#project-scope)
- [Cross-Category Workflows](#cross-category-workflows)

---

## Meta-Tools Pattern

Aximem uses a **meta-tools pattern** to preserve your LLM's context window. Only
**3 meta-tools** are visible to MCP clients; the inner tool catalog depends on the permitted
scopes.

### The Three Meta-Tools

#### 1. `discover_aximem_tools`
List available tools, optionally filtered by category.

**Parameters:**
- `category` (optional): Filter by category (`memory`) or by `linking`, which is not a category of its own but selects the link and unlink tools of the memory category. An unknown value is rejected with the list of valid categories

**Returns:**
- `tools_by_category`: Tools grouped by category
- `total_count`: Total number of tools
- `categories_available`: List of all categories
- `filtered_by`: Applied filter (if any)

**Example:**
```python
# Discover all memory tools
discover_aximem_tools(category="memory")

# Discover all available tools
discover_aximem_tools()
```

#### 2. `how_to_use_aximem_tool`
Get detailed documentation for a specific tool.

**Parameters:**
- `tool_name`: Name of the tool

**Returns:**
- Complete tool documentation with JSON schema, parameters, and examples

**Example:**
```python
how_to_use_aximem_tool(tool_name="create_memory")
```

#### 3. `execute_aximem_tool`
Execute any registered tool dynamically.

**Parameters:**
- `tool_name`: Name of the tool to execute
- `arguments`: Dictionary of arguments for the tool

**Returns:**
- Tool execution result (format depends on specific tool)

**Errors:**
- Argument names must be identifiers (letters, digits and underscores, not starting with a digit); any other
  name is rejected before the tool runs.
- Domain and validation errors (not found, conflict, invalid state, bad arguments) are returned with their message.
  A conflict means concurrent changes to the same memory kept a write from being applied after a few attempts; repeat the call.
- Any other unexpected error is reported as "an internal error occurred; see the server logs for details". Qdrant
  request details, filters and payloads never reach the client; they stay in the server log.

**Example:**
```python
execute_aximem_tool(
    tool_name="create_memory",
    arguments={
        "title": "Database choice: Qdrant",
        "content": "Selected Qdrant for vector search",
        "context": "Choosing the database for vector search",
        "keywords": ["qdrant", "vector-search"],
        "tags": ["database", "decision"],
        "importance": 9
    }
)
```

### Server instructions

Besides the three meta-tools, the server sends a short text with its MCP `initialize` answer (the `instructions` field of
the protocol). Clients that show it put it in front of the model next to the tool list, so a model that has read nothing
else already knows when to look something up and how to save:

- **Before work on a topic**, run `query_memory` with a short phrase (under ~50 words) that names the topic, a `query_context`
  of one sentence that says why, and the `project` (the repository or project folder name). Exact names such as an issue number
  or a host are found as well as paraphrases (hybrid search). A longer query is cut, and the answer then carries `query_cut`
  with how much was read: ask again with a shorter query.
- **To save**, run `create_memory`: one concept per memory, always with a `project`, a context, keywords, tags and an
  importance. A memory is limited by what the search models read: the number of tokens the server enforces, which it tells
  here (445 with the default models, 444 with `BAAI/bge-reranker-base`, 510 with the embedder alone, 254 with a MiniLM-L6 embedder, none when no tokenizer is
  local and only the character limits apply; about 1,200 characters of technical text): a longer one is refused, never cut,
  so split it into several memories and tie them together with `link_memories`.
- **To change a memory**, `update_memory` edits it by id and `mark_memory_obsolete` retires it, with `superseded_by` naming
  its replacement.
- **For a note that is rewritten over time**, save it with a `key`: the same project and key stores the new text as the live
  memory and keeps the earlier one as history. The size limit applies to every version.
- No secrets, passwords or tokens.

The text is built by `server_instructions` in [instructions.py](../app/routes/mcp/instructions.py) once the models have
loaded, because the size limit depends on which tokenizers the server holds (it is set on the server in `main.lifespan`, and a
session reads it when it starts); the descriptions of `create_memory` and `update_memory` are built at the same moment, from the
same limit. A test checks that every tool and argument it names exists, that its limit, its query advice and its size advice are
the ones the tool descriptions give, and that the number is the one a save is held to. A
client that does not show server instructions loses nothing but this reminder: the same guidance is in the descriptions of the
meta-tools.

---

## Tool Categories Overview

The catalog covers memories only: tools to store, search, link and retire them. Every tool
acts on the memories of the calling tenant and no other (see [Tenants](#tenants)). Call
`discover_aximem_tools()` for the exact catalog exposed by the running server.

### Tenants

A tenant is the owner of a set of memories. With a credential mode (`AUTH_MODE=jwt`, `introspection` or
`static`) the tenant is named by the bearer token; with `AUTH_MODE=none` it is `DEFAULT_TENANT`. A memory id
that belongs to another tenant behaves exactly like an id that does not exist: `get_memory`,
`update_memory`, `mark_memory_obsolete`, `unobsolete_memory` and the link tools answer "not found",
and search and listing never return it. See the
[Configuration Guide](configuration.md#authentication-configuration).

### Memory ids

A memory id is a UUID string such as `3f2b8c1e-5d4a-4e7b-9c6a-1b2d3e4f5a6b` (the upper-case spelling, the form
without hyphens and surrounding whitespace are accepted and mean the same id). A number, or text that is not a UUID,
is rejected with an error such as `memory_id must be a valid UUID` before anything is read or written. Ids sort in
creation order but are otherwise opaque.

---

## Memory Tools

The core of Aximem - atomic knowledge storage and semantic retrieval.

### `create_memory`

Create an atomic memory with automatic linking to related memories.

**Parameters:**
- `title` (required): Short, searchable title (max 200 chars)
- `content` (required): Memory content - ONE concept, about 1,200 characters of technical text (hard limit 2000 chars). A memory whose text the search models cannot read in full is refused with its count, the limit and the model that counted (445 tokens counted with the reranker's tokenizer with the default models, 444 with `BAAI/bge-reranker-base`, 510 counted with the embedder's tokenizer when there is no local reranker, fewer or more with an embedder of another window or prefix, no token limit when no tokenizer is held; the description of the tool and the start-up log line say which): split it into linked memories
- `importance` (required): Importance score 1-10 (9-10 = foundational, 7-8 = patterns, 5-6 = context)
- `context` (required): Why the memory matters (max 500 chars)
- `keywords` (required): Search keywords (max 10, each max 100 chars)
- `tags` (required): Categorization tags (max 10, each max 100 chars)
- `project` (optional): Project scope, a free-form label (trimmed, 1 to 500 chars). Created on first use
- `key` (optional): The name of a [living note](#living-notes-key) (trimmed, 1 to 200 chars). Saving again with the same project and key stores the new memory as the live one and marks the earlier one obsolete

**Provenance Tracking (optional):**
- `source_repo` (optional): Repository source (e.g., 'owner/repo', max 200 chars)
- `source_files` (optional): List of file paths that informed this memory (at most 50 paths, each max 4096 chars)
- `source_url` (optional): URL to original source material (max 2048 chars)
- `confidence` (optional): Encoding confidence score (0.0-1.0)
- `encoding_agent` (optional): Agent/process that created this memory (max 100 chars)
- `encoding_version` (optional): Version of encoding process/prompt (max 50 chars)
- `agent_id` (optional): Agent identity (max 100 chars)
- `agent_version` (optional): Agent version (max 50 chars)
- `agent_model` (optional): LLM model used (max 100 chars)

Blank (whitespace-only) `title` and `content` values are rejected, as are strings that cannot be
encoded as UTF-8 (for example a lone surrogate).

**Returns:**
- `id`: Created memory ID
- `title`: Created memory title
- `project`: The memory's project scope, or `null`
- `key`: The key the memory was saved under, or `null`
- `superseded_by`: `null`, except when a concurrent save under the same project and key with a later id replaced this memory at once (it is then an obsolete version, nothing is lost; see [Living notes](#living-notes-key))
- `linked_memory_ids`: Automatically linked memory IDs
- `similar_memories`: Summaries of the automatic-link candidates; each entry includes `similarity` (cosine similarity to the new memory). If the linking fails after the memory was stored (a Qdrant timeout, for example), the call still succeeds with both empty and logs a warning that names the memory; do not create it again, run `rebuild_embeddings` for its id to link it
- `obsolete_matches`: Up to 3 obsolete memories similar to the new content (on by default via `OBSOLETE_WARNING_ENABLED`); each match includes `id`, `title`, `similarity`, `obsolete_reason`, `superseded_by`, `obsoleted_at`, `project`. Warning-only; never blocks creation. Empty when the feature is disabled.

**Example:**
```python
memory = execute_aximem_tool(
    "create_memory",
    {
        "title": "API rate limiting: 100 req/min per user",
        "content": "Implemented rate limiting at 100 requests per minute per authenticated user to prevent abuse. Uses Redis for distributed counting across instances.",
        "importance": 8,
        "context": "Performance and security discussion during API redesign",
        "keywords": ["rate-limiting", "api", "redis", "performance"],
        "tags": ["api", "security", "performance"],
        "project": "api-gateway"
    }
)
# Returns: {"id": "3f2b8c1e-5d4a-4e7b-9c6a-1b2d3e4f5a6b", "linked_memory_ids": ["0e9d8c7b-6a5f-4e3d-9c2b-1a0f9e8d7c6b", "5c4b3a29-1807-4f6e-a5d4-c3b2a1908f7e", "e8f7a6b5-c4d3-4e2f-b1a0-9988776655aa"], ...}
```

#### Living notes (`key`)

A note that you rewrite over time is saved under a `key`. The scope of a key is your tenant, the `project` and the key: the same
key in another project, without a project, or in another tenant is a different note.

```python
# First save, and a rewrite later: the second save becomes the live memory, the first is kept as history
execute_aximem_tool("create_memory", {"title": "Deploy runbook", "content": "Steps, as of today", "context": "Rewritten on every change",
                                      "keywords": ["deploy"], "tags": ["runbook"], "importance": 8, "project": "aximem", "key": "deploy-runbook"})
execute_aximem_tool("create_memory", {"title": "Deploy runbook", "content": "Steps, after the change", "context": "Rewritten on every change",
                                      "keywords": ["deploy"], "tags": ["runbook"], "importance": 8, "project": "aximem", "key": "deploy-runbook"})
```

- The earlier live memory of the key is marked obsolete with `superseded_by` naming the new one and the reason "Replaced by a
  newer version saved under the same key". Nothing is deleted. `query_memory`, `get_recent_memories` and the automatic links
  return or use only the live version, and `get_memory` of any version lists all of them (`history`).
- Two saves under one key at the same moment never leave two live memories and never lose a text: when both have finished, the one
  with the later id (ids are time-ordered) is live and the other is the previous version, immediately superseded; its
  `create_memory` answer says so in `superseded_by`. The rule is kept by every save after it stores its memory, so for the time
  of that step a query can still return both. A save that cannot finish that step (a conflict that kept a mark from being
  applied, or replicas that never agree) answers `409` with the id of the memory it stored; the next save under the key
  retires the versions that stayed live.
- A save under a key is an ordinary create for the size limit: a memory over the limit the server enforces (445 tokens with the default models, the smaller of the limits of the models it holds) is refused with `400` (MCP:
  the same message) before anything is read or written, so the live version stays live. Every version may be as long as the
  limit. The keyword leg and the vector search return only the live version (they never return an obsolete memory), and an
  export and an import, or a re-embedding copy, keep both the key and the full-text index.
- `update_memory` edits one memory in place and cannot change its key. `unobsolete_memory` of an old version, an `update_memory`
  that moves a memory into the project of another keyed note, and an `import` of two files that both hold a live memory of one key,
  can leave two live memories until the next save under the key. The links of the previous version are not copied to the new one:
  the new memory is linked by the automatic linking.

**Example with provenance:**
```python
# Memory created by AI agent with source tracking
memory = execute_aximem_tool(
    "create_memory",
    {
        "title": "FastAPI dependency injection pattern",
        "content": "Use Depends() for request-scoped dependencies.",
        "context": "Recording a reusable FastAPI implementation pattern",
        "keywords": ["fastapi", "depends", "dependency-injection"],
        "tags": ["fastapi", "pattern", "dependency-injection"],
        "importance": 8,
        "source_repo": "tiangolo/fastapi",
        "source_files": ["docs/tutorial/dependencies.md", "docs/advanced/async-database.md"],
        "source_url": "https://fastapi.tiangolo.com/tutorial/dependencies/",
        "confidence": 0.92,
        "encoding_agent": "claude-sonnet-4-20250514",
        "encoding_version": "1.0.0"
    }
)
```

### `query_memory`

Semantic search across all memories with context-aware ranking.

**Parameters:**
- `query` (required): A short phrase, under ~50 words (must not be blank, at most `MEMORY_QUERY_MAX_LENGTH` = 2000 characters; a longer query is cut, see `query_cut`)
- `query_context` (required): One sentence on why the search is being performed (at most `MEMORY_QUERY_CONTEXT_MAX_LENGTH` = 2000 characters)
- `k` (optional): Number of primary results (default: 3, maximum: 20)
- `include_links` (optional): Include linked memories (default: true)
- `max_links_per_primary` (optional): Linked memories per primary result (default: 5)
- `importance_threshold` (optional): Minimum importance score
- `project` (optional): Only search memories in this project scope
- `strict_project_filter` (optional): Apply the project scope to linked memories as well

**Returns:** an object (`MemoryQueryResult`), not a bare list:
- `query`: The query that was run
- `primary_memories`: The memories that matched, with at most `k` entries
- `linked_memories`: Memories one hop away from the primaries (empty when `include_links` is false); each entry holds the `memory` and the `link_source_id` of the primary it hangs from
- `total_count`, `token_count`: How many memories (primary and linked) were returned and how many tokens they use
- `truncated`: `true` when memories were dropped because of the token budget (`MEMORY_TOKEN_BUDGET`) or `MEMORY_MAX_MEMORIES`
- `scores`: One `MemoryScore` per primary memory (`memory_id`, `similarity`, `rerank_score`), aligned by index with `primary_memories`. Primaries are importance-sorted after retrieval, so list position is not similarity rank. `rerank_score` is on the scale of the reranker model (a logit for the local ones, with no bounds), so compare the order and not the value.
- `query_cut`: `null`, or how much of a query that was longer than the models read each step read, with a warning (see below)

`query_cut` is `null` unless the query was longer than the models read, so a short query carries none. It is not an error: the query is answered, and the object says how much of it each step read, counted in tokens of the embedder's tokenizer: `query_tokens` (the query itself), `embedder_read` (vector search reads at most the embedder's window less its special tokens and its query prefix: 510 with the default model), `reranker_read` (the fewest tokens of the query that the reranker read in any of its pairs: it keeps what each memory leaves of its window (512 tokens for the default reranker), at least 64 beside a memory at the 445-token limit, and cuts the reason `query_context` before it cuts the query; `null` when nothing was reranked or the reranker is a remote service), `keyword_read` (the words keyword search read: all of them, it has no window; `null` when it is off) and a plain `warning`, for example "Your query is 700 tokens: vector search read the first 510, the reranker at least the first 64 and keyword search all 700 words. Use a short query (under ~50 words) and put the reason in query_context." It has nothing to do with `truncated`, which is about results. A query is counted only when the server holds the embedder's tokenizer: the local TensorRT model, or a remote one with `EMBEDDING_TOKENIZER` named (or an OpenAI model that tiktoken knows).

**Example:**
```python
results = execute_aximem_tool(
    "query_memory",
    {
        "query": "how do we handle authentication",
        "query_context": "Implementing authentication for the API",
        "project": "api-gateway",
        "importance_threshold": 7,
        "k": 5
    }
)
# Returns: {"query": "...", "primary_memories": [...], "linked_memories": [...], "scores": [...], "total_count": 6, "token_count": 1480, "truncated": False, "query_cut": None}
```

### `get_memory`

Retrieve complete memory details by ID.

**Parameters:**
- `memory_id` (required): Memory ID

**Returns:**
- Complete memory object with all fields and relationships, including `key`
- `history`: the versions saved under the memory's project and key, oldest first, each with `id`, `title`, `created_at`,
  `is_obsolete` and `superseded_by` (the 50 newest when there are more); `[]` for a memory without a key
- `history_total`: how many versions the key has in all (0 without a key)

**Example:**
```python
memory = execute_aximem_tool("get_memory", {"memory_id": "3f2b8c1e-5d4a-4e7b-9c6a-1b2d3e4f5a6b"})
```

### `update_memory`

Update existing memory fields (PATCH semantics - only updates provided fields).

**Parameters:**
- `memory_id` (required): Memory ID
- `title` (optional): Updated title (must not be blank)
- `content` (optional): Updated content (must not be blank)
- `importance` (optional): Updated importance score
- `context` (optional): Updated context (must not be blank)
- `keywords` (optional): Updated keywords (each max 100 chars)
- `tags` (optional): Updated tags (each max 100 chars)
- `project` (optional): New project scope label, replacing the old one; an empty string clears the scope

**Provenance Tracking (optional):**
- `source_repo` (optional): Repository source (e.g., 'owner/repo')
- `source_files` (optional): List of file paths
- `source_url` (optional): URL to source material
- `confidence` (optional): Confidence score (0.0-1.0)
- `encoding_agent` (optional): Agent/process identifier
- `encoding_version` (optional): Version of encoding process
- `agent_id`, `agent_version`, `agent_model` (optional): Agent identity, version and LLM model, as in `create_memory`

**Returns:**
- Updated memory object

**Example:**
```python
execute_aximem_tool(
    "update_memory",
    {
        "memory_id": "3f2b8c1e-5d4a-4e7b-9c6a-1b2d3e4f5a6b",
        "importance": 9,  # Increased importance after realizing how critical this is
        "tags": ["api", "security", "performance", "production"]
    }
)
```

**Example - Adding provenance after creation:**
```python
# Add provenance to an existing memory
execute_aximem_tool(
    "update_memory",
    {
        "memory_id": "3f2b8c1e-5d4a-4e7b-9c6a-1b2d3e4f5a6b",
        "source_repo": "company/api-gateway",
        "confidence": 0.95,
        "encoding_agent": "manual-review"
    }
)
```

### `link_memories`

Manually create bidirectional links between memories.

**Parameters:**
- `memory_id` (required, UUID string): Source memory ID (aliases: `source_id`, `from_id`, `id`)
- `related_ids` (required, List[UUID string] or one UUID string): Target memory IDs (aliases: `target_id`, `target_ids`, `related_id`, `linked_ids`)
- `memory_ids` (optional, List[UUID string]): Pair/list of memory IDs `[src, target1, target2, ...]`

**Returns:**
- Dict with `linked_memory_ids` (list of target IDs newly linked). Target IDs that do not exist, belong to another tenant, or are already linked are skipped. At most `MEMORY_LINKS_MAX_PER_REQUEST` (50) targets per call; `unlink_memories` has the same limit.

**Examples:**
```python
# Standard syntax
execute_aximem_tool(
    "link_memories",
    {
        "memory_id": "3f2b8c1e-5d4a-4e7b-9c6a-1b2d3e4f5a6b",  # Rate limiting decision
        "related_ids": ["7a9d0e12-3b4c-4d5e-8f60-718293a4b5c6"]  # Redis caching strategy
    }
)

# Alias syntax with source_id and target_id
execute_aximem_tool(
    "link_memories",
    {
        "source_id": "3f2b8c1e-5d4a-4e7b-9c6a-1b2d3e4f5a6b",
        "target_id": "7a9d0e12-3b4c-4d5e-8f60-718293a4b5c6"
    }
)

# Pair list syntax
execute_aximem_tool(
    "link_memories",
    {
        "memory_ids": ["3f2b8c1e-5d4a-4e7b-9c6a-1b2d3e4f5a6b", "7a9d0e12-3b4c-4d5e-8f60-718293a4b5c6"]
    }
)
```

### `unlink_memories`

Remove bidirectional link(s) between memories.

**The link is deleted and this cannot be undone; both memories stay as they are. To get the link back, create it again with `link_memories`.**

**Parameters:**
- `source_id` (required, UUID string): Source memory ID (aliases: `memory_id`, `from_id`, `id`)
- `target_id` (required, UUID string or List[UUID string]): Target memory ID(s) to unlink (aliases: `target_ids`, `related_id`, `related_ids`, `linked_ids`)
- `memory_ids` (optional, List[UUID string]): List of memory IDs `[src, target1, target2, ...]`

**Returns:**
- Dict with `success` boolean (True if all requested links were removed)

**Examples:**
```python
execute_aximem_tool(
    "unlink_memories",
    {
        "source_id": "3f2b8c1e-5d4a-4e7b-9c6a-1b2d3e4f5a6b",
        "target_id": "7a9d0e12-3b4c-4d5e-8f60-718293a4b5c6"
    }
)

execute_aximem_tool(
    "unlink_memories",
    {
        "memory_id": "3f2b8c1e-5d4a-4e7b-9c6a-1b2d3e4f5a6b",
        "related_ids": ["7a9d0e12-3b4c-4d5e-8f60-718293a4b5c6", "c1d2e3f4-a5b6-4c7d-8e9f-0a1b2c3d4e5f"]
    }
)

execute_aximem_tool(
    "unlink_memories",
    {
        "memory_ids": ["3f2b8c1e-5d4a-4e7b-9c6a-1b2d3e4f5a6b", "7a9d0e12-3b4c-4d5e-8f60-718293a4b5c6", "c1d2e3f4-a5b6-4c7d-8e9f-0a1b2c3d4e5f"]
    }
)
```

### `mark_memory_obsolete`

Soft delete a memory with audit trail and supersession tracking.

**Nothing is deleted: the memory stays stored, is left out of normal queries and automatic links, and `unobsolete_memory` brings it back. No tool or REST route deletes a memory for good.**

**Parameters:**
- `memory_id` (required): Memory ID to mark obsolete
- `reason` (required): Reason for obsolescence: a text that is not blank, at most `MEMORY_OBSOLETE_REASON_MAX_LENGTH` = 500 characters (a number or an object is refused and the memory stays active)
- `superseded_by` (optional): ID of replacement memory (must be an existing memory other than `memory_id`)

**Returns:**
- Dict `{"success": true}`. The memory itself is not returned; read it with `get_memory` to see `is_obsolete`, `obsolete_reason`, `superseded_by` and `obsoleted_at`

**Errors:** fails if the memory is already obsolete (use `unobsolete_memory` first; the original reason and timestamp are kept), if `superseded_by` equals `memory_id`, or if either memory is not found.

**Example:**
```python
execute_aximem_tool(
    "mark_memory_obsolete",
    {
        "memory_id": "9b8a7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d",  # Old "Docker Swarm deployment" memory
        "reason": "Migrated to Kubernetes",
        "superseded_by": "d4c3b2a1-f0e9-4d8c-b7a6-5f4e3d2c1b0a"  # New K8s memory
    }
)
```

### `unobsolete_memory`

Restore a memory previously marked obsolete (undo `mark_memory_obsolete`).

**Parameters:**
- `memory_id` (required): ID of the obsolete memory to restore

**Returns:**
- Dict `{"success": true}`. The memory is not returned; `get_memory` shows it active again

**Errors:** fails if the memory is not found (or belongs to another tenant) or is not obsolete.

**Example:**
```python
execute_aximem_tool(
    "unobsolete_memory",
    {"memory_id": "9b8a7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d"},
)
```

### `get_recent_memories`

Retrieve memories newest first by default, with pagination, sorting and filters.

**Parameters:**
- `limit` (optional): Max memories to return (default: 10; 1 to 100, a value outside the range is clamped)
- `offset` (optional): Memories to skip for pagination (default: 0)
- `project` (optional): Only memories in this project scope
- `include_obsolete` (optional): Include obsolete memories (default: false)
- `sort_by` (optional): `created_at` (default), `updated_at` or `importance`
- `sort_order` (optional): `desc` (default, newest or most important first) or `asc`
- `tags` (optional): Only memories that carry at least one of these tags
- `importance_min` (optional): Minimum importance, 1 to 10, inclusive
- `created_since` (optional): Only memories created at or after this ISO 8601 timestamp, which must carry a timezone (`2026-08-01T00:00:00Z`)

**Returns:**
- An object (not a bare list) with two keys:
  - `memories`: list of memories, sorted by `sort_by` and `sort_order` (`created_at` descending, newest first, by default)
  - `total_count`: total number of matching memories, counted before `limit` and `offset` apply
- Each memory's `linked_memory_ids` includes both directions of links (same set as `get_memory`).

**Example:**
```python
result = execute_aximem_tool(
    "get_recent_memories",
    {"limit": 10, "project": "api-gateway"}
)
recent = result["memories"]     # the list of memories
total = result["total_count"]   # how many matched in total
```

> **Behavior change (PR #49) — the return shape is now an envelope.**
>
> This tool used to return a bare JSON array of memories. It now returns an object:
> `{"memories": [...], "total_count": N}`.
>
> **Why:** MCP structured content requires an object root. A bare `[]` carries no
> structured content over the wire, so an empty result collapsed to `null` for remote
> consumers and could not be told apart from "no result". Wrapping the list in an object
> lets empty results survive the wire and matches the `list_*` tool family.
>
> **Migration:** read `result["memories"]` instead of indexing the bare result, and read
> `result["total_count"]` if you need the total. For example, replace `for m in result:`
> with `for m in result["memories"]:`. The REST endpoint is unaffected — this change is
> only in the MCP tool surface.

### `rebuild_embeddings`

Embed memories of the calling tenant again with the configured embedder, and refresh their automatic links, without
touching any other tenant and without switching the vector collection. Use it to repair a memory whose embedding or
links are missing or stale (for example one that `create_memory` stored but could not link); the operator command
`aximem-admin re-embed` is the whole-store migration that this tool is not.

**Parameters:**
- `memory_ids` (optional, List[UUID string]): Memories to rebuild. A list must not be empty; leave it out (or `null`) to rebuild the project or the whole tenant
- `project` (optional): Only memories in this project scope. With `memory_ids`, every id must belong to that scope. An unknown scope is rejected

**Returns:**
- `rebuilt_ids`: Ids that were embedded again
- `skipped_ids`: Ids that were not rewritten because the memory was edited, made obsolete or deleted while the rebuild ran, so that the newer state was kept
- `failed`: A list of `{"memory_id": ..., "reason": ...}`, with the reason one of `embedding_failed`, `persistence_failed`, `auto_link_failed` or `not_found_or_not_owned` (an id that does not exist, belongs to another tenant or is obsolete); an `auto_link_failed` entry also carries `"phase": "auto_link"`, and the memory itself was rebuilt; details go to the server log only

A bad scope (an empty `memory_ids`, an unknown `project`, ids outside the project) answers `VALIDATION_ERROR: ...`. When the
embedder is unavailable as a whole (a TensorRT engine that failed for good, a remote reply of the wrong width) every memory of
the batch is reported in `failed` at once instead of being retried one by one.

**Example:**
```python
execute_aximem_tool("rebuild_embeddings", {"memory_ids": ["3f2b8c1e-5d4a-4e7b-9c6a-1b2d3e4f5a6b"]})
execute_aximem_tool("rebuild_embeddings", {"project": "api-gateway"})
# Returns: {"rebuilt_ids": ["3f2b8c1e-..."], "skipped_ids": [], "failed": []}
```

---

## Project Scope

A project is not a record to create and manage: it is an optional, free-form scope label on a memory.
There are no project tools (`create_project`, `list_projects`, `get_project`, `update_project` and
`delete_project` are removed).

- `create_memory` and `update_memory` take `project` to put a memory in a scope. The label is trimmed and
  must be 1 to 500 characters. A scope is created automatically the first time it is used.
- `query_memory` and `get_recent_memories` take `project` to return only memories in that scope. Without it
  they return the tenant's memories from every scope.
- `update_memory` with `project: ""` removes the memory from its scope.
- Scopes belong to a tenant. Two tenants who use the same label have two separate scopes, and neither can see the other's.
- The REST list route takes `?project=<label>`, and the CLI takes `-p/--project <label>`.

```python
execute_aximem_tool(
    "create_memory",
    {
        "title": "Invoice rounding rule",
        "content": "Round each line to 2 decimals before summing, never the total.",
        "context": "Billing correctness decision",
        "keywords": ["billing", "rounding"],
        "tags": ["decision"],
        "importance": 8,
        "project": "billing"
    }
)

execute_aximem_tool(
    "query_memory",
    {"query": "how do we round invoices", "query_context": "Fixing a rounding bug", "project": "billing"}
)
```

---

## Cross-Category Workflows

Real-world scenarios demonstrating how tools work together.

### Scenario 1: Capturing a Complete Feature

**Context:** You've implemented a new authentication system and want to capture all knowledge.

```python
# 1. Put every memory of this feature in one project scope (created on first use)
project = "authentication-v2"

# 2. Store the key decision as an atomic memory
decision_memory = execute_aximem_tool(
    "create_memory",
    {
        "title": "Auth strategy: OAuth2 for third-party + JWT for sessions",
        "content": "Use OAuth2 for social login and JWT for internal sessions.",
        "context": "Capturing the authentication architecture decision",
        "keywords": ["authentication", "oauth2", "jwt"],
        "tags": ["authentication", "decision"],
        "importance": 10,
        "project": project
    }
)

# 3. Store the supporting detail as a second atomic memory and link the two
middleware_memory = execute_aximem_tool(
    "create_memory",
    {
        "title": "JWT middleware: validate the bearer token in a FastAPI dependency",
        "content": "A FastAPI dependency reads the Authorization header, decodes the JWT with the shared secret (HS256) and answers 401 on a JWTError.",
        "context": "Implementation detail of the authentication strategy",
        "keywords": ["authentication", "jwt", "middleware", "fastapi"],
        "tags": ["authentication", "jwt", "middleware"],
        "importance": 8,
        "project": project
    }
)
execute_aximem_tool(
    "link_memories",
    {"memory_id": decision_memory["id"], "related_ids": [middleware_memory["id"]]}
)

# 4. Later, query everything about auth
results = execute_aximem_tool(
    "query_memory",
    {
        "query": "authentication implementation",
        "query_context": "Reviewing the authentication implementation",
        "project": project
    }
)
# Returns decision_memory + auto-linked memories + linked memories
```

### Scenario 2: New Team Member Onboarding

**Context:** A new engineer joins, you want to capture their focus areas and link relevant knowledge.

```python
# 1. Create onboarding memory
onboarding_memory = execute_aximem_tool(
    "create_memory",
    {
        "title": "Jordan Taylor joined - Payments team focus areas",
        "content": "Jordan will focus on payment integrations and PCI compliance.",
        "context": "New hire onboarding for the payments team",
        "keywords": ["jordan", "payments", "stripe", "pci"],
        "tags": ["team", "onboarding", "payments"],
        "importance": 7
    }
)

# 2. Query existing payment system memories
payment_memories = execute_aximem_tool(
    "query_memory",
    {
        "query": "payment gateway stripe paypal",
        "query_context": "Finding onboarding material for the payments team",
        "k": 5
    }
)

# 3. Link the relevant ones to the onboarding memory
execute_aximem_tool(
    "link_memories",
    {
        "memory_id": onboarding_memory["id"],
        "related_ids": [memory["id"] for memory in payment_memories["primary_memories"]]
    }
)
```

### Scenario 3: Infrastructure Incident Capture

**Context:** Redis server failed, you resolved it and want to record it for future reference.

```python
# 1. Create incident memory
incident = execute_aximem_tool(
    "create_memory",
    {
        "title": "Redis failover incident - memory exhaustion",
        "content": "Cache Server 01 ran out of memory due to unbounded key growth. Implemented maxmemory-policy=allkeys-lru and set maxmemory=4gb. Also added monitoring alerts at 80% memory usage.",
        "importance": 9,
        "tags": ["incident", "redis", "infrastructure", "production"],
        "context": "Production incident on 2025-01-18, resolved in 45 minutes",
        "keywords": ["redis", "memory", "failover", "monitoring"]
    }
)

# 2. Record the follow-up as a memory
followup = execute_aximem_tool(
    "create_memory",
    {
        "title": "Implemented Redis memory monitoring",
        "content": "A check compares used_memory with maxmemory every minute and alerts at 80% usage to prevent future incidents.",
        "context": "Follow-up action from the Redis memory exhaustion incident",
        "keywords": ["redis", "memory", "monitoring", "alert"],
        "tags": ["monitoring", "prevention", "redis"],
        "importance": 8
    }
)

# 3. Link the follow-up to the incident memory
execute_aximem_tool(
    "link_memories",
    {"memory_id": incident["id"], "related_ids": [followup["id"]]}
)
```

### Scenario 4: Research and Decision Making

**Context:** Researching database options, recording findings, and making a decision.

```python
# 1. Use one project scope for the whole evaluation
project = "database-evaluation-2025"

# 2. Capture atomic insights as memories
insight1 = execute_aximem_tool(
    "create_memory",
    {
        "title": "pgvector: Best for existing PostgreSQL setups",
        "content": "pgvector avoids a separate vector database when PostgreSQL is in use.",
        "context": "Capturing a conclusion from the vector database comparison",
        "keywords": ["pgvector", "postgresql", "vector-database"],
        "tags": ["database", "pgvector", "vectors"],
        "importance": 8,
        "project": project
    }
)

insight2 = execute_aximem_tool(
    "create_memory",
    {
        "title": "Qdrant: Best performance for large-scale vector search",
        "content": "Qdrant performs well at large scale but requires a separate service.",
        "context": "Capturing a conclusion from the vector database comparison",
        "keywords": ["qdrant", "vector-database", "performance"],
        "tags": ["database", "qdrant", "vectors"],
        "importance": 8,
        "project": project
    }
)

# 3. Make decision and create decision memory
decision = execute_aximem_tool(
    "create_memory",
    {
        "title": "Decision: Qdrant for the memory store",
        "content": "Selected Qdrant because it holds vectors and payload together and needs no SQL database next to it.",
        "context": "Final decision from the vector database evaluation",
        "keywords": ["qdrant", "vector-database", "database-decision"],
        "tags": ["decision", "database", "qdrant", "aximem"],
        "importance": 10,
        "project": project
    }
)

# 4. Manually link related insights to decision
execute_aximem_tool(
    "link_memories",
    {"memory_id": decision["id"], "related_ids": [insight1["id"]]}
)

execute_aximem_tool(
    "link_memories",
    {"memory_id": decision["id"], "related_ids": [insight2["id"]]}
)
```

---

## Best Practices

### Memory Creation
- **One concept per memory** - Follow atomic memory principle
- **Title it first** - If you can't easily title it, break it down further
- **High importance for reusable knowledge** - Use 8-10 for architectural decisions and patterns
- **Always provide context** - Future you will thank past you
- **Tag consistently** - Develop a tagging taxonomy for your knowledge domain

### Project Scope
- **Scope queries to a project** - Dramatically improves search relevance
- **Use one spelling per project** - `billing` and `Billing` are two scopes
- **Leave a memory unscoped when it applies everywhere** - An unscoped query still finds scoped memories

### Knowledge Graph
- **Build links as you learn** - Don't wait to build complete graphs
- **Capture context liberally** - Record temporal and contextual information in the `context` field
- **Link related memories** - Creates rich context for queries

### Long-form Knowledge
- **Split detailed content (more than about 1,200 characters of technical text) into atomic memories** - ADRs, research and specifications become several memories, one concept each
- **Link the atoms to each other** - Use `link_memories` to preserve the connection between related pieces
- **Keep code snippets short** - A memory holds about 1,200 characters of technical text, so store the idea and point at the source file with `source_files`

### Search & Retrieval
- **Query early and often** - Check existing knowledge before creating duplicates
- **Use natural language** - Semantic search works better than keyword matching
- **Pass `project` for focus** - Especially when one tenant keeps several projects
- **Check auto-linked memories** - Often find related context you didn't know existed

---

## Token Budget & Performance

Aximem protects your LLM context window with configurable token budgets:

- **Default: 8,000 tokens** per query result
- **Max 20 memories** returned per query
- **Primary result order**: Importance (high first); ties keep search order, even without truncation
- **Graceful truncation**: If over budget, lower-priority memories excluded

Configure via environment variables:
```bash
MEMORY_TOKEN_BUDGET=8000
MEMORY_MAX_MEMORIES=20
```

---

## Additional Resources

- [Configuration Guide](configuration.md) - All environment variables
- [Connectivity Guide](connectivity_guide.md) - MCP client setup
- [Search Documentation](search.md) - Embedding pipeline details
- [MCP Protocol](https://modelcontextprotocol.io/) - MCP specification

---

**Last Updated:** 2025-01-22
**Aximem Version:** 0.1.x
