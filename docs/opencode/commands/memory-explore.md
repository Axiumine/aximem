---
description: Deep exploration of the Aximem knowledge graph
---
# Memory Explore

Perform deep knowledge graph traversal to find related memories.

**Query**: $ARGUMENTS

## Exploration Strategy

- Explore DEEPLY - follow links aggressively and traverse the linked memories
- Be thorough - comprehensive exploration is valuable
- Track visited IDs to prevent cycles
- Surface only results relevant to the user's query in your final response
- Filter out tangential discoveries

## Phase 1: Semantic Entry

Start with a semantic search:

```
execute_aximem_tool("query_memory", {
  "query": "$ARGUMENTS",
  "query_context": "Deep exploration via /memory-explore command",
  "k": 5,
  "include_links": true,
  "max_links_per_primary": 5
})
```

Collect all primary_memories and linked_memories.

## Phase 2: Expand Memory Details

For each primary memory found, get full details:

```
execute_aximem_tool("get_memory", {"memory_id": <id>})
```

Extract: project, linked_memory_ids

## Phase 3: Follow the Links

For each expanded memory, get the memories it links to that are not yet visited:

```
execute_aximem_tool("get_memory", {"memory_id": <linked_id>})
```

Repeat for the new memories, skipping any ID already visited.

## Phase 4: Project Scope

For each discovered project scope, search again within it for memories the first query ranked too low:

```
execute_aximem_tool("query_memory", {
  "query": "$ARGUMENTS",
  "query_context": "Project-scoped exploration via /memory-explore command",
  "project": "<project scope>"
})
```

Fetch any new memories not already visited.

---

## Response Format

After exploration, provide a structured summary:

### Memories Found

**Primary (N):**
- [Title] (importance: X) - brief content snippet...

**Linked (N):**
- [Title] (importance: X) - connection type...

### Graph Summary

- Total: X memories across Y projects
- Key themes: [identified clusters]
- Suggested follow-up: /memory-explore "[related query]"

---

## Notes

If the graph is sparse, suggest:
- Broader search terms
- Different project scope
- Creating new memories to build the graph
