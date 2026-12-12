---
name: aximem-remember
description: >-
  Remember knowledge worth keeping — a decision made, a solution found, a preference stated,
  a pattern confirmed. Use when work surfaces something future sessions will need, or the
  user asks to remember something. Decides what is worth a memory and enforces
  query-before-create.
license: AGPL-3.0-only
tags: [memory, capture, curation, knowledge-management]
allowed-tools:
  - mcp__aximem__discover_aximem_tools
  - mcp__aximem__how_to_use_aximem_tool
  - mcp__aximem__execute_aximem_tool
  - Bash(aximem:*)
---

# Remembering knowledge in Aximem

Capture is a sequence, not a single call: decide that the content is a memory, ground it in
a project, check what already exists, then create atomically and link. Removal and rewriting
happen by supersession only — a memory does not become less true because it hasn't been
queried lately.

## Invoking operations

Operations are named by registry name (`query_memory`, `create_memory`, ...). Invoke via
whichever surface this agent has:

- **MCP**: `execute_aximem_tool(tool_name="create_memory", arguments={...})`
- **CLI**: `aximem call create_memory --args '{"title": "..."}' --json`

Get any operation's schema at runtime: `how_to_use_aximem_tool` (MCP) or
`aximem tools info <operation>` (CLI) — schemas are deliberately not repeated here.

## Step 1 — Route the type

| The content is... | Store as | Where |
|---|---|---|
| A single fact, decision, or preference | Memory | this skill, step 4 |
| Detailed analysis or a guide (more than about 1,200 characters) | Several linked atomic memories | this skill, step 4 |
| A goal decomposing into steps / a work item | Not a memory | Aximem has no plan or task store; keep it in the tracker the project already uses |

Done when: exactly one type is chosen, and content that is not a memory is left out.

## Step 2 — Resolve the project

Every write needs a deliberate project decision. A project is a free-form label on the memory
(the `project` argument), created the first time it is used. Derive the candidate from the repo:
`git remote get-url origin` → `owner/repo`. Reuse the spelling the project already uses
(`get_recent_memories` with `project` shows it; `billing` and `Billing` are two scopes). When
several labels could apply, ask; when the knowledge applies everywhere, leave `project` out.

Done when: the label is confirmed — discovered or user-chosen, or deliberately left out.

## Step 3 — Query before create

Search for overlapping knowledge using the candidate's own essence as the query
(`query_memory` with `query` and `query_context`). Classify every relevant hit:

| Existing memory is... | Action |
|---|---|
| Still accurate and covers the point | Link to it if related; skip creating a duplicate |
| Right but missing the new detail | Update it — confirm with the user first |
| A living note (it has a `key`) that the new knowledge changes | Save it again with the same `project` and `key` (step 4) — no confirmation needed, the old text stays as history |
| Contradicted by the new knowledge | Mark obsolete (confirm first) + create replacement |
| Overlapping but a distinct concept | Create new, then `link_memories` both |

Create and link freely; `update_memory` and `mark_memory_obsolete` rewrite history, so those
two always get user confirmation before executing.

Done when: every hit is classified and the create/update/skip decision is explicit.

## Step 4 — Create atomically

The atomicity test, before writing: Can the title say it in ~10 words? Is it self-contained
without reading other memories? Is it ONE decision, fact, or pattern? A sprawling "Project X
overview" fails the test — split it.

- Ideal content is about 1,200 characters of technical text at most. The server counts the memory in tokens and
  refuses one over the limit it tells in its instructions and in the description of `create_memory` (445 tokens with
  the default models, another number with other models; the refusal says "N tokens counted with the reranker's
  tokenizer, the limit is M"): split it into linked memories, never shorten it by dropping facts. Limits: title ≤200
  chars, content ≤2000, context ≤500, keywords ≤10 (each ≤100 chars), tags ≤10 (each ≤100 chars). Title and content must not
  be blank.
- Set `importance` from the rubric below. About 70% of memories belong at 7–8; reserve 9–10.

| Band | Use for |
|---|---|
| 9–10 | Foundational: personal facts, architectural principles in constant use |
| 8–9 | Critical solutions, major decisions |
| 7–8 | Useful patterns, strong preferences, tool choices, standard implementations |
| 6–7 | Milestones, minor context |
| 5 | Noise floor: bulk/automated captures meant to stay out of normal recall |

- Stamp provenance when derived from source material: `source_repo`, `source_files`
  (at most 50 paths), `source_url`.

Living notes: a memory that you expect to rewrite — a runbook, a status page, "the current
decision on X" — is saved with a `key`, a stable name of your own (≤200 chars). Saving again with
the same `project` and `key` stores the new text as the live memory and marks the previous one
obsolete (`superseded_by`), so `query_memory` returns only the latest and `get_memory` lists every
version. Reuse the exact key (and project) of the note: another spelling starts a second note. The
history is automatic and nothing is deleted, which is why a keyed save needs no confirmation. A
key cannot be added to or changed on an existing memory with `update_memory`. The size limit applies to every
version: a keyed save over it is refused and the live version stays.

Long-form variant: content over about 1,200 characters of technical text (or any create the server refuses for its token count) becomes 3–7 atomic memories, one per decision,
fact or pattern, tied together with `link_memories`. Reusable code is stored in a memory too:
name the language and the purpose in the title, and keep the snippet short.

Done when: the object exists, atomic, scored, and provenance-stamped where applicable.

## Step 5 — Link

Auto-linking connects each new memory to its nearest neighbours (similarity ≥ 0.7 by default).
Review what it picked up, then add `link_memories` manually only for the four kinds embeddings
miss: cross-domain connections, prerequisite chains, contrast (this-not-that), and evolution
(old approach → new approach).

Done when: auto-links reviewed and any of the four manual kinds added.

## Step 6 — Announce

This skill is the single source of truth for the announcement convention. After saving with
importance ≥ 7:

```
💾 Saved to memory: "<title>"
   Tags: <tags>
   Related: <linked memory titles>
```

Done when: the user can see what was saved and how it connected.
