---
description: Bootstrap a repository into Aximem's knowledge base
---
# Encode Repository

Systematically populate the Aximem knowledge base with comprehensive project context using the Zettelkasten-inspired bootstrap protocol.

## Purpose

Transform an undocumented or lightly-documented codebase into a rich, searchable knowledge repository. Use this when:
- Starting to use Aximem for an existing project
- Onboarding a new project into the memory system
- Preparing a project for AI agent collaboration
- Creating institutional knowledge for team members

## Arguments

$ARGUMENTS

Parse for:
- **Project path**: Directory to encode (default: current working directory)
- **Project name**: Override auto-detected name (optional)
- **Phases**: Specific phases to run (optional, default: all)

---

## Phase 0: Discovery & Assessment (ALWAYS START HERE)

### Step 1: Check for Existing Project Memories

A project is a scope label on memories, not a record: use the repository name (`owner/repo-name`) as the `project` value of every memory in this run. There is nothing to create first.

```
execute_aximem_tool("get_recent_memories", {"limit": 5, "project": "owner/repo-name"})
```

If memories come back, this repository was encoded before: treat the run as a refresh.

### Step 2: Assess Project Size & Scope

Explore the codebase to determine:

**Project Size:**
- Lines of code: Small <5K, Medium 5K-50K, Large >50K
- File count: Small <50, Medium 50-500, Large >500

**Project Type:**
- Simple app/script
- Standard web app
- Library/SDK
- Microservice
- Monorepo
- Integration/ETL

### Step 3: Query Existing KB Coverage

```
execute_aximem_tool("query_memory", {
  "query": "<project-name> architecture overview",
  "query_context": "Assessing existing knowledge base coverage for bootstrap",
  "k": 10,
  "include_links": true,
  "project": "owner/repo-name"
})
```

### Step 4: Analyze Current Codebase

Read key files:
- README.md
- pyproject.toml / package.json / Cargo.toml
- Main entry points
- Configuration files

### Step 5: Gap Analysis

Compare KB vs Codebase:
- What's documented and current?
- What's documented but outdated?
- What's missing from KB?
- What memories reference non-existent code?

Report gap analysis before proceeding.

---

## Memory Targets by Project Profile

| Profile | Phase 1 | Phase 2 | Phase 3 | Phase 4 | Phase 5 | Total Memories |
|---|---|---|---|---|---|---|
| Small Simple | 3-5 | 3-5 | 3-5 | 2-4 | 0-3 | 11-22 |
| Small Complex | 5-7 | 5-8 | 5-8 | 4-6 | 0-5 | 19-34 |
| Medium Standard | 5-10 | 10-15 | 8-12 | 5-10 | 0-8 | 28-55 |
| Large | 8-12 | 15-20 | 12-18 | 10-15 | 0-12 | 45-77 |

**Note**: Phase 5 shows "0-X" because decision memories are ONLY created when explicit documentation exists.

---

## Phase Completion Gates

**CRITICAL**: Do not proceed to the next phase until the current phase meets its minimum targets.

After each phase, report:
```
Phase [N] Complete:
- Created: [X] memories
- Minimum required: [targets from table above]
- Status: ✅ Met / ❌ Not met (explain gaps)
```

### Mandatory Phases (CANNOT SKIP)

| Phase | Minimum Output | Gate Requirement |
|-------|---------------|------------------|
| 0: Discovery | Gap analysis report | Report before proceeding |
| 1: Foundation | 5 memories | All 5 core memories created |
| 2: Architecture | Layer memories | 1 memory per identified layer |
| 3: Patterns | 3+ pattern memories | Pattern count met |

### Conditional Phases (Skip if criteria not met)

| Phase | Condition | Skip Message |
|-------|-----------|--------------|
| 4: Features | Features exist | "No distinct features beyond core architecture" |
| 5: Decisions | Explicit documentation exists | "No explicit decision documentation found" |

---

## Phase 1: Project Foundation (5-10 memories)

### Create Foundation Memories

1. **Project Overview** (Importance: 10)
   - Problem solved, users, unique value, status

2. **Technology Stack** (Importance: 9)
   - Language, frameworks, critical dependencies

3. **Architecture Pattern** (Importance: 10)
   - Style, major components, data flow

4. **Development Setup** (Importance: 8)
   - Prerequisites, install steps, configuration

5. **Testing Strategy** (Importance: 8)
   - Frameworks, categories, commands

---

## Phase 2: Architectural Deep Dive (10-15 memories)

One memory per major architectural layer:
- Routes/Controllers
- Service/Business Logic
- Repository/Data Access
- Models/Domain Objects
- Middleware
- Authentication
- Configuration

Template:
```
{
  "title": "[Project] - [Layer] Layer Implementation",
  "content": "Purpose, location, patterns used, interactions, design decisions",
  "context": "Understanding this layer for [specific tasks]",
  "keywords": ["layer-name", "pattern", "directory"],
  "tags": ["architecture", "layer"],
  "importance": 8,
  "project": "owner/repo-name"
}
```

**Checkpoint**: Report layer memories created before proceeding.

---

## Phase 3: Key Patterns & Practices (MANDATORY, 3+ memories)

**THIS PHASE IS MANDATORY** - Minimum 3 pattern memories.

### Pattern Categories to Search

Search for these pattern types:

1. **Dependency Injection / IoC**
   - Search: `@inject`, `Depends(`, `container`, `provider`

2. **Error Handling**
   - Search: `except`, `catch`, `Error`, `Exception`, error middleware

3. **Database Patterns**
   - Search: `@transactional`, `session`, `commit`, `rollback`, connection pools

4. **Async/Concurrency**
   - Search: `async def`, `await`, `Promise`, `Future`, `lock`, `queue`

5. **Validation**
   - Search: `validate`, `schema`, `Pydantic`, `zod`, `@validator`

6. **Caching**
   - Search: `@cache`, `redis`, `lru_cache`, cache invalidation

7. **Event/Message Patterns**
   - Search: `emit`, `subscribe`, `publish`, `on_event`, message queues

8. **Configuration**
   - Search: `settings`, `config`, `env`, `.env`, secrets management

### Pattern Memory Template

```
{
  "title": "[Project] - Pattern: [Pattern Name]",
  "content": "Where used, how implemented, key files, example usage",
  "context": "Common pattern for [use case]",
  "keywords": ["pattern", "specific-pattern-name"],
  "tags": ["pattern", "implementation"],
  "importance": 8,
  "project": "owner/repo-name"
}
```

**Checkpoint**:
```
Phase 3 Complete:
- Pattern memories created: [count]
- Pattern categories covered: [list]
- Minimum required: 3 memories
- Status: ✅ Met / ❌ Not met
```

---

## Phase 4: Critical Features (1-2 per feature)

### Feature Categories to Identify

1. **User-Facing Features**
   - Authentication/authorization
   - Data visualization/dashboards
   - User management
   - Notifications

2. **Integration Features**
   - External API integrations
   - Data import/export
   - Webhook handlers

3. **Background/Scheduled Tasks**
   - Cron jobs
   - Queue workers
   - Data sync processes

4. **Core Business Logic**
   - Domain-specific workflows
   - Calculation engines
   - State machines

### Feature Memory Template

```
{
  "title": "[Project] - Feature: [Feature Name]",
  "content": "User perspective, technical approach, key files, data flow, dependencies",
  "context": "Critical feature that [business value]",
  "keywords": ["feature", "specific-feature-area"],
  "tags": ["feature", "implementation"],
  "importance": 8,
  "project": "owner/repo-name"
}
```

**Checkpoint**:
```
Phase 4 Complete:
- Feature memories created: [count]
- Major features documented: [list]
- Status: ✅ Complete / ⏭️ Skipped (no distinct features)
```

---

## Phase 5: Design Decisions (CONDITIONAL - DOCUMENTATION ONLY)

**CRITICAL: This phase is CONDITIONAL. Only capture decisions that are EXPLICITLY documented.**

### What Counts as "Documented"

✅ **DO create decision memories for**:
- ADRs (Architecture Decision Records) in `docs/adr/` or similar
- README sections titled "Why X", "Rationale", "Design Decisions"
- Code comments explicitly stating "We chose X because Y"
- CONTRIBUTING.md or DESIGN.md files explaining choices
- Commit messages or PR descriptions with explicit rationale

❌ **DO NOT create decision memories for**:
- Inferred decisions (e.g., "They use PostgreSQL so they must value ACID")
- Technology choices without documented rationale
- Patterns you observe but aren't explained
- Your assumptions about why something was built a certain way
- Standard framework conventions (e.g., "FastAPI uses Pydantic")

### Search Patterns

```
# ADR files
Glob: **/adr/**/*.md, **/decisions/**/*.md, **/docs/architecture*.md

# Decision markers in code
Grep: "DECISION:", "RATIONALE:", "WHY:", "We chose", "Reason:"

# README decision sections
Grep: "## Why", "## Design", "## Architecture Decisions", "## Rationale"
```

### Process

1. Search for explicit decision documentation using patterns above
2. For each documented decision found, create memory with source citation
3. **If NO explicit documentation found**:
   - Report: "No explicit decision documentation found in repository"
   - **SKIP this phase entirely**
   - Do NOT create any decision memories based on inference

### Template for Documented Decisions

```
{
  "title": "[Project] - Decision: [Topic]",
  "content": "Decision: [what was decided]. Rationale: [QUOTE from docs]. Source: [file path]",
  "context": "Documented decision from [source file]",
  "keywords": ["decision", "topic-area"],
  "tags": ["decision", "documented"],
  "importance": 9,
  "project": "owner/repo-name"
}
```

**Checkpoint**:
```
Phase 5 Complete:
- Decision documentation found: Yes/No
- Decision memories created: [count]
- Sources: [list of files]
- Status: ✅ Complete / ⏭️ Skipped (no documentation found)
```

---

## Execution Guidelines

### Mandatory Phases (CANNOT SKIP)

| Phase | Minimum Output | Gate Requirement |
|-------|---------------|------------------|
| 0: Discovery | Gap analysis report | Report before proceeding |
| 1: Foundation | 5 memories | All 5 core memories created |
| 2: Architecture | Layer memories | 1 per identified layer |
| 3: Patterns | 3+ memories | Pattern count met |

### Conditional Phases (Skip if criteria not met)

| Phase | Condition to Run | Skip Message |
|-------|-----------------|--------------|
| 4: Features | Distinct features exist | "No distinct features beyond core architecture" |
| 5: Decisions | Explicit docs exist | "No explicit decision documentation found" |

### Execution Rules

1. **Execute phases in order**: 0 → 1 → 2 → 3 → 4 → 5
2. **Check gates**: Each mandatory phase must meet minimums before proceeding
3. **Report checkpoints**: Use checkpoint format after each phase
4. **Skip conditionals**: Only if skip criteria explicitly met
5. **Never skip mandatories**: Phases 0, 1, 2, 3 must always run
6. **Update outdated memories** as discovered
7. **Mark obsolete** memories that reference removed code
8. **Link new memories** to existing related memories

## Quality Principles

- **One concept per memory** (atomic)
- **200-400 words ideal** per memory
- **Include context field** explaining relevance
- **Honest importance scoring** (most should be 7-8)
- **Quality over quantity**
- **Only document what's explicitly in the repo** (especially for decisions)

---

## Validation

After completion, test with validation queries:

```
# Test 1: Architecture understanding
execute_aximem_tool("query_memory", {
  "query": "How is the codebase architected?",
  "query_context": "Testing bootstrap coverage",
  "project": "owner/repo-name"
})

# Test 2: Implementation patterns
execute_aximem_tool("query_memory", {
  "query": "How do I add a new API endpoint?",
  "query_context": "Testing bootstrap coverage",
  "project": "owner/repo-name"
})

# Test 3: Linked knowledge
execute_aximem_tool("get_memory", {"memory_id": <architecture_memory_id>})
```

If searches return poor results, create additional memories in those areas.

---

## Final Encoding Summary

When encoding is complete, provide a summary in this format:

```
# [Project] Encoding Complete

## Items Created

| Type | Count | Minimum | Status |
|------|-------|---------|--------|
| Memories | [X] | [per profile] | ✅/❌ |
| Memory links | [Y] | - | - |

## Phase Completion

| Phase | Status | Output |
|-------|--------|--------|
| 0: Discovery | ✅ | Gap analysis |
| 1: Foundation | ✅ | [X] memories |
| 2: Architecture | ✅ | [X] memories |
| 3: Patterns | ✅ | [X] memories |
| 4: Features | ✅/⏭️ | [X] memories |
| 5: Decisions | ✅/⏭️ | [X] memories |

## Validation Queries Tested

- [Query 1]: [result quality]
- [Query 2]: [result quality]
- [Query 3]: [result quality]
```

---

## Report Progress

After each phase, report:
- Checkpoint status (using checkpoint format)
- Memories created
- Gaps remaining
- Next phase to execute

**Proceed automatically** to the next phase once the checkpoint is met. Do not wait for user confirmation.
