# Core Concepts

Aximem organizes knowledge into memories, grouped by an optional project scope, and owned by a tenant. Understanding when to use each makes the difference between a cluttered knowledge dump and a useful, searchable knowledge graph.

---

## The Building Blocks

### Memories

**Atomic knowledge units** - one concept per note.

Memories are the core of Aximem. Each memory captures a single fact, decision, preference, or insight. Think of them as the nodes in your knowledge graph.

**Important:** Memories are the only stored type. A project is a label on a memory, not a separate record.

Good memories are:
- **Easily titled** - if you can't summarize it in ~10 words, it's probably not atomic
- **Self-contained** - understandable without needing to read other memories
- **Linkable** - small enough to connect precisely to related concepts

**Examples:**
- "Chose Stripe over PayPal for lower fees and better webhook support"
- "Use temperature 0.7 for creative tasks, 0.2 for factual queries"
- "Scott prefers explicit error handling over silent fallbacks"

**Limits:** 200 char title; content of about 1,200 characters of technical text (445 tokens in all with the default models; the number follows the window, the special tokens and the prefix of each model, see [GPU models](gpu-models.md#the-size-of-a-memory): a longer memory is refused)

**Provenance tracking:** Memories can optionally track their origin for traceability:
- `source_repo` - Repository where the knowledge originated
- `source_files` - Specific files that informed the memory
- `source_url` - URL to original source material
- `confidence` - How confident the encoding agent was (0.0-1.0)
- `encoding_agent` - Which AI/process created this memory
- `encoding_version` - Version of the encoding process
- `agent_id` - Logical identity of the agent (e.g., 'CodeAgentUltra')
- `agent_version` - Version of the agent
- `agent_model` - LLM model used (e.g., 'claude-sonnet-4-6')

### Projects

**Organizational scope** - groups memories by context.

A project is an optional free-form label (1 to 500 characters) on a memory. It is created the first time it is used, so there is nothing to set up. Projects help you filter queries to relevant knowledge. When working on the e-commerce platform, you don't need memories from the trading bot project cluttering your results.

**Examples:**
- `ecommerce-redesign`
- `q4-hiring`
- `agent-framework`

Pick one spelling per project: `billing` and `Billing` are two scopes.

### Tenants

**Ownership and isolation** - every memory belongs to exactly one tenant.

A tenant is the identity a request is authenticated as: the `tenant_id` claim of the token, else `tenant`, else `sub` (a static token names the tenant it is configured for; `AUTH_MODE=none` is the one `DEFAULT_TENANT`). A tenant reads and changes only its own memories, and its project scopes are its own: two tenants that use the label `billing` have two separate scopes. Another tenant's memory id behaves like an id that does not exist.

---

## Provenance Tracking

Aximem supports optional provenance fields on memories so you can trace where knowledge came from and which agent encoded it. This is particularly useful when multiple agents or tools write to the same knowledge base.

### Supported Fields

| Field | Description | Example |
|-------|-------------|---------|
| `source_repo` | Repository or project the knowledge came from | `"owner/repo"` |
| `source_files` | List of file paths that informed this object | `["src/payments.py"]` |
| `source_url` | URL to the original source material | `"https://github.com/..."` |
| `confidence` | Encoding confidence score (0.0–1.0) | `0.9` |
| `encoding_agent` | Software running the agent | `"OpenCode"` |
| `encoding_version` | Version of the encoding software | `"1.3.13"` |
| `agent_id` | Logical identity of the agent | `"CodeAgentUltra"` |
| `agent_version` | Version of the agent | `"1.0"` |
| `agent_model` | LLM model the agent used | `"claude-sonnet-4-6"` |

### Coverage by Object Type

- **All 9 fields**: Memories

### Environment-Level Defaults

Six environment variables let a server operator set provenance defaults that apply automatically to every create operation, without requiring individual agents to pass these values explicitly:

```
ENCODING_AGENT, ENCODING_VERSION, AGENT_ID, AGENT_VERSION, AGENT_MODEL, ENFORCE_ENV_OVERWRITE
```

The `apply_provenance_defaults()` utility fills in any missing provenance fields from these env values at create time.

### ENFORCE_ENV_OVERWRITE

When `ENFORCE_ENV_OVERWRITE=true`, environment defaults **override** any provenance values the calling agent provides. This lets a server operator enforce consistent provenance across a shared instance regardless of what individual agents pass in — useful for audit or compliance scenarios where you need to guarantee which tool and model encoded each object.

When `false` (the default), agent-provided values take precedence and env values only fill gaps.

---

## Decision Flow: What Goes Where?

| Question | Answer |
|----------|--------|
| Is it detailed analysis or a guide (more than about 1,200 characters)? | Several linked **Memories** |
| Is it a single fact, decision, or preference? | **Memory** |
| Does it help scope/filter other knowledge? | A **project** scope on the memories |

---

## The Litmus Test

### Long-form material

**Memory** = single concept, scannable, about 1,200 characters of technical text

Ask: "Is this ONE idea or MANY?" One idea = one memory. Many related ideas = several atomic memories, linked to each other.

- "Chose XTTS-v2 for voice cloning" - One memory
- "TTS Engine Evaluation comparing 5 engines with benchmarks" - One memory per engine and one for the verdict, linked together

### When to Use Projects

Give memories a project scope when you have:
- Multiple related memories that should be queried together
- Work context that you'll return to repeatedly
- A need to exclude unrelated knowledge from searches

---

## Worked Example 1: E-Commerce Project

You're building a payment system. Here's how to decompose the knowledge:

**Project scope:**
- `ecommerce-platform-v2`

**Memories (decisions and the evaluation of Stripe vs PayPal vs Square, split into atoms):**
- "Chose Stripe over PayPal: better webhooks, lower fees, superior fraud detection"
- "PCI compliance: use Stripe Elements to avoid handling raw card data"
- "Subscription billing requires Stripe Billing API, not one-time charges endpoint"
- "Jordan Taylor owns payment integration - hired specifically for Stripe experience"

**Links:**
- Memories link to → each other
- Everything scoped to → the `ecommerce-platform-v2` project

---

## Worked Example 2: AI Agent Project

You're developing a coding assistant agent. Here's the breakdown:

**Project scope:**
- `ai-coding-assistant`

**Memories (prompt engineering guidelines and decisions, split into atoms):**
- "Use Claude Sonnet for quick edits, Opus for complex refactoring"
- "Temperature 0.3 for code generation, 0.7 for explanations"
- "System prompt must include repo structure for accurate file references"
- "Context window overflow: summarize conversation history after 50k tokens"
- "Tool calls: prefer specific tools over generic bash when available"

**Links:**
- Related memories link to → each other
- Everything scoped to → the `ai-coding-assistant` project

---

## Quick Reference

| Type | Size | Contains | Links To |
|---|---|---|---|
| Memory | About 1,200 characters | One concept | Other memories of the same tenant |
| Project scope | A label | Scope/context | Memories carrying the label |

The knowledge graph emerges from these connections. Memories are the atoms; project scopes provide structure and context.
