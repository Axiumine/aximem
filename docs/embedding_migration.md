# Embedding Provider Migration

When you switch embedding providers or models (e.g., from the default `TensorRT` provider to OpenAI, or from `bge-small-en-v1.5` to `text-embedding-3-small`), existing memory embeddings become incompatible. Different providers produce vectors with different dimensions and semantic spaces, so a search query embedded with the new provider won't match memories embedded with the old one.

The default provider, `TensorRT`, embeds on the NVIDIA GPU of the machine that runs Aximem with `BAAI/bge-small-en-v1.5` (384 dimensions). Aximem refuses to start when `EMBEDDING_DIMENSIONS` is not the width the model produces, and when the settings describe another embedder than the one that made the stored vectors (every memory collection records the provider, model, width, precision, gateway backend, pooling and prefixes it was filled with). The messages point here. Moving to another provider, or to a model of another width, is done with the steps below.

Aximem includes a built-in CLI tool to handle this migration safely.

---

## When You Need to Re-embed

You need to run a re-embedding migration whenever you change any of these settings:

| Setting | Example Change |
|---------|---------------|
| `EMBEDDING_PROVIDER` | `TensorRT` -> `OpenAI`, or any provider -> `gateway` |
| `EMBEDDING_MODEL` | `bge-small-en-v1.5` -> `text-embedding-3-small`, or `BAAI/bge-small-en-v1.5` -> `intfloat/e5-small-v2` (same width, another vector space) |
| `EMBEDDING_DIMENSIONS` | `384` -> `1536`, or `768` -> `256` for a model that can be cut |
| `EMBEDDING_POOLING` | `cls` -> `mean` (TensorRT only) |
| `EMBEDDING_QUERY_PREFIX`, `EMBEDDING_DOCUMENT_PREFIX` | none -> `query: ` and `passage: `; any provider |
| `EMBEDDING_TF32` | `false` -> `true` (TensorRT only; TF32 changes the vectors slightly) |
| `GATEWAY_BACKEND`, `GATEWAY_MODEL` | another backend or model behind the same gateway |

The same run also moves the data to a new Qdrant layout: after you change `QDRANT_SHARD_NUMBER`, `QDRANT_REPLICATION_FACTOR` or `QDRANT_WRITE_CONSISTENCY_FACTOR` (a collection keeps the layout it was made with, and the server refuses to start on a mismatch), `aximem-admin re-embed` creates the new memory collection in the layout the settings describe and rebuilds the links collection in it (see Step 3). Stop the server first.

If you only change non-embedding settings (auth, reranking, etc.), no re-embedding is needed.

---

## Quick Start

> **Warning: `aximem-admin re-embed` starts the migration at once, with no confirmation, and it must run while nothing else writes.**
>
> - **Stop every server before you run it, and start them after it has finished.** The switch of the live collection and the
>   rebuild of the links must happen while nothing is writing; a server left running refuses the writes that carry a
>   vector with a 409 once the embedder changed (see [A server that keeps running](#a-server-that-keeps-running)).
> - **When you changed `QDRANT_SHARD_NUMBER`, `QDRANT_REPLICATION_FACTOR` or `QDRANT_WRITE_CONSISTENCY_FACTOR`, the old
>   links collection is removed** after its links were copied into a new one in the new layout, and the previous links are
>   not kept. The previous memory collection is kept until you delete it.
> - Take an `aximem-admin backup` first if you want to be able to go back to the old layout or the old links, and use `--dry-run`
>   to see what would happen before anything is changed.

```bash
# 1. Update your .env with the new provider settings
EMBEDDING_PROVIDER=OpenAI
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIMENSIONS=1536
OPENAI_API_KEY=sk-...

# 2. Preview what will happen (no changes made)
aximem-admin --re-embed --dry-run

# 3. Run the migration
aximem-admin --re-embed
```

If running from source:

```bash
uv run main.py --re-embed --dry-run
uv run main.py --re-embed
```

---

## CLI Reference

### `--re-embed`

Runs the re-embedding migration instead of starting the server. Processes all memories across all
tenants, including obsolete memories, with the currently configured embedding provider and dimensions.
Counts and progress include obsolete memories. Their status and supersession metadata are preserved.
The memories are copied, embedded again, into a new Qdrant collection of the configured width; the
collection that serves searches changes only when the copy is complete and valid. This works even when
the live collection still holds vectors of another width, and when it holds no memories yet.

```bash
aximem-admin --re-embed [--batch-size N] [--dry-run]
```

`--batch-size` and `--dry-run` only apply together with `--re-embed`; used alone they are rejected with a usage error instead of starting the server.

### `--batch-size N`

Number of memories to process per batch. Must be a whole number of at least `1`; anything else is rejected before anything is created in Qdrant. Default: `20`.

Lower values use less memory and are safer for rate-limited APIs. Higher values are faster for local providers like TensorRT. Each batch is handed to the provider as one list of texts: TensorRT embeds it natively (in chunks of at most `EMBEDDING_MAX_BATCH` texts, 8 by default, one GPU call per chunk: a higher value is faster and costs GPU memory, see [Choosing the batch sizes](../README.md#choosing-the-batch-sizes)) and the `gateway` provider sends it as one request (split into requests of at most 256 texts when the batch is larger); the other remote providers still embed the texts of a batch one at a time.

```bash
aximem-admin --re-embed --batch-size 50    # faster for local providers
aximem-admin --re-embed --batch-size 5     # conservative for rate-limited APIs
```

### `--dry-run`

Shows configuration and memory count without making any changes. Use this to verify your setup before committing to a migration.
The preview is read-only: it creates no collection and writes no point. A Qdrant instance that holds no
Aximem collections yet is reported as empty.

```bash
aximem-admin --re-embed --dry-run
```

Output:

```
[1/4] Validating configuration...
  Provider: OpenAI (text-embedding-3-small)
  Dimensions: 1536
  Qdrant: http://localhost:6333 (collections aximem_*)
  Batch size: 20
  Memories to process: 127

[DRY RUN] Would re-embed 127 memories with the above configuration.
  No changes were made.
```

---

## What Happens During Migration

The tool follows a 4-step process. Nothing in the live collection is changed until the last moment, so a server that
is still running keeps serving searches from the old vectors while it runs. **Stop every server, and every command
that writes (`import`, a targeted rebuild), before you start, and start them again only after it has finished.**
The copy is made by version number, and a write that a running server makes during the switch can be lost (an edit
that was acknowledged and then overwritten by the catch-up copy of an older state, seen in the cluster tests with
writers running across the switch). A server that is still running when the alias moves refuses its writes from then
on (see [A server that keeps running](#a-server-that-keeps-running)).

### Step 1: Validate Configuration

Displays the target provider, model, dimensions, Qdrant URLs with the collection prefix, the layout the new collection
gets (shards, replication factor, write consistency factor) and the batch size. Confirms the settings are what you
intend before proceeding.

### Step 2: Open Qdrant

Connects to Qdrant, checks the collections (without insisting on the configured width, embedder or layout, since the
point is to replace vectors of another width or embedder and collections of another layout) and counts the memories to
process.

```
[2/4] Opening Qdrant...
  Memories to process: 127
```

### Step 3: Re-embed Memories Into a New Collection

Creates a new collection of the configured `EMBEDDING_DIMENSIONS` and copies every active and obsolete memory into it
in batches:
1. Reads a batch of memories from the live collection
2. Generates new embeddings using the configured provider
3. Writes the memories with their new embeddings into the new collection
4. Reports progress via a live progress bar

```
[3/4] Re-embedding memories into a new collection...
  [####################-----] 102/127 memories (80%)
```

Every write into the new collection is conditional on the memory's version, so an edit that happens while the copy
runs is never overwritten with an older text. Edits made meanwhile are picked up by further scans of the old
collection and once more after the switch.

The scans are complete or the run fails. On a cluster a read that asks a majority of the replicas for a memory that
another writer is rewriting at that moment can leave it out of the answer; the copy therefore lists the ids of each
page with a plain read, which never leaves one out, and fetches the memories themselves with a read that waits until
the replicas agree. When they never agree the run stops with `Error: ...` (a `ConflictError` naming the memory), the new
collection is discarded and the live one is untouched; run it again with the writers stopped. The copy of a page reads
back what it wrote: a memory counts as written when the new collection holds it at the version written or a newer one
(another writer's newer version counts, a write that did not take effect does not).

### Step 4: Validate and Switch

Runs three automated checks on the new collection:

1. **Count check** - Verifies every memory, including obsolete memories, has an embedding (the report names the
   memories counted when the run began and the memories the first pass wrote into the new collection, each counted
   once and only after it was read back; the check itself compares the number of points of the two collections)
2. **Dimension check** - Samples embeddings and confirms correct dimension count
3. **Search check** - Tests vector retrieval, including when all memories are obsolete

```
[4/4] Validating...
  Count check: 127 memories, 127 embeddings OK
  Dimension check: OK
  Search check: OK

  Successfully re-embedded 127 memories
  The live collection is now aximem_memories_20261020t101500ab12
  The previous collection aximem_memories_20261001t093000cd34 still holds the old vectors;
  delete it with the Qdrant API when satisfied with the results.
```

Only when all three pass does the live name move to the new collection. The previous collection is kept untouched.

When the links collection is not in the layout of the settings, it is rebuilt after the switch (the report says
`The links collection was rebuilt in the configured layout`). A collection keeps the layout it was created with and
cannot be renamed, so the links are copied to a staging collection (`<prefix>_links_relayout`) in the new layout, the
old links collection is removed, a new one is created in its place and filled from the staging copy, and the staging
copy is removed. The old collection is removed only after the staged copy holds every link, and the staged copy only
after the new collection does; if either copy is short the run stops with `Rebuilding the links stopped: ...` and
removes nothing. Nothing else may write links meanwhile, which is another reason to stop the server first. The previous
memory collection keeps the old layout, and the previous links are not kept.

**A run stopped half way** (power loss, `kill -9`, a node that went away) can leave the links only in the staging
collection: the old links collection is gone and the new one is missing or does not hold them all yet. While
`<prefix>_links_relayout` exists, `aximem-admin serve`, `aximem-admin import`, `aximem-admin backup` and `aximem-admin export` refuse with
`Qdrant collection <prefix>_links_relayout holds the links of <prefix>_links: an aximem-admin re-embed ... stopped ... Run
aximem-admin re-embed again`, because a server that started anyway would show no links and a backup or an export would leave
them out. Run `aximem-admin re-embed` again. The first thing that run does, before it embeds anything, is to copy the staged
links back and remove the staging collection, so the links are whole again within moments, whatever becomes of the rest
of the run (it then goes on as any `re-embed` does: it embeds every memory again into another new generation and
switches to it, which takes as long as the first run; stop it with Ctrl+C after the links are back if all you wanted was
the links, and the new generation is discarded). `aximem-admin restore` removes the staging collection, because the snapshot is
the source of truth for the links.

---

## Changing the model, the pooling or a prefix

The local embedder (`EMBEDDING_PROVIDER=TensorRT`) can run any embedder of the [supported
models](gpu-models.md#supported-models), and two of them of the same width are still two vector spaces: `BAAI/bge-small-en-v1.5`
and `intfloat/e5-small-v2` both give 384 numbers, and the numbers of one mean nothing to the other. The same holds for one
model pooled two ways (`cls` or `mean`) and for one model with and without the text written before a stored text or a query
(the prefix). A check of the width sees none of this, so every memory collection (every generation) records, beside the
provider, the model, the width, the precision and the gateway backend, the **profile of the embedder** that filled it: the
pooling (for the provider that pools its vectors, `TensorRT`), the prefix written before a stored text, the prefix written
before a query, and the revision of the model when its profile names one. The profile is what the settings give, and
where a setting is blank, what the model's own files and the list of supported models give
([what the server reads from a model](gpu-models.md#what-the-server-reads-from-a-model)).

The server compares the record with the profile of the settings when it starts, and again before the first write that
carries a vector. A start with another profile is refused, naming every difference at once (the settings that describe the
embedder are `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS`, `EMBEDDING_TF32`, `GATEWAY_BACKEND`,
`GATEWAY_MODEL`, `EMBEDDING_POOLING`, `EMBEDDING_QUERY_PREFIX` and `EMBEDDING_DOCUMENT_PREFIX`):

```
Qdrant collection aximem_memories_20261020t101500ab12 holds vectors made with provider TensorRT, model
BAAI/bge-small-en-v1.5, dimensions 384, precision fp32, pooling cls, query_prefix '', document_prefix '', but the settings
describe provider TensorRT, model intfloat/e5-small-v2, dimensions 384, precision fp32, pooling mean, query_prefix
'query: ', document_prefix 'passage: ': re-embed needed (model is 'BAAI/bge-small-en-v1.5' in the collection but
'intfloat/e5-small-v2' in the settings; pooling is 'cls' in the collection but 'mean' in the settings; query_prefix is '' in the
collection but 'query: ' in the settings; document_prefix is '' in the collection but 'passage: ' in the settings). The
settings that describe the embedder are ... Run `aximem-admin re-embed` to embed the memories again with the configured
embedder, or change the settings back
```

A prefix is shown in quotes, so that an empty one and one that ends in a space can be seen. Both prefixes are in the record,
although only the document prefix (and the pooling) changes the vectors that are stored: a changed query prefix is refused
too, because the server cannot tell that the memories were made with the query prefix that it now searches with.

**Collections made before profiles** record neither a pooling nor a prefix. They hold what the code of that time made, CLS
pooling and no prefix, and the server judges them so: a collection of the default model keeps starting, and is not rewritten,
as long as the settings still describe that: the same model, with CLS pooling and no prefix. `EMBEDDING_POOLING=mean` or a
prefix on it is refused until the memories are embedded again, and so is a model that pools by mean or has a prefix of its
own (e5, nomic, ...), which is another model as well.

**What the record does not see.** It takes the pooling and the prefixes from the settings and the line of the model in the
supported models, not from the files that the engine read. A supported model is recorded as it runs, but for a model that is
not on the list the files may say what the record does not: a model whose `1_Pooling/config.json` says mean pooling, with
`EMBEDDING_POOLING` blank, is pooled by mean and recorded as `cls`, and the same holds for a prefix that only its
`config_sentence_transformers.json` gives. A change of the model's name is still caught, but a change of what only its files
say is not compared. For a model that is not on the list, set `EMBEDDING_POOLING` and the two prefixes, so that the record
says what the embedder does.

**To change the model, the pooling or a prefix**, stop every server, set the new settings and run the migration; the
new generation records the new profile, and the server starts on it:

```bash
# settings: the model, and its width; leave the pooling and the prefixes blank for a supported model
EMBEDDING_MODEL=nomic-ai/nomic-embed-text-v1.5
EMBEDDING_DIMENSIONS=768            # or 512, 256, 128, 64: nomic can be cut to these widths

aximem-admin re-embed --dry-run         # the run opens Qdrant without insisting on the recorded embedder
aximem-admin re-embed
```

`--re-embed` embeds every memory on the document side of the model (with the document prefix). What is not in the record:
`MODEL_WINDOW_CAP` (it changes only how many tokens of a text longer than the old window are read), `EMBEDDING_MAX_BATCH`
and the reranker, whose change needs no re-embedding. The prefix settings apply to every embeddings provider and are in the
record of every provider, so a remote provider with a prefix is judged by the same rule; the pooling is recorded for
`TensorRT` only.

---

## A server that keeps running

A server checks which embedder made the vectors of the live collection when it starts, and refuses to start when it
is not its own. A server that was started before `aximem-admin re-embed` switched the alias to a generation of another
embedder (another provider, model, width, precision, gateway backend, pooling or prefix) would otherwise go on writing vectors of the
old model into the new generation, where nothing compares them with the others. Every write that carries a vector
(creating a memory, editing one, a targeted rebuild, `import`) therefore looks at the embedder the live generation
records, the first time it sees a generation, and writes nothing when it is not the one this process embeds with (a
create or an edit that was already being written when the alias moved, and an import that had written a batch by then,
are the exceptions, described below the example):

```
The memory collection aximem_memories_20261020t101500ab12 now holds vectors made with provider TensorRT, model ...,
but this server embeds with provider TensorRT, model ...: `aximem-admin re-embed` switched the memories to another embedder
while the server was running. Nothing was written. Restart the server with the settings of the new embedder (and stop
every server before the next `aximem-admin re-embed`)
```

REST answers 409 with that text and MCP shows it as a tool error. Reads keep working. A write that the switch overtook
(the alias moved while the memory was being stored or edited) did land, in the previous generation, and the catch-up copy
of `aximem-admin re-embed` may or may not carry it into the new one, so its text does not say that nothing was written; it says
``The write was made just before the switch, into the previous collection, and `aximem-admin re-embed` may or may not have carried
it into the new one: look for the memory before repeating the request.`` Look for the memory (search it or list the
project) before you create it or change it again, or the request may be applied twice. `aximem-admin import` is a command, not
a request: one that the switch overtook ends with `Error:` and a text that says ``The import was written, wholly or in
part, just before the switch, into the previous collection, and `aximem-admin re-embed` may or may not have carried it into the
new one: repeat the import after the restart, which leaves a memory that exists as it is, so nothing is stored
twice.`` An import is made to be repeated: a memory that exists (same id) is left exactly as it is. Repeating the
request does not help otherwise: the cure is the restart below. The cure is to restart the
server with the new settings (the settings file of the host and the environment of the service must describe the
embedder that `re-embed` used). The check is a guard against a forgotten server, not a reason to leave one running: a
server that was started with the same embedder as the new generation (a `re-embed` that only changed the layout) keeps
writing, into the new generation, and a write that straddles the switch is written again into the new generation.
It does not repair the case the cluster tests found with writers running across the switch (an edit acknowledged on the
old generation that the catch-up copy of an older state of the memory then overwrote), which is why the servers are
stopped first.

---

## Recovering Obsolete-Memory Warnings

Older full rebuilds removed vectors for obsolete memories. This prevented `create_memory` from
warning when new content closely matched them. After upgrading, run `aximem-admin --re-embed` once,
even if your embedding settings have not changed. The rebuild regenerates missing vectors from the
stored memory content using the current model and dimensions. It also works when every memory is
obsolete.

Obsolete memories remain excluded from normal queries and automatic links. The targeted
`rebuild_embeddings` tool still processes active memories only; use the full CLI rebuild for
recovery.

Embedding refreshes (both the CLI rebuild and `rebuild_embeddings`) never change a memory's
`updated_at`. The targeted tool also does not overwrite a newer vector: each memory is written only
if its version is still the one seen when the batch was read, and the check is part of the write
(a conditional write in Qdrant), so there is no window between check and write. A memory edited while the
rebuild is running is reported in `skipped_ids` and keeps the embedding generated for its new content.
`failed` entries carry a short reason code (`embedding_failed`, `persistence_failed`,
`auto_link_failed`, `not_found_or_not_owned`; an id that does not exist, belongs to another tenant or is obsolete is
reported as `not_found_or_not_owned`, not in `skipped_ids`, and an `auto_link_failed` entry also carries `"phase": "auto_link"`);
the underlying error is written to the server log.
An unknown project scope, or one that holds none of your memories, is rejected with a validation error.

---

## Failure Handling

The tool is designed to be safe. The live memory collection is never modified by a run that does not finish, so there
is nothing to restore. The one thing a run changes after it has switched is the links collection, when its layout
differs from the settings: if that run is stopped half way, the links wait in `<prefix>_links_relayout` until
`aximem-admin re-embed` is run again (see "Step 3" above).

### Automatic Discard

The new collection is deleted, and the live one keeps serving exactly as before, in these scenarios:

- **Embedding API error** (rate limit, network failure, invalid key)
- **Validation failure** (count mismatch, dimension mismatch, broken search)
- **Interrupt signal** (Ctrl+C / SIGTERM)

```
[3/4] Re-embedding memories into a new collection...
  [████░░░░░░░░░░░░░░░░░░░░░] 8/127 memories (6%)
  ERROR: OpenAI API rate limit exceeded
  The new collection was discarded; the live collection was not changed.
```

Run the command again once the cause is fixed; it starts from the live collection each time. A run that was killed
without a chance to clean up (power loss, `kill -9`) leaves an unused collection behind; it never serves searches
and you can delete it with the Qdrant API.

### Going Back After a Successful Migration

If you notice search quality issues after a successful migration, the previous collection still holds the old
vectors. Point the live name back to it with the Qdrant API (alias `<prefix>_memories`, see
[Qdrant Configuration](./configuration.md#qdrant-configuration)), or restore a snapshot made with
`aximem-admin backup` before the migration. Set the embedding settings back to what that collection was built with
before you start the server again, since startup refuses a collection whose width differs from
`EMBEDDING_DIMENSIONS`, that another embedder made, or whose layout differs from the `QDRANT_*` settings (the links
collection is not kept by a re-embed that changes the layout, so going back to the old layout takes another re-embed).

**Warning: `aximem-admin restore` replaces the memories and links of every tenant with the snapshot's, so everything written
after that snapshot is no longer in the live data.** Stop every server and take a fresh `aximem-admin backup` first (see the
[warning in the Configuration Guide](./configuration.md#operating-a-cluster)).

### Cleanup

The previous collection is retained after a successful migration. Delete it with the Qdrant API once you're satisfied:

```bash
curl -X DELETE -H "api-key: $QDRANT_API_KEY" "$QDRANT_URL/collections/<previous collection name>"
```

**Warning: this deletes the collection, with its memories and vectors, for good.** Check that the name is the previous collection and not
the one the alias `<prefix>_memories` points at. A backup taken after the migration holds the live generation only, so it
does not hold the collection you delete here; a snapshot made before the migration does.

---

## Common Migration Scenarios

### FastEmbed (removed) to TensorRT (local GPU)

The `FastEmbed` provider (local CPU, ONNX Runtime) no longer exists. `EMBEDDING_PROVIDER=FastEmbed` stops startup with an error that names the setting, and the `FASTEMBED_CACHE_DIR`, `FASTEMBED_LOCAL_FILES_ONLY` and `EMBEDDING_ONNX_PROVIDERS` settings are ignored (the server names each one in a warning at start, as it does for `RERANKING_ONNX_PROVIDERS` and `RERANKING_THREADS`). `TensorRT` is the default provider, so memories that were embedded by `FastEmbed` are moved over by removing the old line and re-embedding. The model name and the width stay the same, but the vectors come from another runtime and are not identical, so `--re-embed` rewrites all of them:

```bash
# settings file (or remove the EMBEDDING_PROVIDER line: TensorRT is the default)
EMBEDDING_PROVIDER=TensorRT
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
EMBEDDING_DIMENSIONS=384

# Migrate
aximem-admin --re-embed --batch-size 50
```

The first start downloads the model files once into `EMBEDDING_MODEL_DIR` and builds the engine (a few seconds); see [GPU models](./gpu-models.md) and [offline hosts](./gpu-models.md#model-files-and-offline-hosts). If the GPU, the TensorRT libraries or the model files are missing, `--re-embed` stops before anything is created in Qdrant with `Error: the embedder cannot start: ...`.

### Another embedder of the same width at start-up

A provider, model, precision (`EMBEDDING_TF32`), gateway backend, pooling or prefix that produces the same width passes the width check, but its vectors are not comparable with the stored ones, so queries would match nothing useful. The server refuses to start with `Qdrant collection <name> holds vectors made with <the recorded embedder>, but the settings describe <the configured one>: re-embed needed (...)`, and the parenthesis names each difference. Set the embedding settings back, or run `aximem-admin re-embed` (see [Changing the model, the pooling or a prefix](#changing-the-model-the-pooling-or-a-prefix)). A collection created before the record existed is taken to be the configured embedder's, with the profile of the code of that time (CLS pooling, no prefix), and records it, with a warning in the log.

### Wrong width at start-up

`EMBEDDING_DIMENSIONS` must equal the width the model produces, or one of the narrower widths that a model which can be cut lists ([Matryoshka widths](gpu-models.md#matryoshka-widths)). With the TensorRT provider the check runs at every start (and before `--re-embed` changes anything) and refuses with a `dimensions` cause that names both widths. The remote providers (`Azure`, `Google`, `OpenAI`, `Ollama`, `gateway`) are not asked at start-up, so they are checked on every reply instead: a vector of another width fails the call with `<provider> returned N-dimensional embeddings but EMBEDDING_DIMENSIONS is M`, before anything is stored or searched, and a `re-embed` or a targeted rebuild stops asking the provider text by text. Change `EMBEDDING_DIMENSIONS` to the width of the model, or choose a model of the width you configured; when the width of existing memories changes, `aximem-admin re-embed` copies them into a collection of the new width with fresh vectors.

### TensorRT (local GPU) to OpenAI (cloud)

```bash
# .env
EMBEDDING_PROVIDER=OpenAI
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIMENSIONS=1536
OPENAI_API_KEY=sk-...

# Migrate
aximem-admin --re-embed --batch-size 20
```

### TensorRT to Ollama (local)

```bash
# .env
EMBEDDING_PROVIDER=Ollama
OLLAMA_BASE_URL=http://localhost:11434
EMBEDDING_MODEL=nomic-embed-text
EMBEDDING_DIMENSIONS=768

# Migrate
aximem-admin --re-embed --batch-size 50
```

### OpenAI to Azure OpenAI

```bash
# .env
EMBEDDING_PROVIDER=Azure
EMBEDDING_MODEL=text-embedding-ada-002
EMBEDDING_DIMENSIONS=1536
AZURE_ENDPOINT=https://my-resource.openai.azure.com/
AZURE_DEPLOYMENT=text-embedding-ada-002
AZURE_API_VERSION=2023-05-15
AZURE_API_KEY=...
# text-embedding-ada-002 does not accept the `dimensions` parameter
AZURE_SUPPORTS_DIMENSIONS=false

# Migrate (same dimensions, but different provider = different vector space)
aximem-admin --re-embed
```

### Any provider to an HTTP embeddings gateway

```bash
# Settings (environment or the config file)
EMBEDDING_PROVIDER=gateway
EMBEDDING_DIMENSIONS=1024          # the width the gateway's model returns
GATEWAY_URL=https://embeddings.example.net
GATEWAY_BACKEND=local
GATEWAY_MODEL=embed-small
GATEWAY_AGENT_ID=aximem
GATEWAY_TOKEN=...

# Migrate (a new provider is a new vector space, even at the same width)
aximem-admin --re-embed --batch-size 100
```

The gateway answers with vectors of its model's width. If that differs from `EMBEDDING_DIMENSIONS`, the run stops at the first batch with an error that names both widths, and the new collection is discarded. A budget or model refusal (HTTP 403) and a rejected request (422) stop the run at once; a rate limit or an unavailable backend is retried a few times first. See [the gateway settings](./configuration.md#gateway-embedding-provider-configuration).

### Upgrading Model Within Same Provider

Even when staying on the same provider, switching models requires re-embedding:

```bash
# .env - switching from small to large model
EMBEDDING_PROVIDER=OpenAI
EMBEDDING_MODEL=text-embedding-3-large
EMBEDDING_DIMENSIONS=3072
OPENAI_API_KEY=sk-...

# Migrate
aximem-admin --re-embed
```

### OpenAI-Compatible Local Server (llama.cpp, vLLM)

Use the `OpenAI` provider with a custom `OPENAI_BASE_URL` to point at a local inference server serving GGUF or other models:

```bash
# .env
EMBEDDING_PROVIDER=OpenAI
EMBEDDING_MODEL=your-model-name
EMBEDDING_DIMENSIONS=1024
OPENAI_BASE_URL=http://localhost:8080/v1
OPENAI_SUPPORTS_DIMENSIONS=false

# Migrate
aximem-admin --re-embed
```

**Server-side batch size**: Local inference servers (llama.cpp, vLLM) have an internal processing batch size that limits the maximum input token count per request. llama.cpp defaults to `512` tokens, which may be too small for longer memories. If you see errors like `input (N tokens) is too large to process`, increase the server's batch size:

```bash
# llama.cpp - increase batch size to handle longer texts
llama-server -m model.gguf --embedding --batch-size 2048

# vLLM
vllm serve model-name --max-model-len 2048
```

A batch size of `2048` is recommended as a starting point. This is a server-side setting, not an Aximem setting — Aximem's `--batch-size` flag controls how many memories are processed per Qdrant write, not the token limit.

---

## Snapshots Before a Migration

The migration needs no backup of its own. To keep a copy of the old vectors independent of the previous collection
(for example on another machine), take a snapshot first with `aximem-admin backup` (see
[Qdrant Configuration](./configuration.md#qdrant-configuration)); the snapshot files are written to `BACKUP_DIR` and
are readable by their owner only.

---

## Tips

- **Always dry-run first** to verify your configuration and memory count
- **Use a conservative batch size** (10-20) for cloud providers to avoid rate limits
- **Use a larger batch size** (50-100) for local providers (TensorRT, Ollama) for faster processing, and for the `gateway` provider, which sends a batch as a single request
- **Don't delete the previous collection immediately** - verify search quality first by querying a few memories
- **Stop every server** before running re-embed, and start them after it has finished: the switch of the live collection
  must happen while nothing is writing (see [A server that keeps running](#a-server-that-keeps-running))
- The migration processes all users' memories in a single run (it's a global operation)

---

## Further Reading

- [Configuration Guide](./configuration.md) - All embedding provider settings
- [Search Documentation](./search.md) - How embeddings are used in search
