# Aximem Search Functionality

This section details Aximem's search functionality and associated configuration.

## Auto-Linking Pipeline

When a new memory is created, Aximem automatically builds knowledge graph connections:

```mermaid
flowchart LR
    A[Create memory] --> B[Generate embedding]
    B --> C[Store memory]
    C --> D[Find nearest memories]
    D --> E{Cosine similarity ≥ threshold?}
    E -- Yes, up to configured limit --> F[Link memories]
    E -- No --> G[Leave unlinked]
```

**How it works:**

1. **Encode** - Title, content, context, keywords, and tags are combined into a vector embedding
2. **Store** - The embedding is stored in Qdrant as the vector of the memory's point, next to its payload
3. **Similarity Search** - Existing memories are searched for semantic similarity
4. **Threshold** - Only matches with cosine similarity of at least 0.7 are kept by default
5. **Auto-Link** - Up to `MEMORY_NUM_AUTO_LINK` qualifying memories are linked (bidirectional)

This builds a knowledge graph where related concepts connect without manual intervention.

Set `MEMORY_SIMILARITY_THRESHOLD` to adjust the cutoff. Auto-linking does not use
cross-encoder reranking.

## Query Search Pipeline

`query_memory` searches in two ways at once and fuses them:

1. **Dense leg.** The query is embedded and Qdrant returns the memories nearest to it by cosine similarity. This finds a
   memory by its meaning, and it is where a paraphrase is found.
2. **Keyword leg.** Qdrant ranks the memories by BM25 against the words of the query, on a full-text index of the
   `content` of each memory (`LEXICAL_SEARCH_FIELDS`, one leg per field; `title`, `context` and `keywords` can be added). This finds a memory by an exact
   token, which a dense embedding blurs: `#2335`, `db2`, `ADR-0042`, a branch name, a port, a commit hash. The `word`
   tokenizer splits on anything that is not a letter or a digit, so `#2335` is found by `2335`, `db2` stays one term and
   `ADR-0042` is `adr` and `0042`. A term matches whole: `db` does not find `db2`. The leg reads the whole query, with no
   window, and a point matches when it holds any of the words (the more of them, and the rarer, the higher it ranks). The
   statistics of the ranking (how rare a word is) are those of the tenant's own memories.
3. **Fusion.** Qdrant fuses the legs by reciprocal rank fusion (ranks, not scores, so the two kinds of score need no
   common scale), with the dense leg counting `LEXICAL_SEARCH_DENSE_WEIGHT` (2) against 1 for each keyword leg: with equal
   weights the keyword legs pushed memories that the vector search had right out of the first five (see the evaluation in the
   changelog). Each leg returns `DENSE_SEARCH_CANDIDATES` memories (at least `k`), the fusion returns the same number
   when reranking is on and `k` when it is off.
4. **Rerank.** When reranking is enabled and more than `k` candidates are returned, a cross-encoder reranks them using
   `query` and `query_context`; a memory only the keyword leg found is a candidate like any other.

Every leg and the fusion carry the same filter: the tenant, active memories, and the optional importance, project and
excluded ids. `similarity` of a result stays the cosine similarity of the memory to the query (the fusion score has no fixed
range, so it is not reported); the order before the reranker is the fused one. The query and every memory are embedded
on the NVIDIA GPU with TensorRT in strict fp32 by default (see [GPU models](gpu-models.md)), and the local reranker runs
there too; `RERANKING_PROVIDER=HTTP` sends the candidates to a rerank service instead. The keyword leg is plain text
processing inside Qdrant (no model, no GPU). `LEXICAL_SEARCH_ENABLED=false` goes back to the dense leg and the reranker alone,
without touching any data.

Automatic linking and the obsolete-memory warning use the dense leg alone: they compare a stored memory with others, which
is what the vector is for.

The full-text indexes are made at start on the live collection (they are built from the memories that are stored, with no
re-embedding), and a start refuses an index that has no BM25 scoring or another tokenizer, which is what a Qdrant older
than 1.20.0 leaves (it accepts the parameter and drops it). Aximem therefore needs Qdrant 1.20.0 or newer.

---

## Embedding Providers

### TensorRT (default)
`EMBEDDING_PROVIDER=TensorRT` embeds in the server process on the NVIDIA GPU with `BAAI/bge-small-en-v1.5` by default (CLS pooling, L2 normalised, 384 dimensions, texts truncated to 512 tokens), in strict fp32. Any embedder of the [supported models](gpu-models.md#supported-models) can be chosen instead: the pooling, the prefixes and the window are read from the model's own files, a search query is embedded with the query prefix of the model (`query: ` for e5) and a stored text with its document prefix, so the two sides of a search are not the same text for such a model. There is no CPU path: a host without a usable GPU refuses to start and says why. See [GPU models](gpu-models.md).

Each model reads at most its own window of tokens (512 for the default ones), so the server counts every new or edited
memory with the tokenizer of each model it holds the tokenizer of and refuses one over the limit of either, so that every
word that is stored can be found: 445 tokens with the default models (the reranker's window of 512, minus
`MEMORY_QUERY_RESERVED_TOKENS` for the reranker's query, minus 3 special tokens, counted with the reranker's tokenizer; 444
when the reranker is `BAAI/bge-reranker-base`, whose pair has 4), and for the embedder its window less the special tokens
and less the tokens of its document prefix on the embedding text (510 for the default, 508 for e5, 254 for MiniLM-L6, 2042
for nomic read up to 2048). The number told is the smaller one. A remote model is counted too when a tokenizer is named for
it (`EMBEDDING_TOKENIZER`, `RERANKING_TOKENIZER`; tiktoken for the OpenAI models). The start-up log line `memory size
limit: ...` says which number applies on a machine, and it is the one the server instructions and the tool descriptions
tell. See [the size of a memory](gpu-models.md#the-size-of-a-memory).

### [Google](https://ai.google.dev/gemini-api/docs/embeddings)
Google embedding models available via the Gemini API (`EMBEDDING_PROVIDER=Google`, `GOOGLE_AI_API_KEY`). The requested vector width is `EMBEDDING_DIMENSIONS`.

### [Azure](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/tutorials/embeddings?view=foundry-classic&tabs=command-line)
Azure Foundry OpenAI embeddings (`EMBEDDING_PROVIDER=Azure`; endpoint, deployment, API version and key are required).

### OpenAI
OpenAI embeddings (`EMBEDDING_PROVIDER=OpenAI`, `OPENAI_API_KEY`), or any OpenAI-compatible server such as llama.cpp, vLLM or LiteLLM through `OPENAI_BASE_URL`.

### Ollama
A local [Ollama](https://ollama.com/) server (`EMBEDDING_PROVIDER=Ollama`, `OLLAMA_BASE_URL`). The `ollama` SDK is installed with the server.

### Gateway
An optional HTTP embeddings gateway (`EMBEDDING_PROVIDER=gateway`). Texts go out in batches of up to 256 and the returned vectors are checked against `EMBEDDING_DIMENSIONS` before they are stored. See the [gateway settings](configuration.md#gateway-embedding-provider-configuration).

Every remote provider checks the width of each reply against `EMBEDDING_DIMENSIONS` and refuses a reply of another width or with a number that is not finite. Changing the provider, the model or the width for memories that already exist needs a re-embed, see [Embedding Migration](embedding_migration.md).

## Configuration

The settings below drive search; [Search Configuration](configuration.md#search-configuration) and [Memory Configuration](configuration.md#memory-configuration) explain each one.

| Setting | Default | Effect |
|---|---|---|
| `EMBEDDING_PROVIDER` | `TensorRT` | Which embedder runs: `TensorRT`, `Azure`, `Google`, `OpenAI`, `Ollama` or `gateway` |
| `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS` | `BAAI/bge-small-en-v1.5`, `384` | The model and the width of its vectors |
| `MEMORY_QUERY_RESERVED_TOKENS` | `64` | Room kept for the reranker's query in its window; a memory may have the window (512) minus this minus the 3 special tokens of a BERT reranker's pair (445), counted with the reranker's tokenizer, or `create_memory` and `update_memory` refuse it. A reranker whose tokenizer the server holds only (the local one, or an HTTP one with `RERANKING_TOKENIZER`); the embedder has its own limit (its window less its special tokens and prefix, 510 by default) on the embedding text |
| `EMBEDDING_TOKENIZER`, `EMBEDDING_WINDOW` | blank | The tokenizer (a tiktoken encoding or a `tokenizer.json` path) and the window of a remote embedder, so that a memory it would cut is refused; blank: tiktoken for the OpenAI and Azure models, none for another |
| `RERANKING_TOKENIZER`, `RERANKING_WINDOW` | blank | The same for the HTTP reranker (window blank: 512) |
| `MEMORY_NUM_AUTO_LINK` | `3` | How many similar memories a new memory is linked to (`0` turns auto-linking off) |
| `MEMORY_SIMILARITY_THRESHOLD` | `0.7` | Minimum cosine similarity for an automatic link |
| `DENSE_SEARCH_CANDIDATES` | `20` | Candidates fetched by vector search before reranking (at least `k` are always fetched). Also the default largest batch of the local reranker engine, so one search is one pass (`RERANKING_MAX_BATCH`) |
| `RERANKING_ENABLED`, `RERANKING_PROVIDER` | `true`, `TensorRT` | Whether and where candidates are reranked: `TensorRT` on the local GPU or `HTTP` |
| `MEMORY_TOKEN_BUDGET`, `MEMORY_MAX_MEMORIES` | `8000`, `20` | Token and count budgets of a query result |
| `OBSOLETE_WARNING_ENABLED`, `OBSOLETE_WARNING_THRESHOLD` | `true`, `0.89` | The obsolete-memory warning on `create_memory` |
