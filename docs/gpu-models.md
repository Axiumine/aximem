# GPU Models: Embeddings and Reranking

Aximem computes embeddings and reranks search results on the NVIDIA GPU of the machine it runs on,
with TensorRT 11, in strict fp32. Neither model uses ONNX Runtime, and there is **no CPU path, no
fallback and no skip** for them. A server whose GPU or TensorRT libraries are not usable refuses to
start and says why.

| Model | Setting | Default | What it does |
|---|---|---|---|
| Embedder | `EMBEDDING_PROVIDER=TensorRT` | `BAAI/bge-small-en-v1.5`, 384 dimensions | Turns every memory and every query into a vector |
| Reranker | `RERANKING_PROVIDER=TensorRT` | `Xenova/ms-marco-MiniLM-L-12-v2` | Re-orders the search candidates with a cross-encoder |

The ways to run without the GPU are explicit choices: another embeddings provider
(`EMBEDDING_PROVIDER=gateway`, `OpenAI`, `Azure`, `Google`, `Ollama`), `RERANKING_PROVIDER=HTTP` (a
remote rerank service) or `RERANKING_ENABLED=false` (no reranking). Nothing switches to them by
itself.

The defaults are not the only models: any embedder or reranker of the [supported models](#supported-models) can be chosen
with `EMBEDDING_MODEL` or `RERANKING_MODEL`, and the server reads how to use it (pooling, prefixes, window) from the
model's own files.

The keyword leg of a search (see [Search](search.md)) is plain text processing inside Qdrant: it has no weights, no model
and no GPU, so the rule above, which is about the two ML models, is not touched by it.

Both models run in one process on one CUDA context, so the GPU memory of the pair is the number to
plan with (see [GPU memory](#gpu-memory)).

## Host requirements

| Requirement | Version |
|---|---|
| GPU | NVIDIA, compute capability supported by TensorRT 11 |
| NVIDIA driver | R580 or newer (CUDA 13 capable) |
| CUDA runtime and TensorRT | installed by `uv sync` from the lock file, nothing to install system-wide |
| Operating system | Linux (the engine cache locks with `fcntl`) |
| Python | 3.14 |

No other hardware or operating system is supported, and Aximem will not be made to run on one on request. The one exception
is a pull request that adds Apple silicon with an MLX backend ([CONTRIBUTING.md](../CONTRIBUTING.md#hardware)).

The CUDA 13 runtime (`cuda-python`) and TensorRT (`tensorrt-cu13`, `tensorrt-cu13-bindings`,
`tensorrt-cu13-libs`) are locked in `uv.lock`. They come from the NVIDIA package index
(`https://pypi.nvidia.com`, declared in `pyproject.toml`), because on PyPI `tensorrt-cu13` and
`tensorrt-cu13-libs` are placeholders (source packages that fetch the real files from that index while they build);
only `tensorrt-cu13-bindings` is a real wheel there. `tensorrt-cu13-libs` is a download of about 3.8 GB.

`uv sync`, `uv tool install .` and uv's install from a Git URL read that index from `pyproject.toml`. A built wheel cannot carry it: its metadata names the three packages with their pins and no index, so a wheel installed with pip or `uv tool install` needs `--extra-index-url https://pypi.nvidia.com`, which resolves all three to NVIDIA's files (the README lists the commands in [Installing the package](../README.md#installing-the-package)). Without the flag the installer takes the two PyPI placeholders (`tensorrt-cu13`, `tensorrt-cu13-libs`), which build by fetching the NVIDIA files, so the install needs `pypi.nvidia.com` to be reachable.

Only the driver belongs to the host. A driver older than R580 fails at start with the cause
`driver`; no visible GPU (including `CUDA_VISIBLE_DEVICES=-1`) fails with `no-gpu`.

### TensorRT version pin and bump policy

TensorRT is pinned to one exact 11.x release (`11.4.0.106` at the time of writing) in
`pyproject.toml`, and the three packages move together. The TensorRT version is part of the
engine fingerprint, so a bump rebuilds the cached engines once on the next start.

To bump: change the three pins, run `uv lock`, then run the whole test suite on a GPU host. The
golden tests in `tests/integration/test_tensorrt_embedder.py` (embedding vectors) and
`tests/integration/test_tensorrt_reranker.py` (rerank scores) compare the outputs with values
recorded from the fp32 models on the CPU, so a numerical change in a new release fails visibly
instead of shipping. The `model-matrix` gate does the same for every supported model (a change of `uv.lock` runs it, in a push and in a release).
Move to a new minor release only after that passes; never loosen the tolerances to make a bump pass.

## Supported models

`EMBEDDING_MODEL` and `RERANKING_MODEL` name a Hugging Face repository that holds an ONNX export. The models below are
the supported ones: `SUPPORTED_MODELS` (`app/repositories/embeddings/supported_models.py`) lists each of them with what
its own files do not say, their files are pinned (see [Model files](#model-files-and-offline-hosts)), and the
`model-matrix` gate holds each of them to its CPU fp32 reference on every push and every release that touches the models
([quality gates](quality-gates.md#the-model-matrix-gate)). A repository that is not on the list still loads, with a
warning at every start, and nothing proves that it works (see [Models that are not listed](#models-that-are-not-listed)).

The tables are written by `uv run python -m scripts.gen_model_table` from the fixtures of the matrix
(`tests/fixtures/models`), never by hand: the script refuses to print while a model of `SUPPORTED_MODELS` has no
fixture, so this page claims no model that the gate does not run.

### Embedders

| Model | Dimensions | Window | Pooling | Query prefix | Document prefix | Size limit | Licence | GPU memory |
|---|---|---|---|---|---|---|---|---|
| `BAAI/bge-small-en-v1.5` (default) | 384 | 512 | CLS | none | none | 510 | MIT | 370 MiB |
| `BAAI/bge-base-en-v1.5` | 768 | 512 | CLS | none | none | 510 | MIT | 702 MiB |
| `BAAI/bge-large-en-v1.5` | 1024 | 512 | CLS | none | none | 510 | MIT | 1.6 GiB |
| `BAAI/bge-m3` | 1024 | 512 | CLS | none | none | 510 | MIT | 2.5 GiB |
| `Snowflake/snowflake-arctic-embed-m-v1.5` | 768 (768, 256 by truncation) | 512 | CLS | `Represent this sentence for searching relevant passages: ` | none | 510 | Apache-2.0 | 700 MiB |
| `Xenova/bge-small-en-v1.5` | 384 | 512 | CLS | none | none | 510 | MIT | 370 MiB |
| `intfloat/e5-base-v2` | 768 | 512 | MEAN | `query: ` | `passage: ` | 508 | MIT | 702 MiB |
| `intfloat/e5-large-v2` | 1024 | 512 | MEAN | `query: ` | `passage: ` | 508 | MIT | 1.6 GiB |
| `intfloat/e5-small-v2` | 384 | 512 | MEAN | `query: ` | `passage: ` | 508 | MIT | 370 MiB |
| `intfloat/multilingual-e5-base` | 768 | 512 | MEAN | `query: ` | `passage: ` | 508 | MIT | 1.4 GiB |
| `intfloat/multilingual-e5-large` | 1024 | 512 | MEAN | `query: ` | `passage: ` | 508 | MIT | 2.5 GiB |
| `intfloat/multilingual-e5-small` | 384 | 512 | MEAN | `query: ` | `passage: ` | 508 | MIT | 724 MiB |
| `mixedbread-ai/mxbai-embed-large-v1` | 1024 (1024, 512 by truncation) | 512 | CLS | `Represent this sentence for searching relevant passages: ` | none | 510 | Apache-2.0 | 1.6 GiB |
| `nomic-ai/nomic-embed-text-v1.5` | 768 (768, 512, 256, 128, 64 by truncation) | 512 | MEAN | `search_query: ` | `search_document: ` | 506 | Apache-2.0 | 854 MiB |
| `sentence-transformers/all-MiniLM-L6-v2` | 384 | 256 | MEAN | none | none | 254 | Apache-2.0 | 178 MiB |
| `sentence-transformers/all-mpnet-base-v2` | 768 | 384 | MEAN | none | none | 382 | Apache-2.0 | 758 MiB |

### Rerankers

| Model | Window | Scores | Size limit | Licence | GPU memory |
|---|---|---|---|---|---|
| `Xenova/ms-marco-MiniLM-L-12-v2` (default) | 512 | one logit | 445 | Apache-2.0 | 706 MiB |
| `Alibaba-NLP/gte-reranker-modernbert-base` | 512 | one logit | 445 | Apache-2.0 | 1.2 GiB |
| `BAAI/bge-reranker-base` | 512 | one logit | 444 | MIT | 1.8 GiB |
| `BAAI/bge-reranker-large` | 512 | one logit | 444 | MIT | 3.0 GiB |
| `BAAI/bge-reranker-v2-m3` | 512 | one logit | 444 | Apache-2.0 | 3.1 GiB |
| `cross-encoder/ms-marco-MiniLM-L-12-v2` | 512 | one logit | 445 | Apache-2.0 | 728 MiB |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | 512 | one logit | 445 | Apache-2.0 | 696 MiB |
| `mixedbread-ai/mxbai-rerank-base-v1` | 512 | one logit | 445 | Apache-2.0 | 2.6 GiB |

GPU memory is what the engine of the model holds at the default largest batch (8 texts for an embedder, 20 pairs for a reranker), measured by the model matrix, without the CUDA context that the engines share.

How to read the tables:

- **Window** is the number of tokens the server reads of a text with the default `MODEL_WINDOW_CAP=512`. Two models can
  read more: `nomic-ai/nomic-embed-text-v1.5` (2048) and `BAAI/bge-m3` (8192); `MODEL_WINDOW_CAP` raises what is read of them
  (see [Window](#window)). `all-MiniLM-L6-v2` (256) and `all-mpnet-base-v2` (384) have a shorter window than the cap and
  keep it. A reranker always reads 512 tokens, whatever its model could read, and `MODEL_WINDOW_CAP` does not apply to it.
- **Size limit** is the most tokens a memory may have for this model alone: for an embedder its window less the special
  tokens around a text and less the tokens of its document prefix, for a reranker its window less the reserved query
  (`MEMORY_QUERY_RESERVED_TOKENS`, 64) and less the special tokens of a pair. The number that clients are told is the
  smaller of the embedder's and the reranker's; see [The size of a memory](#the-size-of-a-memory).
- **Dimensions** is the width of the vector. A model that can be cut (Matryoshka) lists the narrower widths it may be cut
  to: set `EMBEDDING_DIMENSIONS` to one of them (see [Matryoshka widths](#matryoshka-widths)).
- **Pooling** is how the token vectors become one vector: `CLS` (the vector of the first token, as the bge models define
  it) or `MEAN` (the mean over all the tokens).
- **Query prefix** and **Document prefix** are the text the server writes before a search query and before a stored text
  (`none`: nothing). You never write them into a memory or a query yourself.
- **Scores** of a reranker: `one logit` is the score of the model as it is; a model with two logits (not relevant,
  relevant) is read in its second one (see [The reranker](#the-reranker)). No listed model has two logits today.
- **Licence** is the licence the model card declares, as the fixture of the model records it; see also
  [Licenses of the models and libraries](#licenses-of-the-models-and-libraries). `Xenova/bge-small-en-v1.5` and
  `BAAI/bge-small-en-v1.5` hold the same ONNX file.
- **GPU memory** is the engine of the model alone, at the default largest batches (see [GPU memory](#gpu-memory)).
  The embedder and the reranker run in one process on one CUDA context, so the pair needs about the sum of the two
  figures plus that context (0.22 GiB): 370 MiB + 706 MiB + 0.22 GiB is about the 1.26 GiB of the default pair.

### Choosing a model

Changing the reranker is a restart. Changing the embedder is a restart and a re-embedding of every stored memory
([embedding migration](embedding_migration.md)), because the vectors of another model, another pooling or another prefix
are not comparable with the stored ones: the server refuses to start on a collection that another embedder filled (see
[Changing the model, the pooling or a prefix](embedding_migration.md#changing-the-model-the-pooling-or-a-prefix)).

| You want | Choose | Settings to change |
|---|---|---|
| The default: English text, the least GPU memory | `BAAI/bge-small-en-v1.5` | none |
| A larger model with the same behaviour as the default (CLS pooling, no prefix) | `BAAI/bge-base-en-v1.5`, `BAAI/bge-large-en-v1.5` | `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS` (768, 1024) |
| Text in other languages | `intfloat/multilingual-e5-small`, `-base`, `-large`, or `BAAI/bge-m3` | `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS`; the e5 models write their prefixes by themselves |
| An embedder that reads more than 512 tokens of a text | `nomic-ai/nomic-embed-text-v1.5` (2048) or `BAAI/bge-m3` (8192) | `MODEL_WINDOW_CAP` up to the window of the model |
| A smaller vector (less storage) | `nomic-ai/nomic-embed-text-v1.5`, `mixedbread-ai/mxbai-embed-large-v1`, `Snowflake/snowflake-arctic-embed-m-v1.5` | `EMBEDDING_DIMENSIONS` to one of the widths of the table |
| Another reranker (a larger one, or `BAAI/bge-reranker-v2-m3` for other languages) | `BAAI/bge-reranker-base`, `-large`, `-v2-m3`, `mixedbread-ai/mxbai-rerank-base-v1`, `Alibaba-NLP/gte-reranker-modernbert-base` | `RERANKING_MODEL` |

A reranker reads 512 tokens whatever the embedder reads, and the size of a memory is limited by every model that reads it:
the number that clients are told is the smaller of the embedder's and the reranker's limit (see
[The size of a memory](#the-size-of-a-memory)).

The table does not rank the models by quality: pick by what the model is for, and by what its GPU memory leaves for the
other process on the card. Leave the settings that describe a listed model alone (`EMBEDDING_POOLING`, the two prefixes):
the profile comes from the model's own files and the table, and a setting that is set wins over them, so a wrong value
gives vectors that are valid and poor.

### What the server reads from a model

The profile of an embedder is resolved at start, one field at a time: the setting wins, then the model's own files, then
the line of the model in `SUPPORTED_MODELS`. The files are the small configuration files that sit next to the model
(`METADATA_FILES`: `config.json`, `tokenizer_config.json`, `modules.json`, `1_Pooling/config.json`,
`config_sentence_transformers.json`, `sentence_bert_config.json`), which are fetched from the model's own repository
(see [Model files](#model-files-and-offline-hosts)).

| Field | Setting | The model's files | `SUPPORTED_MODELS` |
|---|---|---|---|
| Pooling (`cls` or `mean`) | `EMBEDDING_POOLING` | `1_Pooling/config.json` | its pooling |
| Normalised vector | none | `modules.json` (a `Normalize` step) | its normalisation |
| Query and document prefix | `EMBEDDING_QUERY_PREFIX`, `EMBEDDING_DOCUMENT_PREFIX` | `prompts` of `config_sentence_transformers.json` (`query`; `document` or `passage`) | its prefixes |
| Window | `MODEL_WINDOW_CAP` (a ceiling) | the lowest of `max_position_embeddings` of `config.json` (less 2 for the roberta, xlm-roberta, mpnet and camembert families, whose first two positions are never a token), `model_max_length` of `tokenizer_config.json` and `max_seq_length` of `sentence_bert_config.json` | its window |
| Width and the widths it can be cut to | `EMBEDDING_DIMENSIONS` | none: the engine says its width | the widths of a Matryoshka model |
| Inputs of the graph | none | none: the engine says them | none |

The start-up log says what was resolved and from where, once, after the engine is ready:
`embedder profile of intfloat/e5-small-v2: pooling mean, normalised, query prefix 'query: ', document prefix 'passage: ',
inputs input_ids, attention_mask, token_type_ids, window 512 tokens, native width 384, cut to none (pooling from
1_Pooling/config.json; normalize from modules.json; ...; native width from the engine); vectors of 384`.

#### Prefixes

A prefix is written verbatim before the text (no trimming: `passage: ` ends in a space that is part of it).
A setting replaces the prefix of the model, it is not added to it. A blank setting means the model's own prefix, so a model
that has one cannot be run without it by leaving the setting blank. A search embeds its query with the query prefix and a save embeds the text with the document prefix. The
two settings apply to every embeddings provider (TensorRT, OpenAI, Azure, Ollama, Google, the gateway); a remote provider has
no profile of its own, so a blank setting writes nothing there.

#### Window

The window of a model is the lowest of the limits its files give; `MODEL_WINDOW_CAP` (default 512) caps it, so a
model that can read 8192 tokens reads 512 until the cap is raised. The engine reserves GPU memory for the longest text it
is built for, so raising the cap raises the GPU memory above the figure of the table, and builds a new engine once.
The cap does not apply to a reranker.

#### Matryoshka widths

A model whose line lists narrower widths (nomic, mxbai, arctic) can be cut: with `EMBEDDING_DIMENSIONS`
below its width, the vector is cut to that width and scaled to length 1 again (nomic first applies the layer normalisation
that its card asks for). Any width that is neither the model's width nor one of the listed ones refuses the start with the
cause `dimensions` and names the widths the model can give.

#### Models whose graph has several outputs

A model whose graph has several outputs (`Snowflake/snowflake-arctic-embed-m-v1.5`, `BAAI/bge-m3`) puts out a pooled
sentence vector beside the hidden state of each token. The embedder reads the output called `last_hidden_state`, else the one
called `token_embeddings`, and pools it itself, the way the profile says; a model with one output is read as it is, and a
model with several, none of them with those names, is refused.

### Models that are not listed

A repository that is not in the table is fetched at its revision `main`, which can change, and the start-up log warns at
every start: `EMBEDDING_MODEL=<repository> is not in the supported list, untested: it is fetched at revision main, which can
change, and nothing proves that it works.` Its profile can come from its own files and the settings only. A model whose
files and settings leave its pooling, its normalisation or its window unsaid is refused (cause `model-unsupported`, see
[Startup refusal causes](#startup-refusal-causes)): the server does not guess them. A mirror of a model (a `Xenova/...`
repository) usually has none of the sentence-transformers files, so a mirror that is not on the list is refused for that
reason.
The record of the memory collection does not see what only the files of such a model say (see
[embedding migration](embedding_migration.md#changing-the-model-the-pooling-or-a-prefix)): set the pooling and the prefixes
by their settings. To bring a model onto the list, see [Adding a model](quality-gates.md#adding-a-model).

## The embedder

`EMBEDDING_PROVIDER=TensorRT` is the default. A text becomes one vector the way the profile of the model says (see
[Supported models](#supported-models)); for the default model that is the way the bge models define it:

1. The text is written after the prefix of its side: a search query after the query prefix, a stored text after the
   document prefix (both empty for the bge models).
2. The tokenizer (`tokenizer.json` of the model, run by the `tokenizers` library) adds the special tokens (`[CLS]` and
   `[SEP]` for a BERT model) and truncates to the window of the model (512 tokens for the bge models; see `MODEL_WINDOW_CAP`).
   Text beyond the window is cut off, not rejected by the engine; the server never lets a memory get that far (see "The
   size of a memory" below).
3. A batch is padded to its longest text (never to fewer than 2 tokens), and the padding is masked.
4. The pooling turns the hidden states of the tokens into one vector, in float64: the hidden state at `[CLS]` (CLS
   pooling, the bge models) or the mean of the hidden states of all the tokens over the attention mask (mean pooling, e5,
   nomic and the sentence-transformers models). The engine inputs are the ones the graph declares (`input_ids`,
   `attention_mask` and, when the model has it, `token_type_ids`).
5. A width narrower than the model's, for a model that can be cut (Matryoshka), cuts the vector.
6. The vector is scaled to length 1 (L2 normalisation) when the model's own pipeline does so (`modules.json`: every listed
   embedder does except `mixedbread-ai/mxbai-embed-large-v1` and `nomic-ai/nomic-embed-text-v1.5`, whose vector at its full
   width is the one the model gives), and always after a cut. The memory collection compares vectors by cosine, so a vector
   that is not of unit length ranks as it should.

The engine is built for batches of 1 to `EMBEDDING_MAX_BATCH` texts (default 8) and sequences of 2
to the window of the model (512 tokens unless the model's window is shorter, or `MODEL_WINDOW_CAP` is raised; optimum 16 by
128, or the largest batch when that is smaller). `generate_embeddings`
embeds a list in chunks of at most `EMBEDDING_MAX_BATCH` texts, so a re-embedding batch of any size
works; empty or non-string texts are refused with an error that names the position. A search or a
save embeds one text per call, so only `aximem-admin import` and `aximem-admin re-embed` feel the batch size (see
[Choosing the batch sizes](#choosing-the-batch-sizes)).
There is one execution context, so calls run one at a time on one worker thread and never block the
event loop. Every TensorRT call is checked, and a vector with a non-finite value is an error, not a
stored memory.

The model is `EMBEDDING_MODEL` (default `BAAI/bge-small-en-v1.5`). The ONNX file and the tokenizer
are fetched once into `EMBEDDING_MODEL_DIR` at a pinned revision, with the small files that say how the model is used
(see [Model files](#model-files-and-offline-hosts)). For the default model the Hugging Face
repositories `BAAI/bge-small-en-v1.5` and `Xenova/bge-small-en-v1.5` hold byte-identical
`onnx/model.onnx` (SHA-256 `828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35`) and
`tokenizer.json` files, and both revisions are pinned. Any other embedder of the [supported models](#supported-models)
is chosen the same way, with the `EMBEDDING_DIMENSIONS` of its width; a repository that is not on the list can be named
too and is refused unless its own files say how to use it (see [Models that are not listed](#models-that-are-not-listed)).

`EMBEDDING_DIMENSIONS` (default `384`) is checked at start: the warm-up runs the engine once, reads the width of the
model from it and compares it with the setting; a Matryoshka model also accepts the narrower widths of its line (see
[Matryoshka widths](#matryoshka-widths)). A mismatch refuses to start with the cause `dimensions`
and releases the engine again. Memories that are already stored need `aximem-admin re-embed` after a
model, width, pooling or prefix change ([embedding migration](embedding_migration.md)).

### The size of a memory

Each model reads at most as many tokens as its own window (512 for the models the server ships with; the profile of
the model says it) and drops the rest. Technical notes run at about 3 characters
per token, so the character limits alone do not keep a memory inside the window. `create_memory` and `update_memory`
therefore count the memory with the tokenizer of each model the server holds the tokenizer of (the local TensorRT models
through `count_tokens`, a copy of the model's tokenizer that does not truncate, and a remote model whose tokenizer is
named, see below) and refuse one that is too long. Each model checks the text it really reads, against what it leaves:

| Model | Counts | Limit |
|---|---|---|
| Embedder | The embedding text (`build_embedding_text`: title, content, context, keywords and tags) | Its window, minus the special tokens around a single text (`[CLS]` text `[SEP]`: 2 for a BERT model), minus the tokens of its **document prefix** (`passage: ` for e5, `search_document: ` for nomic; none for bge), which sit in the window too |
| Reranker | The labelled memory text (`build_memory_text`: the same fields with a label before each, about 11 to 20 tokens more), with its own tokenizer | Its window, minus the tokens reserved for its query (`MEMORY_QUERY_RESERVED_TOKENS`, 64 by default), minus the special tokens of its own pair: 3 for a BERT reranker (`[CLS]` query `[SEP]` memory `[SEP]`), 4 for an XLM-RoBERTa one (`<s>` query `</s></s>` memory `</s>`); the tokenizer says. A reranker has no prefix: only an embedder writes one |

A longer window gives a longer limit and a shorter one a shorter limit. With the models of the table of
supported models (`supported_models.py`), which read their windows from their files (the cap `MODEL_WINDOW_CAP` applies to
the local embedder):

| Embedder | Window | Special tokens | Document prefix | Limit |
|---|---|---|---|---|
| `BAAI/bge-small-en-v1.5` (the default) | 512 | 2 | none | **510** |
| `intfloat/e5-small-v2` | 512 | 2 | `passage: ` (2 tokens) | **508** |
| `nomic-ai/nomic-embed-text-v1.5` with the default `MODEL_WINDOW_CAP=512` | 512 | 2 | `search_document: ` (4 tokens) | **506** |
| `nomic-ai/nomic-embed-text-v1.5` with `MODEL_WINDOW_CAP=2048` | 2048 | 2 | `search_document: ` (4 tokens) | **2042** |
| `sentence-transformers/all-mpnet-base-v2` | 384 | 2 | none | **382** |
| `sentence-transformers/all-MiniLM-L6-v2` | 256 | 2 | none | **254** |
| `BAAI/bge-m3` with `MODEL_WINDOW_CAP=8192` | 8192 | 2 | none | **8190** |

| Reranker | Window | Special tokens of a pair | Limit with the default reserve of 64 |
|---|---|---|---|
| `Xenova/ms-marco-MiniLM-L-12-v2` (the default) | 512 | 3 | **445** |
| `BAAI/bge-reranker-base` | 512 | 4 | **444** |
| `Alibaba-NLP/gte-reranker-modernbert-base` | 512 | 3 | **445** |
| `BAAI/bge-reranker-v2-m3` | 512 | 4 | **444** |

(Two of these rerankers could read 8192 tokens, but a local reranker always reads 512, whatever its model card says: its engine
is built for 512 tokens and `MODEL_WINDOW_CAP` does not apply to it, so they report window 512.) The number of tokens of a
prefix is the one the tokenizer of the model counts for it without the space that ends it, which a tokenizer joins to the
first word of the text: the numbers above are those of the real tokenizers, and a test holds them.

The server finds out which tokenizers it holds once its models have loaded and computes the limit from them. The number
that clients are told (in the MCP server instructions and in the descriptions of `create_memory` and `update_memory`,
which are built at that moment too) is the one the server enforces: the **smaller** of the limits it holds, since that
model leaves the least room (the reranker's with the default models, the embedder's when its window is the shorter one, as
for MiniLM-L6); when a model's tokenizer is not held, only the other one counts; and when none is held, no number at all,
because then only the character limits apply.

| Setup | Limit that is told and enforced | Counted with |
|---|---|---|
| Default models (bge-small embedder, MiniLM reranker) | **445 tokens** (512 - 64 - 3) | the reranker's tokenizer |
| `RERANKING_MODEL=BAAI/bge-reranker-base` (XLM-RoBERTa) | **444 tokens** (512 - 64 - 4) | the reranker's tokenizer |
| `EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2` with the default reranker | **254 tokens** (256 - 2) | the embedder's tokenizer |
| Reranking off, or a remote reranker with no tokenizer named, with the local bge embedder | **510 tokens** (512 - 2) | the embedder's tokenizer |
| Remote embedder and remote reranker, no tokenizer named for either | No token limit: only the character limits apply | none |

### Remote models: `EMBEDDING_TOKENIZER` and `RERANKING_TOKENIZER`

A remote embedder (OpenAI, Azure OpenAI, Google, Ollama, the gateway) and the HTTP reranker tokenize on their own side, so
the server counts a memory for them only with a tokenizer of its own. It holds one in two ways:

- **tiktoken, for the OpenAI models.** With `EMBEDDING_PROVIDER=OpenAI` or `Azure`, a blank `EMBEDDING_TOKENIZER` asks
  tiktoken for the encoding of `EMBEDDING_MODEL` (for Azure, then of the deployment name `AZURE_DEPLOYMENT`):
  `text-embedding-3-small`, `text-embedding-3-large` and `text-embedding-ada-002` use `cl100k_base` and read **8191
  tokens**, so the limit is 8191 and no special token is added. tiktoken fetches the data of an encoding on first use:
  `cl100k_base` is the one the token counter loads already (`TIKTOKEN_CACHE_DIR` holds it on a host without a network, see
  [the pre-load](#model-files-and-offline-hosts)), any other encoding is loaded at start-up within
  `TIKTOKEN_LOAD_TIMEOUT_SECONDS` and refuses the start with one line when it cannot.
- **A `tokenizer.json`, for any other model.** `EMBEDDING_TOKENIZER` (every remote embedder) or `RERANKING_TOKENIZER` (the HTTP
  reranker) names a tiktoken encoding (`cl100k_base`) or the path of the model's `tokenizer.json`, which you download from
  the model's Hugging Face page (the server fetches nothing for this). The special tokens come from the file (a BERT
  tokenizer adds 2 around a text and 3 around a pair). The window is `EMBEDDING_WINDOW` or `RERANKING_WINDOW`: 8191 when the
  tokenizer is a tiktoken encoding of an embedder, else **512** when the setting is blank, so set it for a model that reads
  more or fewer tokens (the model card or the server's context setting says how many).

The limit is then the same arithmetic as for a local model: the window, less the special tokens and the prefix
(`EMBEDDING_DOCUMENT_PREFIX`, which the remote adapters write too) for an embedder; the window, less the reserved query and
the special tokens of a pair for the reranker. A query to a counted remote embedder is counted too, so `query_cut` works
for it (`embedder_read`). A file that is not there or cannot be parsed refuses the start with one line naming the setting.

With **no tokenizer** for a provider (the default for Ollama, Google, the gateway and the HTTP reranker, and for an
OpenAI-compatible server whose model name tiktoken does not know) the behaviour is the one before: no token limit for that
model, only the character limits, and the start-up line names the model: `memory size limit: no token limit, only the
character limits apply (the embedder is remote and has no tokenizer set: set EMBEDDING_TOKENIZER to count its tokens)`.

The start-up log says which of these a machine is in, in one line, once the models have loaded: for example
`memory size limit: 445 tokens, counted with the reranker's tokenizer`, or `memory size limit: no token limit, only the
character limits apply`. Check that line on each machine: it confirms the number that its clients are told. A different
model, window, prefix, `MEMORY_QUERY_RESERVED_TOKENS` or reranker changes the number, and the line follows it.

A memory is refused when the text of any counted model has more tokens than that model's limit, and the refusal names the
model whose tokenizer counted, the count and the limit (`MemoryTooLongError`): "This memory is 446 tokens counted with
the reranker's tokenizer, the limit is 445: ... Split it into linked memories". When more than one view is over, the view
that goes furthest over its limit is reported. Nothing is embedded or stored. An edit that leaves the text alone is not
refused, so a memory stored before the limit existed can still be edited. A setup whose window leaves no room for one
token of a memory (a prefix as long as the window, a reserve too large for the window) is refused at start with one line
that says so.

With the default models the embedder's own limit (510) never decides: its tokenizer is the reranker's, and the labelled
text the reranker reads has every token of the embedding text and the labels besides, so it is never shorter, and the
reranker's 445 is reached first. Every memory is therefore accepted or refused exactly as before the embedder had a limit
of its own, with the same count and limit in the refusal (a test sweeps memories of several shapes across both limits to
prove it). The embedder's limit matters when the reranker's tokenizer counts fewer tokens than the embedder's for the same
text (an XLM-RoBERTa reranker on Chinese text), when there is no reranker view, or when the embedder's window is the
shorter one.

This rule is about the two ML models. The tokenizer has no weights and runs no inference, so counting tokens does not
bring a CPU model path back.

## The reranker

`RERANKING_PROVIDER=TensorRT` runs the cross-encoder `RERANKING_MODEL` the same way: the
tokenizer encodes the query and the document as a pair, a batch is padded to its longest pair, the
engine returns the logits of each pair, and one of them is the score (see "The score" below). The engine is built for batches of
1 to `RERANKING_MAX_BATCH` pairs, which follows `DENSE_SEARCH_CANDIDATES` (default 20) unless it is
set, so a search is scored in one engine call; more pairs than that are scored in chunks.
`RERANKING_WORKERS` sets how many execution contexts (and worker threads) serve concurrent
searches.

The reranker can be a cross-encoder of any tokenizer family, not only a BERT one. What the adapter takes from the model
instead of assuming it:

- the **pad token**: the `padding` setting of `tokenizer.json` when it has one, else the first of `[PAD]` (BERT,
  WordPiece) and `<pad>` (RoBERTa, XLM-RoBERTa, SentencePiece) that the tokenizer knows; a tokenizer with none is refused
  with the cause `model-unavailable`;
- the **special tokens of a pair** (`Tokenizer.num_special_tokens_to_add`): 3 for BERT, 4 for XLM-RoBERTa, used in the size
  limit of a memory (see "The size of a memory");
- the **inputs**: the engine is fed `input_ids`, `attention_mask` and `token_type_ids` only when the model declares them
  (`BAAI/bge-reranker-base` takes the first two);
- the **score**: the logit that the layout of the output names (see "The score" below).

`BAAI/bge-reranker-base` (XLM-RoBERTa) is tested on the GPU: it starts, scores a relevant pair far above an irrelevant one
(see `tests/integration/test_tensorrt_reranker_xlmr.py`), and a memory that the embedder reads whole but its tokenizer counts
too long is refused with its own count. Its engine is built once in about 15 seconds on an RTX PRO 4000 Blackwell and the
embedder and this reranker together hold 2.34 GiB of GPU memory in a server process with the default largest batches (the
weights are 1.1 GiB in fp32; the default pair holds 1.26 GiB), so budget for that when you choose it (see
[GPU memory](#gpu-memory)).

A pair that does not fit in 512 tokens is shortened on the query side only (the tokenizer's `only_first`
truncation): the query is cut at its end, and the memory is read whole. The query keeps at least the room reserved by
`MEMORY_QUERY_RESERVED_TOKENS` (64 tokens) beside a memory at the limit, and more beside a shorter memory. A memory of
more than 508 tokens (more than 507 with a four-token pair), which only exists when it was stored before the size limit (or with
another embedder), leaves no room for even one query token; such a pair is cut the way it always was, the longer side first, so a search never fails on it.

### The score

The layout of the output is read at start, from what the engine gives for one pair: **one logit** (shape `(1, 1)`) is the
score as it is, the layout of every reranker of the table; **two logits** (shape `(1, 2)`: not relevant, relevant) are
scored by the second one, the relevant class, and the start-up log says so (`<model> gives two logits a pair, not relevant
and relevant (read from its engine): the score is the second one`). Any other shape refuses the start with the cause
`model-unavailable`, naming the shape, because such a model is not a cross-encoder with a classification head. A model whose
line in `SUPPORTED_MODELS` declares another layout than its engine gives is refused as well: a score read from the wrong
column would not fail, it would put the results in the wrong order.

The score is on the scale of its model (a logit for the local cross-encoders, whatever the service reports for a remote
one), so the scores of two models are not comparable and only the order is a contract: `rerank_score` has no bounds, and
nothing in the server compares it with a number of its own. The reranker reads 512 tokens whatever its model could read
(`MODEL_WINDOW_CAP` does not apply to it).

## Precision

The engines are built in strict fp32. fp16 and bf16 are not supported at all.

`EMBEDDING_TF32=true` and `RERANKING_TF32=true` let the build of the respective engine use TF32
tensor-core math. TF32 keeps the 8-bit exponent of fp32 but computes the multiplications with a
10-bit mantissa (fp32 has 23). It is faster on recent NVIDIA GPUs and no longer bit-exact fp32, so
both are off by default and the TensorRT TF32 builder flag is cleared explicitly when it is off
(TensorRT enables it by default otherwise). Turning `EMBEDDING_TF32` on changes the stored vector
space slightly; run `aximem-admin --re-embed` after changing it.

On the reference host (RTX PRO 4000 Blackwell) the strict fp32 embedder differs from the CPU fp32
vectors of the same model by about 2e-7 per component, and the strict fp32 reranker differs from the
CPU fp32 scores by at most 1e-5.

## Engine cache

On the first start the ONNX model is converted into a TensorRT engine for the installed GPU. That
takes about 6 to 9 seconds per model on the reference host, and loading a cached engine takes well
under a second. Engines live in `EMBEDDING_ENGINE_CACHE_DIR` and `RERANKING_ENGINE_CACHE_DIR` (the
same default directory, `models/tensorrt` in the user data directory), one directory per
fingerprint. The fingerprint is made of:

- the SHA-256 of the model file, and of its external data file when the weights are in a second file
- the TensorRT version
- the GPU name and its compute capability
- the major version of the NVIDIA driver
- the TF32 setting of the model
- the optimization profile (batch 1 to the largest batch, `EMBEDDING_MAX_BATCH` or `RERANKING_MAX_BATCH`, sequence length 2 to
  the window of the model: 512 unless a model has a shorter one or `MODEL_WINDOW_CAP` is raised)

The pooling, the prefixes and `EMBEDDING_DIMENSIONS` are not part of the fingerprint: they are applied to the output of the
engine, so changing them reuses the engine (they are part of the record of the memory collection, see
[embedding migration](embedding_migration.md#changing-the-model-the-pooling-or-a-prefix)).

Any change rebuilds the engine at the next start. The startup log names the cause, for example
`Building the TensorRT engine (fingerprint changed: tensorrt (11.3.0.1 -> 11.4.0.106))`,
and, once the new engine exists, lists the removed directories of other fingerprints of that model
(`Pruned stale TensorRT engine directories: ...`). An entry that has lost its plan or
its fingerprint file is damaged: it is discarded with a warning and rebuilt. A plan that TensorRT refuses is not taken
for a damaged file, because a GPU too full to hold the engine (or a driver that does not suit it) refuses an intact plan
alike. The start then builds a plan from the same model, and only when that one loads here is the refused entry replaced.
When TensorRT refuses the new plan too, the cached entry is kept, nothing new is stored, and the start fails with
`engine-unusable` and the TensorRT message: free GPU memory or fix the driver, then start again. A plan or fingerprint
file that cannot be read (permissions, I/O error) is not judged: the start fails with `engine-unusable` naming the
cache directory and the entry is left as it is. Concurrent starts of several server processes serialize on
a lock file in the cache directory, so an engine is built once.

Every start logs one line per model with the warm-up result:

```
TensorRT 11.4.0.106 embedder ready in 0.42s: engine cache hit; NVIDIA RTX PRO 4000 Blackwell (24 GiB), compute capability 12.0, driver 615.71.09; strict fp32; 1 worker(s); batches of up to 8; /.../models/tensorrt/3f9a...
TensorRT 11.4.0.106 reranker ready in 0.31s: engine cache hit; NVIDIA RTX PRO 4000 Blackwell (24 GiB), compute capability 12.0, driver 615.71.09; strict fp32; 1 worker(s); batches of up to 20; /.../models/tensorrt/8c21...
```

The warm-up embeds one text (and scores one query and document pair), so a server that reports
ready has already run both engines on the GPU.

## GPU memory

The largest batch of each engine is a setting: `EMBEDDING_MAX_BATCH` (default 8) and `RERANKING_MAX_BATCH`
(default: the value of `DENSE_SEARCH_CANDIDATES`, 20). An execution context reserves the activation memory of
the largest shape in the profile of its engine, so the largest batch is the main lever on GPU memory; the
sequence length stays at 512 tokens.

| Configuration | GPU memory |
|---|---|
| Embedder alone, in one server process (largest batch 8) | 0.58 GiB |
| Embedder and reranker (defaults: largest batches 8 and 20, `RERANKING_WORKERS=1`), one CUDA context | 1.26 GiB |
| Embedder and `BAAI/bge-reranker-base` (largest batches 8 and 20, `RERANKING_WORKERS=1`), one CUDA context | 2.34 GiB |
| Each further reranker worker (largest batch 20) | 0.56 GiB more |
| After the adapters are closed | 0.22 GiB (CUDA context) |
| Before the largest batch was a setting (both 64): embedder alone, the pair, each further reranker worker | 2.18 GiB, 4.09 GiB, 1.79 GiB more |

The embedder and the reranker share the CUDA context of the process (0.22 GiB), so the context is paid once. After
both are loaded the server logs the figures of the pair:

```
GPU memory with the embedder and reranker loaded: this process holds 1.26 GiB; the device has 1.47 of 24 GiB in use; one CUDA context (0x...) shared by the embedder and the reranker
```

If the two adapters ever report different CUDA contexts the server logs a warning instead. Every
server process loads its own engines, so size `RERANKING_WORKERS`, the largest batches and the number of processes
against the free memory of the GPU. The test suite checks this before it runs (see
[Contributors](contributors.md)).

### Choosing the batch sizes

The README has the short version ([Choosing the batch sizes](../README.md#choosing-the-batch-sizes)); this is the
whole matrix. Search and saving run one query plus the 20 candidates of a search, or one new memory, per call, so they
need a largest batch of 1 and 20. Only `aximem-admin import` and `aximem-admin re-embed` send larger lists (in chunks of the
largest batch), and a changed value builds a new engine once, in 6 to 8 seconds, because the profile is part of the
engine fingerprint (see [Engine cache](#engine-cache)).

Measured on 2026-12-06 on an NVIDIA RTX PRO 4000 Blackwell (24 GiB, compute capability 12.0), driver 620.70.10 (CUDA 13.5),
TensorRT 11.4.0.106, strict fp32, one execution context per engine. The GPU memory is what the process holds with only that
engine loaded (NVML, the 0.22 GiB CUDA context included), each configuration in a process of its own, read after the timed
runs. Another process used the card in short bursts, so a time is the fastest of the runs on a card that was nearly idle (under 25 % utilisation) when the run
began (two runs of the embedder, three of the reranker), not an average.

| Embedder largest batch | GPU memory | Time to embed 1,000 memories (about 360 tokens each) | One text per call |
|---|---|---|---|
| 1 | 0.38 GiB | 2.76 s | 2.7 ms |
| 8 (default) | 0.58 GiB | 2.30 s | 3.2 ms |
| 16 | 0.81 GiB | 2.46 s | 3.0 ms |
| 32 | 1.26 GiB | 2.71 s | 2.9 ms |
| 64 (before this change) | 2.18 GiB | 2.92 s | 3.0 ms |

| Reranker largest batch | GPU memory | One search, 20 candidates (about 380 tokens a pair) |
|---|---|---|
| 10 | 0.63 GiB | 48.3 ms (2 passes) |
| 20 (default) | 0.91 GiB | 54.6 ms |
| 32 | 1.24 GiB | 53.6 ms |
| 64 (before this change) | 2.13 GiB | 54.5 ms |

| Embedder and reranker in one process | Largest batches | Reranker workers | GPU memory |
|---|---|---|---|
| Defaults | 8 and 20 | 1 | 1.26 GiB |
| Defaults | 8 and 20 | 2 | 1.82 GiB |
| Before this change | 64 and 64 | 1 | 4.09 GiB |
| Before this change | 64 and 64 | 2 | 5.88 GiB |

How to read them:

- Memory grows with the batch and not with the time: from 8 to 64 the embedder holds 3.8 times the memory and embeds
  1,000 memories 27 % slower, and a batch of 1 costs 20 % more time than 8 for 1,000 memories. Calls of one text take about
  3 ms at every size.
- The reranker takes 55 ms for a search of 20 candidates at 20, 32 and 64. At 10 the same search is two passes and took 48 ms,
  so a batch below the candidate count saved memory here and no time. A batch above the candidate count only costs memory.
- The texts are windows of the project's own documentation of about 360 tokens (the size of a memory), the query of the
  reranker is a sentence of 14 tokens, and the time includes the tokenizer and the copies to and from the GPU.
- Results do not depend on the batch: the vectors of engines with a largest batch of 1, 8, 16, 32 and 64 differ by at most
  2e-7 per component, and the rerank scores of 10, 20, 32 and 64 by at most 3e-6, in the same order
  (`tests/integration/test_tensorrt_batch_sizes.py` compares them within the tolerances of the golden tests).

## Model files and offline hosts

Both models run in the server process on the GPU, so a host needs the network only to fetch their
files once. Each model reads `onnx/model.onnx` and `tokenizer.json` from its own directory, and the files below when it
has them. The first start fetches them from Hugging Face (at a pinned revision for the supported models); every later
start, and every start on a host whose directory already holds the files, needs no network at all.

- **External data.** A model whose weights do not fit in the 2 GB of a protobuf file keeps them in `onnx/model.onnx_data`
  (`intfloat/multilingual-e5-large`, `BAAI/bge-m3`, `BAAI/bge-reranker-large` and `BAAI/bge-reranker-v2-m3`). The graph says
  so, and then that file is fetched and hashed too; it is the only file of weights that is accepted beside the graph, and a
  graph that names another path is refused with `model-unavailable`. The SHA-256 of the data file is part of the engine
  fingerprint.
- **Metadata.** The small files that say how a model is used (`config.json`, `tokenizer_config.json`, `modules.json`,
  `1_Pooling/config.json`, `config_sentence_transformers.json`, `sentence_bert_config.json`) are fetched from the repository
  of the model itself, in the start that has to download a model file and in no other, and only the ones the repository has.
  They are read, never executed, and a file over 1 MiB is removed with a warning. They are recorded in the manifest like the
  other files. A model directory fetched by an earlier version holds none of them and none is fetched later: a listed model
  then takes its profile from the table, and any other model is refused; delete the directory to fetch them.
- **Pins.** `PINNED_REVISIONS` and `PINNED_SHA256` (`tensorrt_model.py`) hold the Hugging Face revision of every supported
  model and the SHA-256 of each of its files (graph, tokenizer, data file, and the metadata files its repository has). A file
  that was fetched or copied by hand and does not match is refused with `model-unavailable`, whatever the manifest says, so
  every installation builds its engines from the same bytes.
- **Mirrors.** The ONNX export of some models is not in their own repository: `intfloat/e5-small-v2` is fetched from
  `Xenova/e5-small-v2` and `BAAI/bge-reranker-v2-m3` from `onnx-community/bge-reranker-v2-m3-ONNX` (`ONNX_SOURCES`). The
  model directory, the pins and the settings use the id you type; the graph, the tokenizer and the weights come from the
  mirror and the metadata from the model's own repository, at a revision of its own.
- **Other repositories** are fetched at `main`, with a warning at every start that they are not in the supported list (see
  [Models that are not listed](#models-that-are-not-listed)).

| Setting | Default | Holds |
|---|---|---|
| `EMBEDDING_MODEL_DIR` | `models/embedder` in the platform user data directory (Linux: `~/.local/share/aximem/models/embedder`) | `BAAI--bge-small-en-v1.5/onnx/model.onnx`, `tokenizer.json`, the metadata files, `manifest.json` (and `onnx/model.onnx_data` for a model that has external data) |
| `RERANKING_MODEL_DIR` | `models/reranker` in the same place | `Xenova--ms-marco-MiniLM-L-12-v2/onnx/model.onnx`, `tokenizer.json`, the metadata files, `manifest.json` |
| `EMBEDDING_ENGINE_CACHE_DIR`, `RERANKING_ENGINE_CACHE_DIR` | `models/tensorrt` in the same place | TensorRT engines, rebuilt on the host in a few seconds |

The directory of a model is named after the repository id with `/` replaced by `--`. Files that are
already there are never downloaded. A `manifest.json` records the SHA-256 of every file on first
use, and a later start whose files no longer match refuses to run instead of building an engine
from changed bytes. Copy only the model directories: engines belong to one GPU and driver.

### Pre-seeding an offline host

What an offline host needs beyond the installed program (`uv sync` from a checkout, while the
network is available; `uv run --no-sync main.py` then contacts neither PyPI nor a build):

- the embedding model directory (`EMBEDDING_MODEL_DIR`)
- the reranking model directory (`RERANKING_MODEL_DIR`)
- the token-counting data of tiktoken (below)

On a connected host, after one successful `aximem-admin serve` start (which fetches both models;
`aximem-admin --re-embed --dry-run` starts only the embedder, so it leaves `reranker/` out):

```bash
cd ~/.local/share/aximem/models/
tar -czf aximem-models.tar.gz embedder/ reranker/
```

Transfer the archive (USB, network share, ...) and on the offline host:

```bash
mkdir -p ~/.local/share/aximem/models/
tar -xzf aximem-models.tar.gz -C ~/.local/share/aximem/models/
```

Then set `HF_HUB_OFFLINE=1` so that nothing tries the network. A file that is missing is reported
at start as `Error: the embedder cannot start: cannot fetch onnx/model.onnx of <repository> ... copy the file
to <path>` (or `the reranker`) naming the file to copy, instead of waiting for a connection that never comes:

```bash
HF_HUB_OFFLINE=1 AUTH_MODE=none uv run --no-sync main.py serve
```

The server refuses to start without `AUTH_MODE`; `AUTH_MODE=none` serves one local tenant on stdio
or a loopback bind. Set it in the environment or in the user settings file
(`~/.config/aximem/` on Linux).

To keep the models somewhere else, set the directories explicitly (changing a path does not move
existing files; copy them first):

```dotenv
EMBEDDING_MODEL_DIR=/opt/models/embedder
RERANKING_MODEL_DIR=/opt/models/reranker
EMBEDDING_ENGINE_CACHE_DIR=/opt/models/tensorrt
RERANKING_ENGINE_CACHE_DIR=/opt/models/tensorrt
```

Memory queries also use tiktoken's token-counting data, which has a separate cache
(`TIKTOKEN_CACHE_DIR`, read by tiktoken itself; `HF_HUB_OFFLINE` does not cover it). The server loads that data
before it reports ready, and refuses to start when it cannot (see below). Populate it while the network is
available and keep it on persistent storage, with the variable set to the same directory for the pre-load and
for the server. tiktoken reads the variable from the process environment only, and Aximem never copies a value
from a settings file (the dotenv file next to the checkout or the one in the user settings directory) into the
environment, so a line there has no effect: set it in the shell that starts the server, the `Environment=` line
of its service unit or the `-e` option of its container.

```bash
TIKTOKEN_CACHE_DIR=/opt/models/tiktoken \
  uv run python -c 'from app.utils.token_counter import TokenCounter; TokenCounter()'

TIKTOKEN_CACHE_DIR=/opt/models/tiktoken HF_HUB_OFFLINE=1 AUTH_MODE=none uv run --no-sync main.py serve
```

A host whose `TIKTOKEN_CACHE_DIR` holds the data starts with no network: the encoding is read from disk and no
connection is opened. A host that does not have the data has to download it, and tiktoken's download has no timeout
of its own, so on a host whose outbound traffic is dropped rather than refused (a firewall that discards packets, a
network namespace without a route) it would wait for the operating system's connect timeout (about two minutes on
Linux defaults). The start-up therefore bounds the wait with `TIKTOKEN_LOAD_TIMEOUT_SECONDS` (default 30) and, when
the data does not load in that time or the download fails, ends with exit code 1 and one line that names
`TIKTOKEN_CACHE_DIR` and the pre-load command above. `serve` puts the name of the check in front of the cause:

```text
Error: the token counter cannot start: the tiktoken encoding of the token counter cannot be loaded (no answer within 30 seconds, ...
```

The commands that run the tools in process (`aximem-admin memory ...`, `aximem-admin call ...` or `aximem-admin tools ...`)
build the same runtime and refuse alike, with the same cause and no prefix:

```text
Error: the tiktoken encoding of the token counter cannot be loaded (no answer within 30 seconds, ...
```

A host without the data but with a working network downloads it within the limit and starts.

Fully offline operation also needs a locally reachable Qdrant and authentication service, as
applicable. The embeddings provider and the reranker are local in the default setup, so with the model
files and the tiktoken data on disk the server makes no call to any other host. Without the tiktoken
data the server tries to download it while it starts and refuses to start when that fails or takes longer than
`TIKTOKEN_LOAD_TIMEOUT_SECONDS` (see above).

### Verifying the files

```bash
find ~/.local/share/aximem/models/embedder ~/.local/share/aximem/models/reranker -name "*.onnx" -o -name tokenizer.json
# .../embedder/BAAI--bge-small-en-v1.5/onnx/model.onnx
# .../embedder/BAAI--bge-small-en-v1.5/tokenizer.json
# .../reranker/Xenova--ms-marco-MiniLM-L-12-v2/onnx/model.onnx
# .../reranker/Xenova--ms-marco-MiniLM-L-12-v2/tokenizer.json
```

Then start the server with `HF_HUB_OFFLINE=1`; the log shows one `embedder ready in ...` and one
`reranker ready in ...` line when both models are up on the GPU.

### Other models

To use different models, set a Hugging Face repository id of the [supported models](#supported-models), with the width of
the embedder:

```bash
EMBEDDING_MODEL=BAAI/bge-base-en-v1.5
EMBEDDING_DIMENSIONS=768
RERANKING_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
```

A supported model is fetched from Hugging Face on first use at its pinned revision (or placed in its model directory by
hand), and a different embedding model, width, pooling or prefix needs `aximem-admin re-embed`
([embedding migration](embedding_migration.md)). A repository that is not on the list is fetched at `main` and warned about
at every start, and an embedder of it is refused unless its own files (or your settings) say its pooling, its normalisation
and its window (see [Models that are not listed](#models-that-are-not-listed)).

A reranker does not have to be a BERT model: `RERANKING_MODEL=BAAI/bge-reranker-base` (XLM-RoBERTa, 278M parameters,
MIT) works the same way, because the pad token, the special tokens of a pair and the inputs are read from the model
(see [The reranker](#the-reranker)). What a reranker needs: `onnx/model.onnx` in fp32 with one logit per pair, or two (not
relevant, relevant), and a `tokenizer.json` that has a pad token (`[PAD]` or `<pad>`, or a `padding` setting). Changing the
reranker needs no re-embedding, because it does not touch the stored vectors, but it changes the size limit of a memory when
its pair has another number of special tokens (444 instead of 445 for `BAAI/bge-reranker-base`; the start-up log line and the
server instructions follow it), and a memory stored under the old limit stays editable, as always. The embedder finds its pad
token the same way, and is fed the inputs its graph declares (`input_ids`, `attention_mask` and, when it has it,
`token_type_ids`); it must be a model whose graph gives the hidden state of each token, which the embedder pools itself.

### Troubleshooting

Models not found:

1. Verify that the model directory exists and is readable by your user.
2. Check that the repository directory holds `onnx/model.onnx` and `tokenizer.json` (the directory name is the repository id with `/` replaced by `--`).
3. Check that `EMBEDDING_MODEL_DIR` / `RERANKING_MODEL_DIR` point to the right place (with a custom path), and that `EMBEDDING_MODEL` / `RERANKING_MODEL` name the repository you copied.
4. A `manifest.json` that no longer matches the files makes the start refuse with `model-unavailable`; restore the files, or delete the model directory named in the message so it is fetched again.

A model is downloaded although you have it: verify that the files are in the right subdirectory
(table above), check the log for the directory in use, and make sure the model names are the
defaults or name the repositories you placed.

## Startup refusal causes

| Cause | Meaning | Fix |
|---|---|---|
| `no-gpu` | CUDA reports no device (also `CUDA_VISIBLE_DEVICES=-1`) | Expose an NVIDIA GPU, or choose another embeddings provider and `RERANKING_PROVIDER=HTTP` or `RERANKING_ENABLED=false` |
| `driver` | The driver does not support CUDA 13 | Install driver R580 or newer, reload the kernel modules |
| `gpu-error` | CUDA or NVML failed while probing the device (any step, after the device count too) | Check `nvidia-smi` and the kernel log |
| `tensorrt-missing` | TensorRT or the CUDA Python bindings cannot be imported | Run `uv sync`; see the hint in the message |
| `model-unavailable` | Model files cannot be fetched, read or recorded, fail their SHA-256 record or their pin, a metadata file or the graph cannot be read (the graph names a weights file other than `onnx/model.onnx_data`, say), `tokenizer.json` cannot be parsed or has no pad token (neither `[PAD]` nor `<pad>`, and no `padding` setting), or the output of a reranker for one pair is neither one logit nor two (the message names the shape), or differs from the layout its line in `SUPPORTED_MODELS` declares | Restore network access, or delete the model directory named in the message; choose a cross-encoder with a classification head |
| `model-unsupported` | The model's files do not say how to use it, or say something the server does not run: no pooling, normalisation or window is stated by the settings, the model's files or the table; `1_Pooling/config.json` turns on a pooling other than `cls` or `mean` (max, last-token, ...) or more than one; `modules.json` lists a step other than `Transformer`, `Pooling` and `Normalize` (a dense layer, say); the graph takes an input other than `input_ids`, `attention_mask` and `token_type_ids`, gives an output that is not a hidden state per token, or has several outputs and none is called `last_hidden_state` or `token_embeddings`; the window is under 8 tokens; or a reranker is named in `EMBEDDING_MODEL` | Use a model of the [supported models](#supported-models); for a pooling the model card states, set `EMBEDDING_POOLING`; for a model that no file describes, add its sentence-transformers files next to its model files |
| `build-failed` | TensorRT could not build the engine, or the model holds half-precision or quantised tensors (only fp32 and integer ones are accepted) | Read the TensorRT error in the message |
| `engine-unusable` | TensorRT built an engine but cannot load it, create an execution context or run it (also when it refuses a cached engine and a new one alike, which keeps the cached one), or the engine cache directory cannot be read or written | Delete the engine cache directory, or point the `*_ENGINE_CACHE_DIR` setting at a writable one; if it repeats, report the TensorRT version and GPU |
| `dimensions` | The embedder produces vectors of another width than `EMBEDDING_DIMENSIONS`, and the model cannot be cut to it (a Matryoshka model can be cut to the narrower widths of its line) | Set `EMBEDDING_DIMENSIONS` to the width in the message, or choose a model of the configured width |

The message is printed as `Error: the embedder cannot start: <message>` or
`Error: the reranker cannot start: <message>` and the exit code is 1; the message explains the cause in the
table but does not print its name. The server does this before it
binds a port, the embedder first; the in-process commands of `aximem-admin` (`memory`, `call`, `tools`, `re-embed`)
report the same error.

## Licenses of the models and libraries

Aximem's code is released under the AGPL-3.0 (see the [README](../README.md#license)). The models and the NVIDIA
libraries below are not part of that release: the repository and the wheel hold none of them, and each is fetched by the
person who installs or starts Aximem, under its own license. The `package` quality gate keeps it so: it refuses a wheel or
an sdist that holds model weights, TensorRT engines, native libraries or any file that is not Python source (see
[quality gates](quality-gates.md#package-contents)). Checked on 2026-10-23, at the revisions Aximem pins.

| Component | Fetched from | License | Note |
|---|---|---|---|
| Embedder `BAAI/bge-small-en-v1.5` (`onnx/model.onnx`, `tokenizer.json`) | Hugging Face, pinned revision | MIT (model card) | The `Xenova/bge-small-en-v1.5` copy declares no license of its own and names the BAAI model as its base |
| Reranker `Xenova/ms-marco-MiniLM-L-12-v2` (`onnx/model.onnx`, `tokenizer.json`) | Hugging Face, pinned revision | None declared; the model it converts, `cross-encoder/ms-marco-MiniLM-L12-v2`, declares Apache-2.0 | Trained on MS MARCO, whose terms limit it to non-commercial research (see below) |
| TensorRT (`tensorrt-cu13`, `tensorrt-cu13-bindings`, `tensorrt-cu13-libs`) | NVIDIA package index | Proprietary (NVIDIA) | Installed by `uv sync`; an image or wheel of your own that contains them needs NVIDIA's terms |
| `cuda-python` | Installed by `uv sync` | Apache-2.0 | |
| tiktoken | PyPI (code); OpenAI's public storage (the `cl100k_base` vocabulary, at first use) | MIT (code) | The vocabulary is fetched at run time and is not in this repository |

`BAAI/bge-reranker-base`, which `RERANKING_MODEL` can name instead, declares MIT on its model card (checked on 2026-12-08); it is not
fetched unless it is chosen.

The other [supported models](#supported-models) are fetched only when they are chosen. Their Licence column is what the
model card of each declares, as the fixture of the model recorded it when the model joined the list; the licence of a model
that you choose is yours to check against its card, as for the default ones. The two other `ms-marco-MiniLM` rerankers
(`cross-encoder/ms-marco-MiniLM-L-6-v2` and `-L-12-v2`) were trained on MS MARCO too, so the caveat below applies to them as well.

The default reranker is the one to look at before commercial use. Its model card says Apache-2.0, but it was trained on
MS MARCO, and Microsoft's terms for that dataset say it is "intended for non-commercial research purposes only". The
model card does not settle whether that carries over to the weights. If it matters to you, set
`RERANKING_ENABLED=false`, use `RERANKING_PROVIDER=HTTP` with a service you are licensed to use, or choose another
`RERANKING_MODEL` whose license you have checked. The AGPL does not decide this: it covers Aximem's code only.
