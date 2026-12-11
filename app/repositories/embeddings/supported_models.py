# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The models whose profile the server knows, each proved by the model matrix, and the lookup.

A line holds what the model's own files do not say: the prefixes of the e5 and nomic models are
only on their cards, a mirror of a model (``Xenova/...``) has none of the sentence-transformers
files, and the widths a Matryoshka model may be cut to are on its card as well. What a model's
files do say (its pooling, its normalisation, its prompts, its window) wins over the line. A model
that has no metadata of its own and is not here is refused at start with the missing field named.

A line is an embedder (``kind="embedder"``, the default) or a reranker (``kind="reranker"``, with
the layout of its logits). The keys are the ids an operator types in ``EMBEDDING_MODEL`` or
``RERANKING_MODEL``: a model whose ONNX file lives in another repository (``ONNX_SOURCES`` of
``tensorrt_model``) is listed under its own id.
"""
from app.repositories.embeddings.model_profile import ModelProfile

# The sizes of the BGE v1.5 and e5 families and the width of the vector of each
BGE_SIZES = {"small": 384, "base": 768, "large": 1024}
E5_SIZES = {"small": 384, "base": 768, "large": 1024}
# The widths the nomic-embed-text-v1.5 card cuts its vector to
NOMIC_WIDTHS = (768, 512, 256, 128, 64)
# What mxbai-embed-large-v1 and arctic-embed-m-v1.5 write before a query (a document gets nothing)
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def _bge(repository: str, dims: int) -> ModelProfile:
    """A BGE v1.5 model: CLS pooling, normalised, no prefix (the instruction is optional)."""
    return ModelProfile(repository=repository, native_dims=dims)


def _e5(repository: str, dims: int, *, external_data: bool = False) -> ModelProfile:
    """An e5 model: mean pooling, normalised, ``query: `` and ``passage: `` before the texts."""
    return ModelProfile(
        repository=repository,
        pooling="mean",
        query_prefix="query: ",
        document_prefix="passage: ",
        native_dims=dims,
        external_data=external_data,
    )


def _nomic(repository: str) -> ModelProfile:
    """nomic-embed-text-v1.5: mean pooling, its two prefixes, and a vector that can be cut."""
    return ModelProfile(
        repository=repository,
        pooling="mean",
        normalize=False,
        query_prefix="search_query: ",
        document_prefix="search_document: ",
        window=2048,
        native_dims=768,
        matryoshka_dims=NOMIC_WIDTHS,
        truncation_layer_norm=True,
    )


def _sentence_model(
    repository: str,
    dims: int,
    window: int,
    *,
    pooling: str = "cls",
    normalize: bool = True,
    query_prefix: str = "",
    matryoshka_dims: tuple[int, ...] = (),
    external_data: bool = False,
) -> ModelProfile:
    """A sentence-transformers model with no document prefix (CLS and normalised by default)."""
    return ModelProfile(
        repository=repository,
        pooling=pooling,
        normalize=normalize,
        query_prefix=query_prefix,
        window=window,
        native_dims=dims,
        matryoshka_dims=matryoshka_dims,
        external_data=external_data,
    )


def _reranker(repository: str, *, external_data: bool = False) -> ModelProfile:
    """A cross-encoder with one score per pair (``logits`` stays ``single``, the default).

    The window is the 512 tokens that the reranker reads whatever the model could (its tokenizer and
    its engine are built for 512, and ``MODEL_WINDOW_CAP`` is not read by it): the models of 8192
    tokens are cut at 512 as well.
    """
    return ModelProfile(repository=repository, kind="reranker", external_data=external_data)


def _table() -> dict[str, ModelProfile]:
    """The lines of the table, by repository."""
    lines = [
        *(_bge(f"BAAI/bge-{size}-en-v1.5", dims) for size, dims in BGE_SIZES.items()),
        _bge("Xenova/bge-small-en-v1.5", BGE_SIZES["small"]),
        *(_e5(f"intfloat/e5-{size}-v2", dims) for size, dims in E5_SIZES.items()),
        _e5("intfloat/multilingual-e5-small", E5_SIZES["small"]),
        _e5("intfloat/multilingual-e5-base", E5_SIZES["base"]),
        _e5("intfloat/multilingual-e5-large", E5_SIZES["large"], external_data=True),
        _nomic("nomic-ai/nomic-embed-text-v1.5"),
        _sentence_model(
            "mixedbread-ai/mxbai-embed-large-v1", 1024, 512,
            normalize=False, query_prefix=QUERY_INSTRUCTION, matryoshka_dims=(1024, 512),
        ),
        _sentence_model(
            "Snowflake/snowflake-arctic-embed-m-v1.5", 768, 512,
            query_prefix=QUERY_INSTRUCTION, matryoshka_dims=(768, 256),
        ),
        _sentence_model("sentence-transformers/all-MiniLM-L6-v2", 384, 256, pooling="mean"),
        _sentence_model("sentence-transformers/all-mpnet-base-v2", 768, 384, pooling="mean"),
        _sentence_model("BAAI/bge-m3", 1024, 8192, external_data=True),
        *(_reranker(f"cross-encoder/ms-marco-MiniLM-{size}-v2") for size in ("L-6", "L-12")),
        _reranker("Xenova/ms-marco-MiniLM-L-12-v2"),
        _reranker("BAAI/bge-reranker-base"),
        _reranker("BAAI/bge-reranker-large", external_data=True),
        _reranker("BAAI/bge-reranker-v2-m3", external_data=True),
        _reranker("mixedbread-ai/mxbai-rerank-base-v1"),
        _reranker("Alibaba-NLP/gte-reranker-modernbert-base"),
    ]
    return {line.repository: line for line in lines}


# The repository (as EMBEDDING_MODEL or RERANKING_MODEL names it) -> its profile
SUPPORTED_MODELS: dict[str, ModelProfile] = _table()


def profile_for(repository: str, revision: str | None = None) -> ModelProfile:
    """The profile of a model: its entry in ``SUPPORTED_MODELS``, else the default one."""
    supported = SUPPORTED_MODELS.get(repository)
    if supported is not None:
        return supported
    return ModelProfile(repository=repository, revision=revision)
