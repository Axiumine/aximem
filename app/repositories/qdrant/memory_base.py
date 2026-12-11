# SPDX-FileCopyrightText: 2025 Scott Raisbeck
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only AND MIT

"""State and helpers shared by the mixins behind QdrantMemoryRepository"""
from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID

from app.config.settings import settings
from app.models.memory_models import Memory, MemoryCreate
from app.protocols.embedding_protocol import (
    EmbeddingsAdapter,
    TextWindow,
    TokenCounting,
)
from app.protocols.metrics_protocol import NO_METRICS, Metrics
from app.repositories.embeddings.reranker_adapter import PairWindow, RerankAdapter
from app.repositories.qdrant.payloads import memory_from_point
from app.repositories.qdrant.schema import CollectionNames, QdrantSchema
from app.repositories.qdrant.store import (
    Point,
    QdrantStore,
    Scope,
    Where,
    any_of,
    equals,
    is_empty,
)
from app.utils.embedding_helpers import build_embedding_text, build_memory_text
from app.utils.token_window import (
    EMBEDDER,
    RERANKER,
    MemorySizeLimit,
    embedder_token_limit,
    memory_token_limit,
)

# Attempts an edit or an obsolete toggle makes while concurrent writers keep changing the same memory
MAX_CAS_ATTEMPTS = 5


def key_scope(key: str, project: str | None) -> Where:
    """The memories saved under one key in one project, live or obsolete (the tenant is added by
    the ``Scope``).

    A memory without a project holds an empty ``project`` list, which ``equals`` cannot match, so a
    key without a project is a key of its own, apart from the same key in any project.
    """
    where = Where().also(equals("key", key))
    return where.also(equals("project", project) if project else is_empty("project"))


@dataclass(frozen=True)
class SizeView:
    """What one local model reads of a memory, and how much of it fits: the text it reads, counted
    with the tokenizer of that model, against the limit that model leaves."""

    model: str  # ``EMBEDDER`` or ``RERANKER``: the name a refusal gives
    limit: int  # the most tokens (no special tokens) of the text that the model reads in full
    reads: Callable[[MemoryCreate], str]  # the text of a memory that this model reads
    counter: TokenCounting  # the model's own tokenizer

    def tokens(self, memory: MemoryCreate) -> int:
        """How many tokens the text this model reads of ``memory`` has, in its own tokens."""
        return self.counter.count_tokens([self.reads(memory)])[0]


class QdrantMemoryBase:
    """Collaborators every memory repository mixin works with"""

    def __init__(
            self,
            store: QdrantStore,
            schema: QdrantSchema,
            embedding_adapter: EmbeddingsAdapter,
            rerank_adapter: RerankAdapter | None = None,
            metrics: Metrics = NO_METRICS,
    ) -> None:
        self.store = store
        self.schema = schema
        self.names: CollectionNames = schema.names
        self.embedding_adapter = embedding_adapter
        self.rerank_adapter = rerank_adapter
        self.metrics = metrics
        # Only an embedder whose tokenizer the server holds (the local TensorRT model) can say how
        # many tokens a memory has
        self.token_counter: TextWindow | None = (
            embedding_adapter if isinstance(embedding_adapter, TextWindow) else None
        )
        # Likewise the reranker: only a local one has a tokenizer here, and it is not always the embedder's
        self.pair_window: PairWindow | None = rerank_adapter if isinstance(rerank_adapter, PairWindow) else None

    def size_views(self) -> list[SizeView]:
        """The view of each local model that counts a memory: the embedder (the embedding text,
        against its window less the special tokens of a single text) and the reranker (the
        labelled text, against its window less the room kept for a query and the special tokens
        of a pair). A model whose tokenizer the server does not hold (a remote provider, a
        reranker that is off) has none."""
        views: list[SizeView] = []
        if self.token_counter is not None:
            limit = embedder_token_limit(self.token_counter.text_special_tokens)
            views.append(SizeView(EMBEDDER, limit, build_embedding_text, self.token_counter))
        if self.pair_window is not None:
            reserved = settings.MEMORY_QUERY_RESERVED_TOKENS
            limit = memory_token_limit(reserved, self.pair_window.pair_special_tokens)
            views.append(SizeView(RERANKER, limit, build_memory_text, self.pair_window))
        return views

    def size_limit(self) -> MemorySizeLimit:
        """The size limit this repository enforces on every save, as the instructions, the tool
        descriptions and the start-up log line tell it. It is read from the very views the size
        check counts with."""
        limits = {view.model: view.limit for view in self.size_views()}
        return MemorySizeLimit(embedder=limits.get(EMBEDDER), reranker=limits.get(RERANKER))

    @property
    def memories(self) -> str:
        """The live memory collection (an alias onto the current generation)."""
        return self.names.live

    @property
    def links(self) -> str:
        return self.names.links

    async def _generate_embeddings(self, text: str) -> list[float]:
        """The vector of a stored text (a save, an edit): the document side of the embedder."""
        return await self.embedding_adapter.generate_embedding(text=text)

    async def _embed_query(self, text: str) -> list[float]:
        """The vector of a search query: the query side of the embedder."""
        return await self.embedding_adapter.embed_query(text=text)

    async def _linked_ids(self, scope: Scope, memory_ids: list[UUID]) -> dict[UUID, list[UUID]]:
        """The ids each memory is linked to (links count in both directions)."""
        linked: dict[UUID, list[UUID]] = {memory_id: [] for memory_id in memory_ids}
        if not memory_ids:
            return linked
        wanted = [str(memory_id) for memory_id in memory_ids]
        touching = Where().either(any_of("a", wanted), any_of("b", wanted))
        async for link in self.store.iterate(scope, self.links, touching, with_payload=["a", "b"]):
            first, second = UUID(link.payload["a"]), UUID(link.payload["b"])
            if first in linked:
                linked[first].append(second)
            if second in linked:
                linked[second].append(first)
        return linked

    async def _memories(self, scope: Scope, points: list[Point]) -> list[Memory]:
        """The memories the points store, in order, each with the ids it is linked to."""
        linked = await self._linked_ids(scope, [point.id for point in points])
        return [memory_from_point(point, linked[point.id]) for point in points]
