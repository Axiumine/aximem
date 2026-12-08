# SPDX-FileCopyrightText: 2025 Scott Raisbeck
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only AND MIT

"""Hybrid search, reranking and similarity lookups for the Qdrant memory repository"""
import re
import time
from typing import cast
from uuid import UUID

from app.config.settings import settings
from app.exceptions import NotFoundError
from app.models.memory_models import Memory, MemoryScore, QueryReading, ScoredSearch
from app.protocols.metrics_protocol import SearchStep
from app.repositories.embeddings.reranker_adapter import PairReading, RerankAdapter
from app.repositories.qdrant.memory_base import QdrantMemoryBase
from app.repositories.qdrant.payloads import memory_from_point
from app.repositories.qdrant.store import (
    Point,
    Scope,
    Where,
    at_least,
    equals,
    has_ids,
)
from app.utils.embedding_helpers import (
    QUERY_PREFIX,
    build_contextual_query,
    build_memory_text,
)
from app.utils.token_window import MODEL_WINDOW, SINGLE_SPECIAL_TOKENS


def _search_filter(
    importance_threshold: int | None,
    project: str | None,
    exclude_ids: list[UUID] | None,
) -> Where:
    """Conditions of a search besides the tenant: active memories only, narrowed by the optional filters."""
    where = Where().also(equals("is_obsolete", False))
    if importance_threshold:
        where = where.also(at_least("importance", importance_threshold))
    if project:
        where = where.also(equals("project", project))
    if exclude_ids:
        where = where.excluding(has_ids(exclude_ids))
    return where


# A word as the ``word`` tokenizer of a Qdrant full-text index sees it: a run of letters and digits
# (``#2335`` is ``2335``)
_KEYWORD_TERM = re.compile(r"[^\W_]+")


class QdrantMemorySearchMixin(QdrantMemoryBase):
    """Hybrid (dense and keyword) search, optional reranking and similar-memory lookups"""

    async def search(
        self,
        user_id: UUID,
        query: str,
        query_context: str,
        k: int,
        importance_threshold: int | None,
        project: str | None,
        exclude_ids: list[UUID] | None,
    ) -> list[Memory]:
        """Search by vector similarity, then optionally rerank candidates."""
        return [memory for memory, _ in (await self.search_scored(
            user_id=user_id,
            query=query,
            query_context=query_context,
            k=k,
            importance_threshold=importance_threshold,
            project=project,
            exclude_ids=exclude_ids,
        )).results]

    async def search_scored(
        self,
        user_id: UUID,
        query: str,
        query_context: str,
        k: int,
        importance_threshold: int | None,
        project: str | None,
        exclude_ids: list[UUID] | None,
    ) -> ScoredSearch:
        """Search by vector similarity and by keyword, fuse the two, then optionally rerank
        candidates (with scores).

        The keyword leg (``LEXICAL_SEARCH_ENABLED``) finds the exact tokens, such as ``#2335`` or
        ``db2``, that a dense embedding blurs, so a memory that the vector search ranked low is
        still a candidate for the reranker.

        The answer also says how much of the query each step read (``ScoredSearch.reading``), which
        only an embedder that can count tokens (the local TensorRT model) can tell.
        """
        scope = Scope.of(user_id)
        # Never fetch fewer candidates than the caller asked for when reranking
        wanted = max(k, settings.DENSE_SEARCH_CANDIDATES) if settings.RERANKING_ENABLED else k
        candidates = await self._candidates(
            scope, query, wanted, max(k, settings.DENSE_SEARCH_CANDIDATES),
            _search_filter(importance_threshold, project, exclude_ids),
        )
        chosen, pair_reads = await self._rerank(candidates, query, query_context, k)

        memories = await self._memories(scope, [point for point, _, _ in chosen])
        return ScoredSearch(
            results=[
                (memory, MemoryScore(memory_id=memory.id, similarity=similarity, rerank_score=rerank_score))
                for memory, (_, similarity, rerank_score) in zip(memories, chosen, strict=True)
            ],
            reading=self._query_reading(query, query_context, pair_reads),
        )

    async def _rerank(
        self, candidates: list[Point], query: str, query_context: str, k: int,
    ) -> tuple[list[tuple[Point, float, float | None]], list[str] | None]:
        """The ``k`` best of the dense candidates with their similarity and, when reranked, their
        rerank score.

        Also, when the reranker can say, how many tokens of its query side each pair kept (None when
        nothing was reranked).
        """
        if not candidates or not settings.RERANKING_ENABLED or len(candidates) <= k:
            return [(point, point.score, None) for point in candidates], None
        documents = [build_memory_text(memory_from_point(point)) for point in candidates]
        rerank_query = build_contextual_query(query=query, context=query_context) if query_context else query
        # RERANKING_ENABLED means bootstrap supplied a rerank adapter
        reranker = cast(RerankAdapter, self.rerank_adapter)
        started = time.perf_counter()
        ranked = await reranker.rerank(query=rerank_query, documents=documents)
        self.metrics.search_step(SearchStep.RERANK, time.perf_counter() - started)
        pair_reads = reranker.query_read(rerank_query, documents) if isinstance(reranker, PairReading) else None
        chosen: list[tuple[Point, float, float | None]] = [
            (candidates[index], candidates[index].score, float(score)) for index, score in ranked[:k]
        ]
        return chosen, pair_reads

    def _query_reading(self, query: str, query_context: str, pair_reads: list[str] | None) -> QueryReading | None:
        """How many tokens of the query the embedder and the reranker read, or None when tokens
        cannot be counted.

        The reranker reads ``query: <query>, context: <reason>`` (just the query when there is no
        reason) and keeps what the memory leaves of its window, cutting from the end, so the reason
        goes first. ``pair_reads`` holds the start of that whole side that each pair kept, as text:
        the reranker's tokenizer is not always the embedder's, so its own token count would not
        compare with the query's. The query's own part of the shortest of them (the side's prefix is
        taken off, and nothing past the query) is counted with the embedder's tokenizer, which is
        how the query is counted, and it never exceeds the query's tokens.
        """
        counter = self.token_counter
        if counter is None:
            return None
        query_tokens = counter.count_tokens([query.strip()])[0]
        reranker_read = None
        if pair_reads:
            side = min(pair_reads, key=len)
            start = len(QUERY_PREFIX) if query_context else 0
            reranker_read = min(query_tokens, counter.count_tokens([side[start:start + len(query)].strip()])[0])
        return QueryReading(
            query_tokens=query_tokens,
            embedder_read=min(query_tokens, MODEL_WINDOW - SINGLE_SPECIAL_TOKENS),
            reranker_read=reranker_read,
            keyword_read=len(_KEYWORD_TERM.findall(query)) if settings.LEXICAL_SEARCH_ENABLED else None,
        )

    async def _candidates(self, scope: Scope, query: str, limit: int, leg_limit: int, where: Where) -> list[Point]:
        """The ``limit`` best points for the query, with the cosine similarity of each.

        Hybrid when ``LEXICAL_SEARCH_ENABLED``: the dense leg and a keyword leg per field of
        ``LEXICAL_SEARCH_FIELDS``, each returning ``leg_limit`` points, fused by reciprocal rank
        fusion (the order is the fused one). Otherwise the dense leg alone.
        """
        query_text = query.strip()
        if not query_text:
            # Nothing to embed: providers either return a constant vector (arbitrary hits
            # with real-looking scores) or reject empty input
            return []
        vector = await self._generate_embeddings(query_text)
        started = time.perf_counter()
        if not settings.LEXICAL_SEARCH_ENABLED:
            points = await self.store.search(scope, self.memories, query=vector, where=where, limit=limit)
            self.metrics.search_step(SearchStep.DENSE, time.perf_counter() - started)
            return points
        points = await self.store.search_hybrid(
            scope, self.memories, vector=vector, text=query_text, fields=settings.LEXICAL_SEARCH_FIELDS,
            dense_weight=settings.LEXICAL_SEARCH_DENSE_WEIGHT, where=where, limit=limit, leg_limit=leg_limit,
        )
        # One Qdrant request holds the dense leg, the keyword legs and their fusion, so they are timed as one step
        self.metrics.search_step(SearchStep.HYBRID, time.perf_counter() - started)
        return points

    async def find_similar_memories(self, user_id: UUID, memory_id: UUID, max_links: int) -> list[Memory]:
        return [m for m, _ in await self.find_similar_memories_scored(
            user_id=user_id,
            memory_id=memory_id,
            max_links=max_links,
        )]

    async def find_similar_memories_scored(
        self,
        user_id: UUID,
        memory_id: UUID,
        max_links: int,
    ) -> list[tuple[Memory, float]]:
        """The active memories most similar to a stored one, at or above MEMORY_SIMILARITY_THRESHOLD.

        Raises:
            NotFoundError: If the tenant has no such memory
        """
        scope = Scope.of(user_id)
        vector = await self._stored_vector(scope, memory_id)
        if vector is None:
            raise NotFoundError(f"Memory {memory_id} not found or has no embedding")
        return await self._similar_to(
            scope,
            memory_id,
            vector,
            Where().also(equals("is_obsolete", False)),
            limit=max_links,
            min_similarity=settings.MEMORY_SIMILARITY_THRESHOLD,
        )

    async def find_obsolete_matches(
        self,
        user_id: UUID,
        memory_id: UUID,
        limit: int = 3,
        min_similarity: float = 0.89,
    ) -> list[tuple[Memory, float]]:
        """The obsolete memories most similar to a stored one, at or above ``min_similarity``."""
        scope = Scope.of(user_id)
        vector = await self._stored_vector(scope, memory_id)
        if vector is None:
            return []
        return await self._similar_to(
            scope,
            memory_id,
            vector,
            Where().also(equals("is_obsolete", True)),
            limit=limit,
            min_similarity=min_similarity,
        )

    async def _stored_vector(self, scope: Scope, memory_id: UUID) -> list[float] | None:
        """The stored embedding of a memory the tenant owns, or None.

        The lookups that call this follow the write that created the memory, and a request may reach another node
        than the write did, so a majority of the replicas answers (a replica that has not caught up cannot hide it).
        """
        points = await self.store.get(
            scope, self.memories, [memory_id], with_payload=False, with_vectors=True, quorum=True,
        )
        return points[0].vector if points else None

    async def _similar_to(
        self,
        scope: Scope,
        memory_id: UUID,
        vector: list[float],
        where: Where,
        limit: int,
        min_similarity: float,
    ) -> list[tuple[Memory, float]]:
        points = await self.store.search(
            scope,
            self.memories,
            query=vector,
            where=where.excluding(has_ids([memory_id])),
            limit=limit,
            score_threshold=min_similarity,
        )
        memories = await self._memories(scope, points)
        return [(memory, point.score) for memory, point in zip(memories, points, strict=True)]
