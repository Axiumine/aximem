# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Hybrid search: a keyword leg beside the dense leg, fused by reciprocal rank fusion, then the reranker.

Dense embeddings blur exact tokens: ``#2335`` or ``db77`` in the middle of a long note leaves the note's vector about
something else. A keyword leg, a full-text index with BM25 scoring, finds the note by the token. The node (Qdrant 1.20), the
embedder and the reranker are the real ones; the store is behind a spy that notes each call (see
``tests/memory_search_support.py``).
"""
from typing import Any
from uuid import uuid4

import pytest
from qdrant_client import models as qm

from app.config.settings import settings
from app.models.memory_models import MemoryCreate
from app.repositories.qdrant.store import Scope, Where, _cosine, equals
from tests.embedding_doubles import cosine
from tests.memory_search_support import (
    a_memory,
    ask,
    ask_with_reading,
    build_world,
    seed,
)

LONG_NOTE = (
    "The nightly build pipeline compiles the importer, runs the unit tests, packs the container image and uploads the "
    "artifacts to the registry. When the registry is slow the upload step is retried three times with a growing delay. "
) * 3
CANDIDATES = 20  # DENSE_SEARCH_CANDIDATES, the size of each leg


@pytest.fixture
def world(isolated_stack, embedding_spy, tensorrt_embedder, tensorrt_reranker, monkeypatch):
    built = build_world(isolated_stack, embedding_spy, tensorrt_embedder, tensorrt_reranker, monkeypatch)
    monkeypatch.setattr(settings, "LEXICAL_SEARCH_ENABLED", True)
    return built


def triage(number: int) -> MemoryCreate:
    return a_memory(
        f"Issue #{number} triage", content=f"Triaged issue #{number}: labelled, assigned and scheduled for the next sprint.",
    )


def the_long_note() -> MemoryCreate:
    """A long note about something else that names an issue and a host once, in its last sentence."""
    return a_memory(
        "Nightly build pipeline", content=LONG_NOTE + "Related: see #2335 for the retry bug. The registry mirror runs on db77.",
        context="Build notes", keywords=["build"], tags=["ci"],
    )


def host_check(number: int) -> MemoryCreate:
    return a_memory(
        f"Host db{number} checked", content=f"The host db{number} was checked: disk, memory and replication are fine.",
    )


@pytest.fixture
async def needle(world):
    """The long note among 40 short notes about issues: the vector search ranks it far below its first twenty."""
    memories = await seed(world, *(triage(2300 + index) for index in range(40)), the_long_note())
    return memories[-1]


@pytest.mark.parametrize(
    ("query", "distractor"), [("#2335", triage), ("db77", host_check)], ids=["an issue number", "a host name"],
)
async def test_an_exact_identifier_that_vector_search_misses_is_found_by_the_hybrid_search(
    world, monkeypatch, query, distractor,
):
    *_, needle = await seed(world, *(distractor(index) for index in range(1, 41)), the_long_note())
    monkeypatch.setattr(settings, "LEXICAL_SEARCH_ENABLED", False)
    dense_only = [memory.id for memory, _ in await ask(world, query, k=CANDIDATES)]
    monkeypatch.setattr(settings, "LEXICAL_SEARCH_ENABLED", True)

    hybrid = [memory.id for memory, _ in await ask(world, query, k=5)]

    assert len(dense_only) == CANDIDATES
    assert needle.id not in dense_only  # the premise: on the real embedder the note is not among the dense top twenty
    assert needle.id in hybrid[:5]


async def test_a_search_asks_the_store_for_one_fused_search_of_the_tenant_with_the_whole_stripped_query(world, needle):
    query = "  " + "#2335 " * 3 + "  "
    vector = await world.real_embedder.generate_embedding(query.strip())

    await ask(world, query, k=5, importance_threshold=3, project=None, exclude_ids=[needle.id])

    [(args, kwargs)] = world.store.made("search_hybrid")
    assert world.store.made("search") == []
    assert args == (Scope.of(world.tenant), world.repo.memories)
    assert kwargs["vector"] == pytest.approx(vector, abs=1e-5)
    assert kwargs["text"] == query.strip()  # the keyword leg reads all of it, with no window
    assert kwargs["fields"] == ["content"]
    assert kwargs["dense_weight"] == 2.0
    assert kwargs["where"] == Where().also(equals("is_obsolete", False)).also(
        qm.FieldCondition(key="importance", range=qm.Range(gte=3)),
    ).excluding(qm.HasIdCondition(has_id=[str(needle.id)]))
    assert (kwargs["limit"], kwargs["leg_limit"]) == (5, CANDIDATES)  # no reranker: k from the fusion, each leg at the candidates


async def test_with_the_reranker_the_fusion_returns_the_candidates_and_the_reranker_sees_the_keyword_leg_find(
    world, needle, monkeypatch,
):
    monkeypatch.setattr(settings, "RERANKING_ENABLED", True)
    world.repo.rerank_adapter = world.reranker
    memory_text = "Content: " + the_long_note().content

    await ask(world, "#2335", context="the retry bug", k=3)

    [(_, kwargs)] = world.store.made("search_hybrid")
    assert (kwargs["limit"], kwargs["leg_limit"]) == (CANDIDATES, CANDIDATES)
    [(query, documents, _)] = world.reranker.calls
    assert query == "query: #2335, context: the retry bug"
    assert any(memory_text in document for document in documents)  # a note only the keyword leg could bring to the reranker


async def test_a_search_with_k_above_the_candidates_asks_each_leg_for_k(world, needle):
    await ask(world, "#2335", k=20)
    [(_, twenty)] = world.store.made("search_hybrid")
    world.store.calls.clear()

    await world.repo.search(world.tenant, "#2335", "", 20, None, None, None)

    assert twenty["leg_limit"] == 20
    assert world.store.made("search_hybrid")[0][1]["limit"] == 20


async def test_with_the_keyword_leg_off_a_search_is_the_vector_search_of_before(world, needle, monkeypatch):
    monkeypatch.setattr(settings, "LEXICAL_SEARCH_ENABLED", False)

    searched = await ask_with_reading(world, "#2335", k=5)

    assert world.store.made("search_hybrid") == []
    assert len(world.store.made("search")) == 1
    assert searched.reading is not None
    assert searched.reading.keyword_read is None


async def test_each_hit_is_scored_by_its_cosine_similarity_to_the_query_and_the_order_is_the_fused_one(world, needle):
    query_vector = await world.real_embedder.generate_embedding("#2335")

    hits = await ask(world, "#2335", k=5)

    stored = {
        point.id: point.vector
        for point in await world.repo.store.get(
            Scope.of(world.tenant), world.repo.memories, [memory.id for memory, _ in hits], with_vectors=True,
        )
    }
    assert [score.similarity for _, score in hits] == pytest.approx(
        [cosine(query_vector, stored[memory.id]) for memory, _ in hits], abs=1e-5,
    )
    assert all(score.rerank_score is None for _, score in hits)  # the reranker is off
    assert hits[0][0].id == needle.id or needle.id in [memory.id for memory, _ in hits]


async def test_the_reading_counts_the_words_the_keyword_leg_read(world, needle):
    searched = await ask_with_reading(world, "  the retry bug of #2335 on db77  ", k=5)

    assert searched.reading is not None
    assert searched.reading.keyword_read == 7  # the, retry, bug, of, 2335, on, db77: "#" is no word


def test_the_similarity_of_a_hit_is_a_cosine_whatever_the_length_of_the_vectors():
    assert _cosine([1.0, 0.0], [3.0, 0.0]) == pytest.approx(1.0)
    assert _cosine([1.0, 0.0], [0.0, 2.0]) == pytest.approx(0.0)
    assert _cosine([1.0, 1.0], [-1.0, -1.0]) == pytest.approx(-1.0)
    assert _cosine([1.0, 0.0], None) == 0.0  # a hit that came back without its vector
    assert _cosine([1.0, 0.0], [0.0, 0.0]) == 0.0  # and one whose vector has no length


async def test_a_blank_query_asks_nobody(world, needle):
    assert await ask(world, "   ", k=5) == []
    assert world.store.made("search_hybrid") == []
    assert world.store.made("search") == []


# ---- tenants and filters: every leg carries them ----------------------------------------------------------------------


class Recorder:
    """The node client of a pool, writing down each ``query_points`` request before it passes it on."""

    def __init__(self, client: Any, requests: list[dict[str, Any]]):
        self._client = client
        self._requests = requests

    def __getattr__(self, name: str) -> Any:
        target = getattr(self._client, name)
        if name != "query_points":
            return target

        async def noted(*args: Any, **kwargs: Any) -> Any:
            self._requests.append(kwargs)
            return await target(*args, **kwargs)

        return noted


def tenant_condition(tenant: Any) -> qm.FieldCondition:
    return qm.FieldCondition(key="tenant_id", match=qm.MatchValue(value=str(tenant)))


async def test_every_leg_and_the_fusion_carry_the_filter_and_the_statistics_are_the_tenants_own(
    world, isolated_stack, needle, monkeypatch,
):
    monkeypatch.setattr(settings, "LEXICAL_SEARCH_FIELDS", ["content", "title"])
    await isolated_stack.schema.ensure()  # the title gets its index too
    requests: list[dict[str, Any]] = []
    world.repo.store.real.pool.clients = [Recorder(client, requests) for client in world.repo.store.real.pool.clients]

    await ask(world, "#2335", k=5, project="alpha")

    [request] = requests
    mine = tenant_condition(world.tenant)
    legs = request["prefetch"]
    assert isinstance(request["query"], qm.RrfQuery)
    assert request["query"].rrf.weights == [1.0, 1.0, 2.0]  # a keyword leg counts 1, the dense leg 2
    assert [leg.using for leg in legs] == ["content", "title", None]  # a keyword leg per field, then the dense leg
    assert [type(leg.query) for leg in legs] == [qm.TextQuery, qm.TextQuery, list]
    assert all(leg.limit == CANDIDATES for leg in legs)
    assert mine in request["query_filter"].must
    assert all(leg.filter == request["query_filter"] for leg in legs)  # the same filter, built once
    assert [leg.params.idf.corpus for leg in legs[:2]] == [qm.Filter(must=[mine])] * 2  # the tenant's own term statistics


def strong_matches(count: int, **fields: Any) -> list[MemoryCreate]:
    """Notes that repeat the token: the best twenty keyword matches, close to the query for the vector search too."""
    return [a_memory(f"Zebra note {index}", content="zebra77 zebra77 zebra77", **fields) for index in range(count)]


def decoys(count: int) -> list[MemoryCreate]:
    """Active notes that are near the query for the vector search and hold no such token: they fill the dense leg."""
    return [a_memory(f"Zebra habitat {index}", content=f"Zebras graze on the savannah, herd {index} moves with the rains.")
            for index in range(count)]


async def a_keyword_leg_with_other_notes_in_front(world, *in_front: MemoryCreate, other_tenant: bool = False, **target: Any):
    """Store the target (a long note that names the token once) and the notes that would crowd it out of a leg that
    forgot a filter; the search for the token must still return the target first among the memories that qualify."""
    [mine] = await seed(world, a_memory("Nightly pipeline", content=LONG_NOTE + "The queue is named zebra77.", **target))
    await seed(world, *decoys(60))
    await seed(world, *in_front, tenant=uuid4() if other_tenant else None)
    return mine


async def test_a_keyword_leg_never_fills_its_candidates_with_the_memories_of_another_tenant(world):
    """Without the tenant in the leg, the 25 best keyword matches would all be the other tenant's and hide this one."""
    mine = await a_keyword_leg_with_other_notes_in_front(world, *strong_matches(25), other_tenant=True)

    hits = await ask(world, "zebra77", k=5)

    assert mine.id in [memory.id for memory, _ in hits]
    assert all(memory.title != "Zebra note 0" for memory, _ in hits)


async def test_a_keyword_leg_never_fills_its_candidates_with_obsolete_memories(world):
    mine = await a_keyword_leg_with_other_notes_in_front(world)
    obsolete = await seed(world, *strong_matches(25))
    for memory in obsolete:
        await world.repo.mark_obsolete(world.tenant, memory.id, "superseded", None)

    hits = await ask(world, "zebra77", k=5)

    assert mine.id in [memory.id for memory, _ in hits]
    assert not {memory.id for memory in obsolete} & {memory.id for memory, _ in hits}


async def test_the_project_the_importance_and_the_excluded_ids_apply_to_the_keyword_leg_too(world):
    mine = await a_keyword_leg_with_other_notes_in_front(
        world, *strong_matches(25, project="beta", importance=3), project="alpha", importance=8,
    )
    [excluded] = await seed(world, a_memory("Excluded", content="zebra77", project="alpha", importance=8))

    hits = await ask(world, "zebra77", k=5, project="alpha", importance_threshold=5, exclude_ids=[excluded.id])

    assert mine.id in [memory.id for memory, _ in hits]
    assert all(memory.project == "alpha" and memory.importance >= 5 and memory.id != excluded.id for memory, _ in hits)


# ---- the other lookups stay by vector ---------------------------------------------------------------------------------


async def test_the_similar_memories_of_a_stored_memory_are_still_found_by_the_vector_alone(world):
    created = await seed(world, a_memory("Deploying with Docker"), a_memory("Deploying with Docker compose"))

    similar = await world.repo.find_similar_memories(world.tenant, created[0].id, 3)

    assert [memory.id for memory in similar] == [created[1].id]
    assert world.store.made("search_hybrid") == []


# ---- the fields of the keyword leg -----------------------------------------------------------------------------------


async def test_a_keyword_leg_on_the_keywords_finds_a_memory_by_a_keyword_that_is_in_no_other_field(
    world, isolated_stack, monkeypatch,
):
    monkeypatch.setattr(settings, "LEXICAL_SEARCH_FIELDS", ["keywords"])
    await isolated_stack.schema.ensure()  # a field added to the setting gets its index on the live collection at start
    await seed(world, *(triage(2300 + index) for index in range(25)))
    [tagged] = await seed(
        world, a_memory("Nightly pipeline", content=LONG_NOTE, keywords=["zebra77", "build"]),
    )

    hits = await ask(world, "zebra77", k=3)

    assert hits[0][0].id == tagged.id
    [(_, kwargs)] = world.store.made("search_hybrid")
    assert kwargs["fields"] == ["keywords"]
