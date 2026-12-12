# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Each embedder and reranker pair of the matrix, from a save to a reranked search on a real Qdrant node, and the size limit it tells.

A pair is the default embedder with each reranker of the matrix and each embedder with the default reranker (the default pair is
the first), so every model of the matrix runs end to end at least once. The two engines are built as the server builds them and
the repository is the production one on collections of its own. A save embeds the memory on the document side (and refuses one
that is too long), a search embeds the query on the query side, finds the candidates in the node and reranks them: each of ten
queries must find its own memory first, with the score the reranker gives its text, and the size limit that the server tells (and
enforces) must be the one of the fixtures.
"""
from contextlib import ExitStack
from uuid import uuid4

import pytest

from app.config.settings import settings
from app.exceptions import MemoryTooLongError
from app.models.memory_models import MemoryCreate
from app.repositories.qdrant.memory_repository import QdrantStack
from app.utils.embedding_helpers import build_embedding_text, build_memory_text
from app.utils.token_window import EMBEDDER, RERANKER
from tests import model_fixtures
from tests.models import support

PAIRS = support.pair_ids()


@pytest.fixture(scope="module", params=PAIRS, ids=[f"{embedder}+{reranker}" for embedder, reranker in PAIRS])
def engines(request):
    """The embedder and the reranker of one pair, built once for the tests of the pair."""
    embedder_slug, reranker_slug = request.param
    with ExitStack() as stack:
        embedder = support.build_embedder(model_fixtures.load(embedder_slug))
        stack.callback(embedder.close)
        reranker = support.build_reranker(model_fixtures.load(reranker_slug))
        stack.callback(reranker.close)
        yield embedder, reranker


@pytest.fixture
async def node(isolated_qdrant, engines, monkeypatch):
    """The Qdrant stack on collections of the test, sized for the embedder of the pair, with reranking on."""
    embedder, _ = engines
    monkeypatch.setattr(settings, "EMBEDDING_DIMENSIONS", embedder.fixture["profile"]["native_dims"])
    monkeypatch.setattr(settings, "RERANKING_ENABLED", True)
    stack = QdrantStack.from_settings()
    await stack.schema.ensure()
    yield stack
    await stack.close()


def a_memory(number: int, passage: str) -> MemoryCreate:
    return MemoryCreate(
        title=f"Note {number}", content=passage, context="Model matrix", keywords=["matrix"], tags=["matrix"], importance=5,
    )


async def search(repository, tenant, query):
    """The three best memories of a search, each with its scores (``MemoryScore``), best first."""
    searched = await repository.search_scored(
        user_id=tenant, query=query, query_context="", k=3, importance_threshold=None, project=None, exclude_ids=None,
    )
    return searched.results


async def test_a_memory_is_saved_found_by_its_query_and_reranked_with_the_score_of_the_reranker(node, engines):
    embedder, reranker = engines
    repository = node.memory_repository(embedder.adapter, reranker.adapter)
    tenant = uuid4()
    pairs = embedder.fixture["pairs"]
    created = [await repository.create_memory(tenant, a_memory(number, pair["passage"])) for number, pair in enumerate(pairs)]

    outcomes = []
    for pair, memory in zip(pairs, created, strict=True):
        results = await search(repository, tenant, pair["query"])
        scores = [score.rerank_score for _, score in results]
        [expected] = reranker.adapter.score(pair["query"], [build_memory_text(results[0][0])])
        outcomes.append({
            "found_first": results[0][0].id == memory.id,
            "reranked_in_order": None not in scores and scores == sorted(scores, reverse=True),
            "score_of_the_reranker": scores[0] is not None and abs(scores[0] - expected) <= support.RERANK_SCORE_TOLERANCE,
        })

    assert len(pairs) == 10
    assert outcomes == [{"found_first": True, "reranked_in_order": True, "score_of_the_reranker": True}] * len(pairs)


async def test_the_size_limit_that_is_told_is_the_one_of_the_fixtures_and_the_server_enforces_it(node, engines):
    (embedder, reranker) = engines
    repository = node.memory_repository(embedder.adapter, reranker.adapter)
    limit = repository.size_limit()

    assert (limit.embedder, limit.reranker) == (embedder.fixture["expected_limit"], reranker.fixture["expected_limit"])
    model, told = limit.decisive
    assert model in (EMBEDDER, RERANKER)
    assert limit.startup_line() == f"memory size limit: {told} tokens, counted with the {model}'s tokenizer"
    counter, reads = (reranker.adapter, build_memory_text) if model == RERANKER else (embedder.adapter, build_embedding_text)
    fits = support.memory_of_size(counter, told, reads)
    over = support.memory_of_size(counter, told + 1, reads)

    saved = await repository.create_memory(uuid4(), fits)  # the number that clients are told is the number that is accepted
    with pytest.raises(MemoryTooLongError):
        await repository.create_memory(uuid4(), over)
    assert saved.content == fits.content


async def test_the_embedder_alone_accepts_a_memory_of_its_limit_and_refuses_one_token_more(node, engines):
    embedder, _ = engines
    repository = node.memory_repository(embedder.adapter)
    limit = embedder.fixture["expected_limit"]
    fits = support.memory_of_size(embedder.adapter, limit, build_embedding_text)
    over = support.memory_of_size(embedder.adapter, limit + 1, build_embedding_text)

    assert repository.size_limit().embedder == limit
    assert (await repository.create_memory(uuid4(), fits)).content == fits.content
    with pytest.raises(MemoryTooLongError):
        await repository.create_memory(uuid4(), over)
