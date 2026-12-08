# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""A query longer than the models read is answered all the same, and the response says how much of it each step read.

The embedder reads at most 510 tokens of a query. The reranker reads the query side of a pair (the query, then the reason)
beside each memory and keeps what the memory leaves of 512 tokens: 64 beside a memory at the 445-token limit. ``query_cut``
carries the counts and a plain warning, and only when something was cut. The node, the embedder and the reranker are the real
ones; a query is counted with the embedder's own tokenizer, also when the reranker has a tokenizer of its own (XLM-RoBERTa:
four special tokens in a pair, and other counts), which is what the last tests of this file check.
"""
from string import ascii_lowercase
from uuid import uuid4

import pytest

from app.config.settings import settings
from app.models.memory_models import (
    MemoryCreate,
    MemoryQueryRequest,
    QueryCut,
    QueryReading,
)
from app.services.memory_service import MemoryService, query_cut_of
from tests.embedding_doubles import DelegatingEmbedder
from tests.token_limit_support import TokenizerCounter, memory_with_tokens

LIMIT = 445
ONE_LETTER_TOKENS = list(ascii_lowercase)


def a_query(tokens: int) -> str:
    """A query of exactly ``tokens`` tokens: single letters are one token each (1,399 characters for 700 of them)."""
    return " ".join(ONE_LETTER_TOKENS[index % len(ONE_LETTER_TOKENS)] for index in range(tokens))


def asked(query: str, *, context: str = "checking what the models read", k: int = 2) -> MemoryQueryRequest:
    return MemoryQueryRequest(query=query, query_context=context, k=k, include_links=0)


@pytest.fixture
async def seeded(ranked_memory_repository, tensorrt_embedder):
    """A tenant with a memory at the size limit and two small ones, so that a search with k=2 reranks all three."""
    repo, tenant = ranked_memory_repository, uuid4()
    await repo.create_memory(tenant, memory_with_tokens(tensorrt_embedder, LIMIT, title="Largest"))
    for name in ("Small one", "Small two"):
        await repo.create_memory(tenant, MemoryCreate(
            title=name, content="A short note about the cache", context="Small", keywords=["cache"], tags=["note"],
        ))
    return MemoryService(repo), tenant


async def test_a_short_query_reports_nothing_cut_though_the_reading_is_taken(seeded):
    service, tenant = seeded

    result = await service.query_memory(tenant, asked(a_query(30)))
    reading = (await service.memory_repo.search_scored(
        tenant, a_query(30), "checking what the models read", 2, None, None, None,
    )).reading

    assert result.query_cut is None
    assert reading == QueryReading(query_tokens=30, embedder_read=30, reranker_read=30, keyword_read=30)


async def test_a_700_token_query_reports_what_each_step_read_and_says_what_to_do(seeded):
    service, tenant = seeded

    result = await service.query_memory(tenant, asked(a_query(700)))

    assert result.query_cut == QueryCut(
        query_tokens=700,
        embedder_read=510,  # the window less [CLS] and [SEP]
        reranker_read=62,  # the pair with the memory at the limit leaves 512 - 3 - 445 = 64, less "query:" before the query
        keyword_read=700,  # keyword search has no window: every word of the query
        warning=(
            "Your query is 700 tokens: vector search read the first 510, the reranker at least the first 62 and keyword "
            "search all 700 words. "
            "Use a short query (under ~50 words) and put the reason in query_context."
        ),
    )
    assert result.truncated is False  # `truncated` still means results dropped by the token budget, nothing else
    assert result.primary_memories  # the query was answered


async def test_the_prefix_of_the_reason_is_not_counted_as_the_query(seeded):
    service, tenant = seeded

    with_reason = (await service.memory_repo.search_scored(tenant, a_query(700), "why I ask", 2, None, None, None)).reading
    without = (await service.memory_repo.search_scored(tenant, a_query(700), "", 2, None, None, None)).reading

    assert with_reason is not None
    assert without is not None
    assert with_reason.reranker_read == 64 - 2  # "query:" is two tokens of the side, and the query starts after them
    assert without.reranker_read == 64  # with no reason the side is the query alone


async def test_a_query_the_embedder_read_whole_but_the_reranker_cut_says_so(seeded):
    service, tenant = seeded

    result = await service.query_memory(tenant, asked(a_query(100)))

    assert result.query_cut is not None
    assert (result.query_cut.query_tokens, result.query_cut.embedder_read, result.query_cut.reranker_read) == (100, 100, 62)
    assert result.query_cut.warning.startswith(
        "Your query is 100 tokens: vector search read all of it, the reranker at least the first 62 and keyword search "
        "all 100 words. ",
    )


async def test_a_long_reason_is_cut_before_the_query_and_is_not_reported(seeded):
    service, tenant = seeded
    reason = a_query(300)

    result = await service.query_memory(tenant, asked(a_query(20), context=reason))

    assert result.query_cut is None  # the reranker read all 20 tokens of the query, and cut only the reason


async def test_without_a_reranker_only_vector_search_is_reported(memory_repository, tensorrt_embedder):
    tenant = uuid4()
    await memory_repository.create_memory(tenant, memory_with_tokens(tensorrt_embedder, LIMIT))

    result = await MemoryService(memory_repository).query_memory(tenant, asked(a_query(700)))

    assert result.query_cut == QueryCut(
        query_tokens=700, embedder_read=510, reranker_read=None, keyword_read=700,
        warning=(
            "Your query is 700 tokens: vector search read the first 510 and keyword search all 700 words. "
            "Use a short query (under ~50 words) and put the reason in query_context."
        ),
    )


async def test_nothing_is_reported_when_the_embedder_cannot_count_tokens(isolated_stack, tensorrt_embedder, monkeypatch):
    monkeypatch.setattr(settings, "RERANKING_ENABLED", False)
    repo = isolated_stack.memory_repository(DelegatingEmbedder(tensorrt_embedder))  # a remote provider has no tokenizer here
    tenant = uuid4()
    await repo.create_memory(tenant, MemoryCreate(title="Cache", content="The cache", context="c", keywords=[], tags=[]))

    result = await MemoryService(repo).query_memory(tenant, asked(a_query(700)))

    assert result.query_cut is None
    assert result.primary_memories


async def test_a_reranker_that_cannot_say_how_it_cuts_leaves_its_count_out(
    isolated_stack, tensorrt_embedder, tensorrt_reranker, monkeypatch,
):
    class RemoteReranker:  # a rerank service cuts the pair on its own side
        async def rerank(self, query, documents):
            return await tensorrt_reranker.rerank(query=query, documents=documents)

    monkeypatch.setattr(settings, "RERANKING_ENABLED", True)
    repo = isolated_stack.memory_repository(tensorrt_embedder, RemoteReranker())
    tenant = uuid4()
    for name in ("One", "Two", "Three"):
        await repo.create_memory(tenant, MemoryCreate(title=name, content=f"The {name} cache", context="c", keywords=[], tags=[]))

    reading = (await repo.search_scored(tenant, a_query(700), "", 2, None, None, None)).reading

    assert reading == QueryReading(query_tokens=700, embedder_read=510, reranker_read=None, keyword_read=700)


def test_a_reading_is_a_cut_when_a_step_with_a_window_read_less_than_the_query_has():
    assert QueryReading(query_tokens=100, embedder_read=100, reranker_read=100).was_cut is False
    assert QueryReading(query_tokens=100, embedder_read=100).was_cut is False
    assert QueryReading(query_tokens=700, embedder_read=510).was_cut is True
    assert QueryReading(query_tokens=100, embedder_read=100, reranker_read=64).was_cut is True


def test_there_is_no_report_without_a_reading_or_without_a_cut():
    assert query_cut_of(None) is None
    assert query_cut_of(QueryReading(query_tokens=40, embedder_read=40, reranker_read=40)) is None


def test_the_warning_names_each_step_that_has_a_count_and_the_words_all_of_it_when_nothing_was_cut_there():
    cut = query_cut_of(QueryReading(query_tokens=700, embedder_read=510, reranker_read=64))

    assert cut is not None
    assert cut.model_dump(exclude={"warning"}) == {
        "query_tokens": 700, "embedder_read": 510, "reranker_read": 64, "keyword_read": None,
    }
    assert cut.warning == (
        "Your query is 700 tokens: vector search read the first 510 and the reranker at least the first 64. "
        "Use a short query (under ~50 words) and put the reason in query_context."
    )


def test_keyword_search_is_named_last_with_the_words_it_read_and_never_makes_a_cut_by_itself():
    with_keywords = query_cut_of(QueryReading(query_tokens=700, embedder_read=510, reranker_read=64, keyword_read=300))
    only_keywords_differ = QueryReading(query_tokens=100, embedder_read=100, reranker_read=100, keyword_read=40)

    assert with_keywords is not None
    assert with_keywords.warning == (
        "Your query is 700 tokens: vector search read the first 510, the reranker at least the first 64 and keyword search "
        "all 300 words. Use a short query (under ~50 words) and put the reason in query_context."
    )
    assert query_cut_of(only_keywords_differ) is None


async def test_with_the_keyword_leg_off_nothing_is_said_of_it(seeded, monkeypatch):
    service, tenant = seeded
    monkeypatch.setattr(settings, "LEXICAL_SEARCH_ENABLED", False)

    result = await service.query_memory(tenant, asked(a_query(700)))

    assert result.query_cut is not None
    assert result.query_cut.keyword_read is None
    assert result.query_cut.warning.startswith(
        "Your query is 700 tokens: vector search read the first 510 and the reranker at least the first 62. ",
    )


# ---- A reranker whose tokenizer is not the embedder's (XLM-RoBERTa) ------------------------------------------------------------
XLMR_LIMIT = 444  # 512 - 64 - 4 special tokens of its pair


@pytest.fixture
async def seeded_xlmr(xlmr_ranked_memory_repository, xlmr_reranker):
    """A tenant with a memory at the size limit of the XLM-RoBERTa reranker and two small ones (a search with k=2 reranks all three)."""
    repo, tenant = xlmr_ranked_memory_repository, uuid4()
    await repo.create_memory(tenant, memory_with_tokens(TokenizerCounter(xlmr_reranker._tokenizer), XLMR_LIMIT, title="Largest"))
    for name in ("Small one", "Small two"):
        await repo.create_memory(tenant, MemoryCreate(
            title=name, content="A short note about the cache", context="Small", keywords=["cache"], tags=["note"],
        ))
    return MemoryService(repo), tenant


async def test_the_xlmr_reranker_leaves_the_reserved_room_to_the_query_and_a_long_query_reports_what_it_read(seeded_xlmr):
    service, tenant = seeded_xlmr

    result = await service.query_memory(tenant, asked(a_query(700)))

    assert result.query_cut == QueryCut(
        query_tokens=700,
        embedder_read=510,
        reranker_read=61,  # 512 - 4 - 444 = 64 tokens of the side, less the three of "query:" in this tokenizer ("que", "ry", ":")
        keyword_read=700,
        warning=(
            "Your query is 700 tokens: vector search read the first 510, the reranker at least the first 61 and keyword "
            "search all 700 words. "
            "Use a short query (under ~50 words) and put the reason in query_context."
        ),
    )


async def test_the_prefix_of_the_reason_is_counted_in_the_tokens_of_the_reranker_that_reads_it(seeded_xlmr):
    service, tenant = seeded_xlmr

    with_reason = (await service.memory_repo.search_scored(tenant, a_query(700), "why I ask", 2, None, None, None)).reading
    without = (await service.memory_repo.search_scored(tenant, a_query(700), "", 2, None, None, None)).reading

    assert with_reason is not None
    assert without is not None
    assert with_reason.reranker_read == 64 - 3  # "query:" is three tokens of this tokenizer, the embedder's makes it two
    assert without.reranker_read == 64


async def test_what_the_reranker_read_is_counted_in_the_tokens_of_the_query_not_in_its_own(seeded_xlmr):
    service, tenant = seeded_xlmr
    chinese = "你好世界这是一个测试" * 20  # 200 tokens for the embedder (one a character), 81 for this reranker
    accents = "naïve café résumé " * 30  # 90 tokens for the embedder, which drops the accents, 150 for this reranker

    readings = {
        name: (await service.memory_repo.search_scored(tenant, query, context, 2, None, None, None)).reading
        for name, query, context in [
            ("chinese", chinese, "why I ask"), ("chinese alone", chinese, ""),
            ("accents", accents, "why I ask"), ("accents alone", accents, ""),
        ]
    }

    assert [(r.query_tokens, r.embedder_read, r.reranker_read) for r in readings.values()] == [
        (200, 200, 150),  # 61 tokens of the reranker are about 150 of the embedder's: not 61, which is how the reranker counts
        (200, 200, 158),
        (90, 90, 37),  # and the reranker cut a query that is shorter for the embedder than the room it leaves
        (90, 90, 38),
    ]
    result = await service.query_memory(tenant, asked(accents))
    assert result.query_cut is not None
    assert result.query_cut.warning.startswith(
        "Your query is 90 tokens: vector search read all of it, the reranker at least the first 37 and keyword search all 90 words. ",
    )


async def test_a_query_the_xlmr_reranker_reads_whole_is_not_reported_though_it_has_more_tokens_for_the_embedder(seeded_xlmr):
    service, tenant = seeded_xlmr
    chinese = "你好世界这是一个测试" * 5  # 50 tokens for the embedder, 21 for the reranker: the room it leaves holds them

    reading = (await service.memory_repo.search_scored(tenant, chinese, "", 2, None, None, None)).reading
    result = await service.query_memory(tenant, asked(chinese, context="reason"))

    assert reading == QueryReading(query_tokens=50, embedder_read=50, reranker_read=50, keyword_read=1)
    assert result.query_cut is None
