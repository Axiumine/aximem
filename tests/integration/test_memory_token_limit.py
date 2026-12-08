# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""A memory the models cannot read in full is refused, so that every word that is stored can be found.

The size is counted with the embedder's own tokenizer on the longer of the two views of a memory (the text the embedder
reads and the labelled text the reranker reads), against 512 - the reserved query - 3 special tokens = 445. A local reranker
with another tokenizer (XLM-RoBERTa) counts the labelled text again with its own tokenizer, against 512 - the reserved query -
the special tokens of its own pair (4) = 444. The node, the embedder and the rerankers are the real ones.
"""
from uuid import uuid4

import numpy as np
import pytest

from app.config.settings import settings
from app.exceptions import MemoryTooLongError
from app.models.memory_models import MemoryCreate, MemoryUpdate
from app.utils.embedding_helpers import (
    build_contextual_query,
    build_embedding_text,
    build_memory_text,
)
from app.utils.token_window import MODEL_WINDOW, PAIR_SPECIAL_TOKENS, memory_token_limit
from tests.embedding_doubles import DelegatingEmbedder
from tests.memory_writes_support import build_world, made, stored_point
from tests.token_limit_support import (
    TokenizerCounter,
    memory_with_tokens,
    tokens_of,
    words,
)

LIMIT = 445


@pytest.fixture
async def world(isolated_stack, embedding_spy):
    return build_world(isolated_stack, embedding_spy)


async def test_a_memory_at_the_limit_is_stored_and_one_token_over_is_refused_with_the_count(world):
    repo, _, tenant, spy, embedder = world
    at_the_limit = memory_with_tokens(embedder.real, LIMIT)
    over = memory_with_tokens(embedder.real, LIMIT + 1)

    stored = await repo.create_memory(tenant, at_the_limit)
    embedder.generate_embedding.reset_mock()
    spy.calls.clear()
    with pytest.raises(MemoryTooLongError) as refused:
        await repo.create_memory(tenant, over)

    assert (stored.id, stored.content) == (stored.id, at_the_limit.content)
    assert (refused.value.tokens, refused.value.limit) == (LIMIT + 1, LIMIT)
    assert str(refused.value).startswith(f"This memory is {LIMIT + 1} tokens, the limit is {LIMIT}:")
    embedder.generate_embedding.assert_not_called()  # refused before any GPU work
    assert made(spy.calls, "insert") == []  # and before any write


async def test_the_longer_of_the_two_views_is_the_one_that_counts(world):
    repo, _, tenant, _, embedder = world
    over = memory_with_tokens(embedder.real, LIMIT + 1)
    embedding_tokens, memory_tokens = embedder.real.count_tokens([build_embedding_text(over), build_memory_text(over)])

    with pytest.raises(MemoryTooLongError) as refused:
        await repo.create_memory(tenant, over)

    assert embedding_tokens <= LIMIT < memory_tokens  # the embedder's text alone would have fitted: the labels tip it over
    assert refused.value.tokens == memory_tokens


@pytest.mark.parametrize(("reserve", "limit"), [(0, 509), (64, 445), (200, 309)])
async def test_the_limit_follows_the_reserved_query_setting(world, monkeypatch, reserve, limit):
    repo, _, tenant, _, embedder = world
    monkeypatch.setattr(settings, "MEMORY_QUERY_RESERVED_TOKENS", reserve)

    await repo.create_memory(tenant, memory_with_tokens(embedder.real, limit - 1))
    with pytest.raises(MemoryTooLongError) as refused:
        await repo.create_memory(tenant, memory_with_tokens(embedder.real, limit + 1))

    assert memory_token_limit(reserve) == limit
    assert (refused.value.tokens, refused.value.limit) == (limit + 1, limit)


async def test_an_embedder_whose_tokenizer_the_server_does_not_hold_has_no_token_limit(isolated_stack, tensorrt_embedder):
    remote_like = DelegatingEmbedder(tensorrt_embedder)  # a remote provider has no count_tokens
    repo = isolated_stack.memory_repository(remote_like)
    over = memory_with_tokens(tensorrt_embedder, LIMIT + 60)

    stored = await repo.create_memory(uuid4(), over)

    assert repo.token_counter is None
    assert stored.content == over.content  # only the character limits of the request model apply to it


async def test_an_edit_that_pushes_the_text_over_the_limit_is_refused_and_changes_nothing(world):
    repo, _, tenant, spy, embedder = world
    original = await repo.create_memory(tenant, memory_with_tokens(embedder.real, LIMIT))
    before = await stored_point(repo, tenant, original.id)
    embedder.generate_embedding.reset_mock()
    spy.calls.clear()

    with pytest.raises(MemoryTooLongError) as refused:
        await repo.update_memory(tenant, original.id, MemoryUpdate(content=original.content + " ok"))

    assert (refused.value.tokens, refused.value.limit) == (LIMIT + 1, LIMIT)
    embedder.generate_embedding.assert_not_called()
    assert made(spy.calls, "replace") == []
    after = await stored_point(repo, tenant, original.id)
    assert after.payload == before.payload
    assert after.vector == before.vector


async def test_an_edit_that_keeps_the_text_at_the_limit_is_stored(world):
    repo, _, tenant, _, embedder = world
    original = await repo.create_memory(tenant, memory_with_tokens(embedder.real, LIMIT - 5))
    longer = original.content + " " + words(5)

    edited = await repo.update_memory(tenant, original.id, MemoryUpdate(content=longer))

    assert edited.content == longer
    assert tokens_of(embedder.real, edited) == LIMIT


async def test_a_memory_stored_before_the_limit_stays_editable_for_everything_but_its_text(world, isolated_stack):
    repo, _, tenant, _, embedder = world
    uncounted = isolated_stack.memory_repository(DelegatingEmbedder(embedder.real))
    legacy = await uncounted.create_memory(tenant, memory_with_tokens(embedder.real, LIMIT + 40))
    embedder.generate_embedding.reset_mock()

    edited = await repo.update_memory(tenant, legacy.id, MemoryUpdate(importance=9, project="kept"))
    with pytest.raises(MemoryTooLongError) as still_too_long:
        await repo.update_memory(tenant, legacy.id, MemoryUpdate(title="A new title"))
    shortened = await repo.update_memory(tenant, legacy.id, MemoryUpdate(content=words(100)))

    assert (edited.importance, edited.project, edited.content) == (9, "kept", legacy.content)
    embedder.generate_embedding.assert_awaited_once()  # only the edit that made the text fit was embedded
    assert still_too_long.value.tokens > LIMIT
    assert tokens_of(embedder.real, shortened) <= LIMIT


async def test_an_edit_checks_the_text_it_will_store_once(world, monkeypatch):
    repo, _, tenant, _, embedder = world
    original = await repo.create_memory(tenant, memory_with_tokens(embedder.real, LIMIT - 5))
    checked = []
    real_check = repo._ensure_fits

    def noting(memory):
        checked.append(memory.content)
        real_check(memory)

    monkeypatch.setattr(repo, "_ensure_fits", noting)

    await repo.update_memory(tenant, original.id, MemoryUpdate(content=words(30)))

    assert checked == [words(30)]


async def test_a_memory_at_the_limit_keeps_every_token_in_both_models_beside_the_longest_allowed_query(
    tensorrt_embedder, tensorrt_reranker,
):
    memory = memory_with_tokens(tensorrt_embedder, LIMIT)
    embedding_text, memory_text = build_embedding_text(memory), build_memory_text(memory)
    query = ("find the cache host and its port " * 80)[: settings.MEMORY_QUERY_MAX_LENGTH]
    context = ("because the deploy failed overnight " * 80)[: settings.MEMORY_QUERY_CONTEXT_MAX_LENGTH]
    assert (len(query), len(context)) == (settings.MEMORY_QUERY_MAX_LENGTH, settings.MEMORY_QUERY_CONTEXT_MAX_LENGTH)
    side = build_contextual_query(query=query, context=context)

    embedded = tensorrt_embedder._tokenizer.encode(embedding_text)
    paired = tensorrt_reranker._tokenizer.encode(side, memory_text)

    memory_tokens_read = paired.sequence_ids.count(1)
    query_tokens_read = paired.sequence_ids.count(0)
    assert len(embedded.ids) == tensorrt_embedder.count_tokens([embedding_text])[0] + 2  # every token and the two specials
    assert len(embedded.ids) <= MODEL_WINDOW
    assert memory_tokens_read == tensorrt_embedder.count_tokens([memory_text])[0] == LIMIT  # the reranker reads the whole memory
    assert query_tokens_read == MODEL_WINDOW - 3 - LIMIT == 64  # and the query side gives way: it keeps the reserved room
    assert len(paired.ids) == MODEL_WINDOW

    # the end of the memory is read by both models: a change in its last words changes what each of them answers
    other_tail = memory.model_copy(update={"tags": ["z"]})
    [first, second] = tensorrt_embedder.embed([embedding_text, build_embedding_text(other_tail)])
    assert first != second
    scores = tensorrt_reranker.score(side, [memory_text, build_memory_text(other_tail)])
    assert scores[0] != scores[1]


async def test_the_reranker_still_scores_a_memory_over_the_window_instead_of_failing(tensorrt_reranker, tensorrt_embedder):
    legacy = memory_with_tokens(tensorrt_embedder, LIMIT + 120)  # stored before the limit existed
    short_query = "which host runs the cache"

    [score] = tensorrt_reranker.score(short_query, [build_memory_text(legacy)])

    assert np.isfinite(score)  # no room is left for the query, so the pair is cut the way it always was


# ---- A reranker whose tokenizer is not the embedder's (XLM-RoBERTa: four special tokens in a pair, its own count) ----------------
XLMR_LIMIT = 444  # 512 - 64 - 4


@pytest.fixture
async def xlmr_world(isolated_stack, tensorrt_embedder, xlmr_reranker, monkeypatch):
    """A repository on collections of its own with the real embedder and the real XLM-RoBERTa reranker; its tenant, the two counters."""
    monkeypatch.setattr(settings, "RERANKING_ENABLED", True)
    repo = isolated_stack.memory_repository(tensorrt_embedder, xlmr_reranker)
    return repo, uuid4(), tensorrt_embedder, TokenizerCounter(xlmr_reranker._tokenizer)


async def test_a_memory_the_embedder_reads_whole_but_the_xlmr_reranker_cannot_is_refused_with_the_reranker_count(xlmr_world):
    repo, tenant, embedder, xlmr = xlmr_world
    fits = memory_with_tokens(xlmr, XLMR_LIMIT)
    over = memory_with_tokens(xlmr, XLMR_LIMIT + 1)

    stored = await repo.create_memory(tenant, fits)
    with pytest.raises(MemoryTooLongError) as refused:
        await repo.create_memory(tenant, over)

    assert stored.content == fits.content
    assert tokens_of(embedder, over) <= LIMIT  # the embedder's views (445) are not over their limit: this memory fits them
    assert (refused.value.tokens, refused.value.limit) == (XLMR_LIMIT + 1, XLMR_LIMIT)
    assert str(refused.value).startswith(f"This memory is {XLMR_LIMIT + 1} tokens, the limit is {XLMR_LIMIT}:")


async def test_the_xlmr_reranker_keeps_the_reserved_room_for_the_query_beside_a_memory_at_its_limit(xlmr_world, xlmr_reranker):
    _, _, _, xlmr = xlmr_world
    memory_text = build_memory_text(memory_with_tokens(xlmr, XLMR_LIMIT))

    paired = xlmr_reranker._tokenizer.encode("find the cache host " * 100, memory_text)

    assert paired.sequence_ids.count(1) == XLMR_LIMIT  # the reranker reads the whole memory
    assert paired.sequence_ids.count(0) == MODEL_WINDOW - 4 - XLMR_LIMIT == settings.MEMORY_QUERY_RESERVED_TOKENS
    assert len(paired.ids) == MODEL_WINDOW


async def test_the_limit_of_the_xlmr_reranker_follows_the_reserved_query_setting(xlmr_world, monkeypatch):
    repo, tenant, _, xlmr = xlmr_world
    monkeypatch.setattr(settings, "MEMORY_QUERY_RESERVED_TOKENS", 200)

    await repo.create_memory(tenant, memory_with_tokens(xlmr, 308))
    with pytest.raises(MemoryTooLongError) as refused:
        await repo.create_memory(tenant, memory_with_tokens(xlmr, 309))

    assert memory_token_limit(200, 4) == 308
    assert (refused.value.tokens, refused.value.limit) == (309, 308)


async def test_a_memory_the_xlmr_reranker_counts_in_fewer_tokens_is_still_held_to_the_embedder_limit(xlmr_world):
    repo, tenant, embedder, xlmr = xlmr_world
    chinese = MemoryCreate(
        title="Limit", content="你好世界这是一个测试" * 45, context="Boundary", keywords=["k"], tags=["t"], importance=5,
    )
    embedder_tokens, xlmr_tokens = tokens_of(embedder, chinese), tokens_of(xlmr, chinese)

    with pytest.raises(MemoryTooLongError) as refused:
        await repo.create_memory(tenant, chinese)

    assert xlmr_tokens < XLMR_LIMIT < LIMIT < embedder_tokens  # one token a character for the embedder, half that for the reranker
    assert (refused.value.tokens, refused.value.limit) == (embedder_tokens, LIMIT)


async def test_the_default_reranker_changes_nothing_for_a_bert_pair(isolated_stack, tensorrt_embedder, tensorrt_reranker, monkeypatch):
    monkeypatch.setattr(settings, "RERANKING_ENABLED", True)
    repo, tenant = isolated_stack.memory_repository(tensorrt_embedder, tensorrt_reranker), uuid4()

    await repo.create_memory(tenant, memory_with_tokens(tensorrt_embedder, LIMIT))
    with pytest.raises(MemoryTooLongError) as refused:
        await repo.create_memory(tenant, memory_with_tokens(tensorrt_embedder, LIMIT + 1))

    assert tensorrt_reranker.pair_special_tokens == PAIR_SPECIAL_TOKENS == 3
    assert (refused.value.tokens, refused.value.limit) == (LIMIT + 1, LIMIT)


# ---- Which view is refused, and which is reported: the counters of the repository replaced by known counts ------------------------
class Counts:
    """A tokenizer that holds the counts the test says, in the order the repository asks for them."""

    def __init__(self, counts, pair_special_tokens=None):
        self.counts = counts
        self.asked = []
        if pair_special_tokens is not None:
            self.pair_special_tokens = pair_special_tokens

    def count_tokens(self, texts):
        self.asked.append(list(texts))
        return self.counts[: len(texts)]


A_MEMORY = MemoryCreate(title="Views", content="what each model reads", context="Counting", keywords=["k"], tags=["t"], importance=5)


@pytest.fixture
async def counted(isolated_stack, tensorrt_embedder, xlmr_reranker):
    """A repository whose counters a test replaces: (embedder counts, reranker counts, special tokens) -> the repository."""
    def build(embedder_counts, reranker_counts, specials=4):
        repo = isolated_stack.memory_repository(tensorrt_embedder, xlmr_reranker)
        repo.token_counter = None if embedder_counts is None else Counts(embedder_counts)
        repo.pair_window = None if reranker_counts is None else Counts(reranker_counts, specials)
        return repo

    return build


@pytest.mark.parametrize(("embedder", "reranker", "specials", "reported"), [
    ([100, 100], [444], 4, None),  # every view fits its own limit
    ([100, 445], [100], 4, None),
    ([100, 100], [445], 4, (445, 444)),  # only the reranker's view is over: its limit has four special tokens
    ([100, 100], [446], 3, (446, 445)),  # a BERT reranker: three
    ([100, 446], [100], 4, (446, 445)),  # only the embedder's text of the memory is over
    ([446, 100], [100], 4, (446, 445)),  # only the embedder's text of the embedding
    ([100, 446], [500], 4, (500, 444)),  # both are over: the one that goes furthest over its limit is reported
    ([100, 500], [446], 4, (500, 445)),
    ([100, 470], [470], 4, (470, 444)),  # the same count over two limits: the lower one is the one that is further over
    ([100, 100], [500], 5, (500, 443)),  # any number of special tokens
])
async def test_the_view_that_goes_furthest_over_its_limit_is_the_one_refused_and_reported(
    counted, embedder, reranker, specials, reported,
):
    repo = counted(embedder, reranker, specials)

    if reported is None:
        repo._ensure_fits(A_MEMORY)
    else:
        with pytest.raises(MemoryTooLongError) as refused:
            repo._ensure_fits(A_MEMORY)
        assert (refused.value.tokens, refused.value.limit) == reported


async def test_each_model_counts_the_text_it_reads(counted):
    repo = counted([10, 20], [30])

    repo._ensure_fits(A_MEMORY)

    assert repo.token_counter.asked == [[build_embedding_text(A_MEMORY), build_memory_text(A_MEMORY)]]
    assert repo.pair_window.asked == [[build_memory_text(A_MEMORY)]]


async def test_a_reranker_that_cannot_count_leaves_only_the_embedder_views(counted):
    repo = counted([100, 446], None)

    with pytest.raises(MemoryTooLongError) as refused:
        repo._ensure_fits(A_MEMORY)

    assert (refused.value.tokens, refused.value.limit) == (446, 445)


async def test_an_embedder_that_cannot_count_leaves_the_reranker_view_alone(counted, monkeypatch):
    repo = counted(None, [446])
    monkeypatch.setattr(settings, "MEMORY_QUERY_RESERVED_TOKENS", 0)

    repo._ensure_fits(A_MEMORY)  # 512 - 0 - 4 = 508
    with pytest.raises(MemoryTooLongError) as refused:
        counted(None, [509])._ensure_fits(A_MEMORY)

    assert (refused.value.tokens, refused.value.limit) == (509, 508)


async def test_nothing_is_counted_or_refused_when_neither_model_has_a_tokenizer_here(counted):
    counted(None, None)._ensure_fits(A_MEMORY)


async def test_a_refusal_is_counted_once_for_the_metrics(counted):
    repo = counted([100, 446], [100])
    refused = []
    repo.metrics = type("Metrics", (), {"memory_refused": lambda self: refused.append(True)})()

    with pytest.raises(MemoryTooLongError):
        repo._ensure_fits(A_MEMORY)
    repo.token_counter.counts = [1, 1]
    repo._ensure_fits(A_MEMORY)

    assert refused == [True]
