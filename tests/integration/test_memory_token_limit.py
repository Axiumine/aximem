# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""A memory the models cannot read in full is refused, so that every word that is stored can be found.

The size is counted with the embedder's own tokenizer on the longer of the two views of a memory (the text the embedder
reads and the labelled text the reranker reads), against 512 - the reserved query - 3 special tokens = 445. The node, the
embedder and the reranker are the real ones.
"""
from uuid import uuid4

import numpy as np
import pytest

from app.config.settings import settings
from app.exceptions import MemoryTooLongError
from app.models.memory_models import MemoryUpdate
from app.utils.embedding_helpers import (
    build_contextual_query,
    build_embedding_text,
    build_memory_text,
)
from app.utils.token_window import MODEL_WINDOW, memory_token_limit
from tests.embedding_doubles import DelegatingEmbedder
from tests.memory_writes_support import build_world, made, stored_point
from tests.token_limit_support import memory_with_tokens, tokens_of, words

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
