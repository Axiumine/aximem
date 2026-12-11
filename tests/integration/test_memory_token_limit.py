# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""A memory the models cannot read in full is refused, so that every word that is stored can be found.

Each local model counts the text it really reads, with its own tokenizer, against what it leaves. The embedder counts the
embedding text against its window less the special tokens of a single text (512 - 2 = 510). A local reranker counts the
labelled text it reads beside the query against 512 - the reserved query - the special tokens of its own pair: 445 for a BERT
model (the default MiniLM), 444 for XLM-RoBERTa (``BAAI/bge-reranker-base``). A model whose tokenizer the server does not hold
(a remote provider, reranking off) has no count, and with neither there is no token limit at all. The number a client is told
is the one these checks use: ``size_limit()`` is read from the very views that are counted. The node, the embedder and the
rerankers are the real ones.
"""
import random
from uuid import uuid4

import numpy as np
import pytest

from app.config.settings import settings
from app.exceptions import MemoryTooLongError
from app.models.memory_models import MemoryCreate, MemoryUpdate
from app.repositories.embeddings.model_profile import ModelProfile
from app.repositories.embeddings.reranker_adapter import HttpRerankAdapter
from app.utils.embedding_helpers import (
    build_contextual_query,
    build_embedding_text,
    build_memory_text,
)
from app.utils.token_window import (
    EMBEDDER,
    MODEL_WINDOW,
    PAIR_SPECIAL_TOKENS,
    RERANKER,
    MemorySizeLimit,
    memory_token_limit,
)
from tests.embedding_doubles import DelegatingEmbedder
from tests.embedding_provider_server import FakeEmbeddingProvider, adapter_for
from tests.memory_writes_support import build_world, made, stored_point
from tests.token_limit_support import (
    TokenizerCounter,
    embedding_text_with_tokens,
    memory_with_tokens,
    tokens_of,
    words,
)

LIMIT = 445  # the default models: 512 - 64 reserved for the query - 3 special tokens of the pair
EMBEDDER_LIMIT = 510  # 512 - 2 special tokens around a single text


@pytest.fixture
async def world(isolated_stack, embedding_spy, tensorrt_reranker, monkeypatch):
    """The default setup (bge-small embedder, MiniLM reranker) on a repository of its own: repository, stack, tenant, spy, embedder."""
    monkeypatch.setattr(settings, "RERANKING_ENABLED", True)
    return build_world(isolated_stack, embedding_spy, tensorrt_reranker)


@pytest.fixture
async def embedder_world(isolated_stack, embedding_spy, monkeypatch):
    """The embedder alone (reranking off): the same, with no reranker attached."""
    monkeypatch.setattr(settings, "RERANKING_ENABLED", False)
    return build_world(isolated_stack, embedding_spy)


# ---- The default setup: the reranker's limit decides, and it is the number the server tells ---------------------------------
async def test_the_default_models_enforce_the_number_they_advertise(world):
    repo, _, _, _, _ = world

    assert repo.size_limit() == MemorySizeLimit(embedder=EMBEDDER_LIMIT, reranker=LIMIT)
    assert repo.size_limit().decisive == (RERANKER, LIMIT)  # the number a client is told: the reranker's


async def test_a_memory_at_the_advertised_limit_is_stored_and_one_token_over_is_refused_with_the_count(world):
    repo, _, tenant, spy, embedder = world
    _, advertised = repo.size_limit().decisive
    at_the_limit = memory_with_tokens(embedder.real, advertised)
    over = memory_with_tokens(embedder.real, advertised + 1)

    stored = await repo.create_memory(tenant, at_the_limit)
    embedder.generate_embedding.reset_mock()
    spy.calls.clear()
    with pytest.raises(MemoryTooLongError) as refused:
        await repo.create_memory(tenant, over)

    assert advertised == LIMIT
    assert stored.content == at_the_limit.content
    assert (refused.value.tokens, refused.value.limit, refused.value.model) == (LIMIT + 1, LIMIT, RERANKER)
    assert str(refused.value).startswith(
        f"This memory is {LIMIT + 1} tokens counted with the reranker's tokenizer, the limit is {LIMIT}:",
    )
    embedder.generate_embedding.assert_not_called()  # refused before any GPU work
    assert made(spy.calls, "insert") == []  # and before any write


async def test_the_labelled_text_the_reranker_reads_is_the_one_that_counts(world):
    repo, _, tenant, _, embedder = world
    over = memory_with_tokens(embedder.real, LIMIT + 1)
    embedding_tokens, memory_tokens = embedder.real.count_tokens([build_embedding_text(over), build_memory_text(over)])

    with pytest.raises(MemoryTooLongError) as refused:
        await repo.create_memory(tenant, over)

    assert embedding_tokens <= LIMIT < memory_tokens  # the embedding text alone would have fitted: the labels tip it over
    assert refused.value.tokens == memory_tokens


@pytest.mark.parametrize(("reserve", "limit"), [(0, 509), (64, 445), (200, 309)])
async def test_the_limit_follows_the_reserved_query_setting(world, monkeypatch, reserve, limit):
    repo, _, tenant, _, embedder = world
    monkeypatch.setattr(settings, "MEMORY_QUERY_RESERVED_TOKENS", reserve)

    await repo.create_memory(tenant, memory_with_tokens(embedder.real, limit - 1))
    with pytest.raises(MemoryTooLongError) as refused:
        await repo.create_memory(tenant, memory_with_tokens(embedder.real, limit + 1))

    assert memory_token_limit(MODEL_WINDOW, reserve) == limit
    assert repo.size_limit().reranker == limit
    assert repo.size_limit().embedder == EMBEDDER_LIMIT  # the embedder has no query beside its text: the reserve is not its concern
    assert (refused.value.tokens, refused.value.limit) == (limit + 1, limit)


async def test_an_edit_that_pushes_the_text_over_the_limit_is_refused_and_changes_nothing(world):
    repo, _, tenant, spy, embedder = world
    original = await repo.create_memory(tenant, memory_with_tokens(embedder.real, LIMIT))
    before = await stored_point(repo, tenant, original.id)
    embedder.generate_embedding.reset_mock()
    spy.calls.clear()

    with pytest.raises(MemoryTooLongError) as refused:
        await repo.update_memory(tenant, original.id, MemoryUpdate(content=original.content + " ok"))

    assert (refused.value.tokens, refused.value.limit, refused.value.model) == (LIMIT + 1, LIMIT, RERANKER)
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


# ---- The default models: moving the embedder's check from 445 to 510 changes no outcome ----------------------------------------
# The embedder used to be held to the reranker's 445 on both texts. It is now held to its own 510 on the embedding text alone.
# That cannot change a result while the labelled text the reranker reads is never shorter than the embedding text, because the
# reranker's limit (445) is then reached first: if the embedding text is over 510 the labelled text is too, and a memory over 445
# is refused by the reranker's view whatever the embedder's says, with the same count and limit as before. The inequality holds
# because the two texts differ only in white space, the labels and the commas between keywords and tags, and a WordPiece
# tokenizer splits on white space and punctuation: every field is tokenized apart from its neighbours, so the labelled text only
# adds tokens. The tests below check it on random memories and extremes, then sweep memories across both limits for the outcome.
FRAGMENTS = [
    "cache", "db2", "#2335", "v1.2.3", "snake_case_name", "kebab-case-name", "C++", "HTTP/2", "foo.bar(baz)", "naïve café",
    "日本語のメモ", "你好世界", "😀", "https://example.com/a?b=c&d=e", "x" * 40, "[SEP]", "[CLS]", "a,b;c", "...", "ÅÄÖ", "ß",
    "O'Neil", "3.14159", "key=value", "@mention", "tab\tseparated", "line\nbreak",
]


def a_random_memory(rng: random.Random) -> MemoryCreate:
    """A valid memory of random fields: punctuation, accents, scripts, emoji, brackets that look like special tokens, empty and long."""
    def text(low: int, high: int) -> str:
        return " ".join(rng.choice(FRAGMENTS) for _ in range(rng.randint(low, high)))

    def names(maximum: int) -> list[str]:
        return [rng.choice(FRAGMENTS).replace("\n", " ").replace("\t", " ").strip() or "k" for _ in range(rng.randint(0, maximum))]

    return MemoryCreate(
        title=text(1, 6)[:200] or "t",
        content=text(1, 40)[:2000] or "c",
        context=text(0, 12)[:500],
        keywords=names(10),
        tags=names(10),
        importance=5,
    )


def test_the_labelled_text_is_never_shorter_than_the_embedding_text_in_tokens(tensorrt_embedder, tensorrt_reranker):
    rng = random.Random(20261208)
    embedder, reranker = tensorrt_embedder, TokenizerCounter(tensorrt_reranker._tokenizer)
    shapes = [a_random_memory(rng) for _ in range(400)] + [
        MemoryCreate(title="t", content="c", context="", keywords=[], tags=[], importance=5),  # the fewest fields
        MemoryCreate(title="T" * 200, content="c" * 2000, context="x" * 500, keywords=["k"] * 10, tags=["t"] * 10, importance=5),
    ]

    for memory in shapes:
        embedding_text, memory_text = build_embedding_text(memory), build_memory_text(memory)
        assert embedder.count_tokens([memory_text])[0] >= embedder.count_tokens([embedding_text])[0]
        assert reranker.count_tokens([memory_text])[0] >= reranker.count_tokens([embedding_text])[0]


def test_the_default_models_vocabulary_is_shared_so_both_count_a_memory_alike(tensorrt_embedder, tensorrt_reranker):
    rng = random.Random(7)
    reranker = TokenizerCounter(tensorrt_reranker._tokenizer)

    for memory in (a_random_memory(rng) for _ in range(100)):
        texts = [build_embedding_text(memory), build_memory_text(memory)]
        assert tensorrt_embedder.count_tokens(texts) == reranker.count_tokens(texts)


SHAPES = [
    {},  # a short title, context, one keyword and one tag
    {"title": "A rather long title about the deployment of the cache " * 3, "context": "Because the nightly job failed " * 6},
    {"keywords": [f"keyword{n}" for n in range(10)], "tags": [f"tag-{n}" for n in range(10)]},  # a lot of the memory is labels
    {"context": "", "keywords": [], "tags": []},  # the fewest fields
]


@pytest.mark.parametrize("shape", SHAPES, ids=["plain", "long-title", "many-labels", "bare"])
async def test_with_the_default_models_every_outcome_is_the_one_the_old_check_gave(world, shape):
    repo, _, _, _, embedder = world
    counter = embedder.real
    asked = 0

    for target in [*range(LIMIT - 12, LIMIT + 13), *range(EMBEDDER_LIMIT - 12, EMBEDDER_LIMIT + 13)]:
        memory = memory_with_tokens(counter, target, **shape)
        embedding_tokens, memory_tokens = counter.count_tokens([build_embedding_text(memory), build_memory_text(memory)])
        old_tokens = max(embedding_tokens, memory_tokens)  # how the check counted: the longer of the two texts
        refused_before = old_tokens > memory_token_limit(MODEL_WINDOW, settings.MEMORY_QUERY_RESERVED_TOKENS)

        try:
            repo._ensure_fits(memory)
            refused_now, reported = False, None
        except MemoryTooLongError as error:
            refused_now, reported = True, (error.tokens, error.limit, error.model)
        asked += 1

        assert embedding_tokens <= memory_tokens  # the labels only add: the embedder is never the first to be over
        assert refused_now == refused_before == (target > LIMIT)
        assert reported == ((old_tokens, LIMIT, RERANKER) if refused_before else None)  # the same count and the same limit
    assert asked == 50


# ---- The embedder alone (reranking off): its own window of 510 on the embedding text ------------------------------------------
async def test_the_embedder_alone_enforces_and_advertises_its_own_window_of_510(embedder_world):
    repo, _, _, _, embedder = embedder_world

    assert repo.size_limit() == MemorySizeLimit(embedder=EMBEDDER_LIMIT, reranker=None)
    assert repo.size_limit().decisive == (EMBEDDER, EMBEDDER_LIMIT)
    assert embedder.real.text_special_tokens == 2


async def test_with_no_reranker_an_embedding_text_at_510_is_stored_and_one_token_over_is_refused_by_the_embedder(embedder_world):
    repo, _, tenant, spy, embedder = embedder_world
    at_the_limit = embedding_text_with_tokens(embedder.real, EMBEDDER_LIMIT)
    over = embedding_text_with_tokens(embedder.real, EMBEDDER_LIMIT + 1)

    stored = await repo.create_memory(tenant, at_the_limit)
    embedder.generate_embedding.reset_mock()
    spy.calls.clear()
    with pytest.raises(MemoryTooLongError) as refused:
        await repo.create_memory(tenant, over)

    assert stored.content == at_the_limit.content
    assert tokens_of(embedder.real, at_the_limit) > LIMIT  # the labelled text is over what a reranker would allow: there is none
    assert (refused.value.tokens, refused.value.limit, refused.value.model) == (EMBEDDER_LIMIT + 1, EMBEDDER_LIMIT, EMBEDDER)
    assert str(refused.value).startswith(
        f"This memory is {EMBEDDER_LIMIT + 1} tokens counted with the embedder's tokenizer, the limit is {EMBEDDER_LIMIT}:",
    )
    embedder.generate_embedding.assert_not_called()
    assert made(spy.calls, "insert") == []


async def test_the_embedder_counts_the_embedding_text_and_not_the_labelled_one(embedder_world):
    repo, _, _, _, embedder = embedder_world
    memory = embedding_text_with_tokens(embedder.real, EMBEDDER_LIMIT)

    repo._ensure_fits(memory)

    embedding_tokens, memory_tokens = embedder.real.count_tokens([build_embedding_text(memory), build_memory_text(memory)])
    assert embedding_tokens == EMBEDDER_LIMIT < memory_tokens  # the labels are the reranker's: no one reads them here
    assert repo.token_counter.count_tokens.call_args.args == ([build_embedding_text(memory)],)  # the one text counted


async def test_a_remote_reranker_has_no_tokenizer_here_so_the_embedders_window_is_the_limit(isolated_stack, embedding_spy, monkeypatch):
    monkeypatch.setattr(settings, "RERANKING_ENABLED", True)
    monkeypatch.setattr(settings, "RERANKING_URL", "http://127.0.0.1:9/v1/rerank")  # never called: nothing is searched here
    repo = isolated_stack.memory_repository(embedding_spy, HttpRerankAdapter())

    assert repo.pair_window is None
    assert repo.size_limit() == MemorySizeLimit(embedder=EMBEDDER_LIMIT, reranker=None, uncounted=(RERANKER,))
    repo._ensure_fits(embedding_text_with_tokens(embedding_spy.real, EMBEDDER_LIMIT))
    with pytest.raises(MemoryTooLongError) as refused:
        repo._ensure_fits(embedding_text_with_tokens(embedding_spy.real, EMBEDDER_LIMIT + 1))
    assert refused.value.model == EMBEDDER


# ---- No tokenizer here at all (a remote embedder, reranking off or remote): only the character limits apply ------------------
async def test_a_remote_embedder_with_no_reranker_has_no_token_limit(isolated_stack, tensorrt_embedder, monkeypatch):
    monkeypatch.setattr(settings, "RERANKING_ENABLED", False)
    remote_like = DelegatingEmbedder(tensorrt_embedder)  # a remote provider has no count_tokens
    repo = isolated_stack.memory_repository(remote_like)
    over = memory_with_tokens(tensorrt_embedder, LIMIT + 60)

    stored = await repo.create_memory(uuid4(), over)

    assert repo.token_counter is None
    assert repo.size_limit() == MemorySizeLimit(uncounted=(EMBEDDER,))
    assert repo.size_limit().decisive is None
    assert stored.content == over.content  # only the character limits of the request model apply to it


async def test_a_real_remote_embedder_and_a_remote_reranker_have_no_token_limit(isolated_stack, monkeypatch):
    monkeypatch.setattr(settings, "RERANKING_URL", "http://127.0.0.1:9/v1/rerank")
    with FakeEmbeddingProvider([0.25] * settings.EMBEDDING_DIMENSIONS) as provider:
        remote_embedder = adapter_for("Ollama", provider, monkeypatch)
        repo = isolated_stack.memory_repository(remote_embedder, HttpRerankAdapter())
        long_memory = MemoryCreate(
            title="Remote", content=words(600), context="No tokenizer here", keywords=["k"], tags=["t"], importance=5,
        )

        stored = await repo.create_memory(uuid4(), long_memory)

    assert (repo.token_counter, repo.pair_window) == (None, None)
    assert repo.size_limit() == MemorySizeLimit(uncounted=(EMBEDDER, RERANKER))
    assert stored.content == long_memory.content


async def test_a_local_reranker_alone_still_holds_a_memory_to_its_own_limit(
    isolated_stack, tensorrt_embedder, tensorrt_reranker, monkeypatch,
):
    monkeypatch.setattr(settings, "RERANKING_ENABLED", True)
    repo = isolated_stack.memory_repository(DelegatingEmbedder(tensorrt_embedder), tensorrt_reranker)

    stored = await repo.create_memory(uuid4(), memory_with_tokens(tensorrt_embedder, LIMIT))
    with pytest.raises(MemoryTooLongError) as refused:
        await repo.create_memory(uuid4(), memory_with_tokens(tensorrt_embedder, LIMIT + 1))

    assert repo.size_limit() == MemorySizeLimit(embedder=None, reranker=LIMIT, uncounted=(EMBEDDER,))
    assert stored.id is not None
    assert (refused.value.tokens, refused.value.limit, refused.value.model) == (LIMIT + 1, LIMIT, RERANKER)


# ---- A reranker whose tokenizer is not the embedder's (XLM-RoBERTa: four special tokens in a pair, its own count) ----------------
XLMR_LIMIT = 444  # 512 - 64 - 4


@pytest.fixture
async def xlmr_world(isolated_stack, tensorrt_embedder, xlmr_reranker, monkeypatch):
    """A repository on collections of its own with the real embedder and the real XLM-RoBERTa reranker; its tenant, the two counters."""
    monkeypatch.setattr(settings, "RERANKING_ENABLED", True)
    repo = isolated_stack.memory_repository(tensorrt_embedder, xlmr_reranker)
    return repo, uuid4(), tensorrt_embedder, TokenizerCounter(xlmr_reranker._tokenizer)


async def test_the_xlmr_setup_enforces_and_advertises_the_rerankers_444(xlmr_world):
    repo, _, _, _ = xlmr_world

    assert repo.size_limit() == MemorySizeLimit(embedder=EMBEDDER_LIMIT, reranker=XLMR_LIMIT)
    assert repo.size_limit().decisive == (RERANKER, XLMR_LIMIT)


async def test_a_memory_at_the_advertised_limit_is_stored_and_one_token_over_is_refused_with_the_xlmr_count(xlmr_world):
    repo, tenant, embedder, xlmr = xlmr_world
    _, advertised = repo.size_limit().decisive
    fits = memory_with_tokens(xlmr, advertised)
    over = memory_with_tokens(xlmr, advertised + 1)

    stored = await repo.create_memory(tenant, fits)
    with pytest.raises(MemoryTooLongError) as refused:
        await repo.create_memory(tenant, over)

    assert advertised == XLMR_LIMIT
    assert stored.content == fits.content
    assert tokens_of(embedder, over, build_embedding_text) <= EMBEDDER_LIMIT  # the embedder reads this memory in full, the reranker not
    assert (refused.value.tokens, refused.value.limit, refused.value.model) == (XLMR_LIMIT + 1, XLMR_LIMIT, RERANKER)
    assert str(refused.value).startswith(
        f"This memory is {XLMR_LIMIT + 1} tokens counted with the reranker's tokenizer, the limit is {XLMR_LIMIT}:",
    )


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

    assert memory_token_limit(MODEL_WINDOW, 200, 4) == 308
    assert repo.size_limit().reranker == 308
    assert (refused.value.tokens, refused.value.limit) == (309, 308)


def chinese(characters: int) -> MemoryCreate:
    return MemoryCreate(
        title="Limit", content="你好世界这是一个测试" * (characters // 10), context="Boundary", keywords=["k"], tags=["t"], importance=5,
    )


async def test_a_memory_the_xlmr_reranker_counts_short_is_held_to_the_embedders_own_window_of_510(xlmr_world):
    repo, tenant, embedder, xlmr = xlmr_world
    over = chinese(520)
    embedder_tokens, xlmr_tokens = tokens_of(embedder, over, build_embedding_text), tokens_of(xlmr, over)

    with pytest.raises(MemoryTooLongError) as refused:
        await repo.create_memory(tenant, over)

    assert xlmr_tokens < XLMR_LIMIT < EMBEDDER_LIMIT < embedder_tokens  # one token a character for the embedder, half that for the reranker
    assert (refused.value.tokens, refused.value.limit, refused.value.model) == (embedder_tokens, EMBEDDER_LIMIT, EMBEDDER)
    assert str(refused.value).startswith(
        f"This memory is {embedder_tokens} tokens counted with the embedder's tokenizer, the limit is {EMBEDDER_LIMIT}:",
    )


async def test_a_memory_the_embedder_counts_above_445_but_within_510_is_stored_when_the_xlmr_reranker_reads_it_whole(xlmr_world):
    repo, tenant, embedder, xlmr = xlmr_world
    fits = chinese(470)  # the embedder counts it longer than the old 445 and shorter than its own 510; the reranker, half that
    embedder_tokens, xlmr_tokens = tokens_of(embedder, fits, build_embedding_text), tokens_of(xlmr, fits)

    stored = await repo.create_memory(tenant, fits)

    assert LIMIT < embedder_tokens <= EMBEDDER_LIMIT
    assert xlmr_tokens <= XLMR_LIMIT
    assert stored.content == fits.content  # the old check refused it for a count of the embedder's that no model needed


async def test_the_default_reranker_changes_nothing_for_a_bert_pair(isolated_stack, tensorrt_embedder, tensorrt_reranker, monkeypatch):
    monkeypatch.setattr(settings, "RERANKING_ENABLED", True)
    repo, tenant = isolated_stack.memory_repository(tensorrt_embedder, tensorrt_reranker), uuid4()

    await repo.create_memory(tenant, memory_with_tokens(tensorrt_embedder, LIMIT))
    with pytest.raises(MemoryTooLongError) as refused:
        await repo.create_memory(tenant, memory_with_tokens(tensorrt_embedder, LIMIT + 1))

    assert tensorrt_reranker.pair_special_tokens == PAIR_SPECIAL_TOKENS == 3
    assert (refused.value.tokens, refused.value.limit) == (LIMIT + 1, LIMIT)


# ---- Which view is refused, and which is reported: the counters of the repository replaced by known counts ------------------
class Counts:
    """A tokenizer that holds the counts the test says, in the order the repository asks for them."""

    def __init__(self, counts, **special_tokens):
        self.counts = counts
        self.asked = []
        for name, value in special_tokens.items():
            setattr(self, name, value)

    def count_tokens(self, texts):
        self.asked.append(list(texts))
        return self.counts[: len(texts)]


A_MEMORY = MemoryCreate(title="Views", content="what each model reads", context="Counting", keywords=["k"], tags=["t"], importance=5)


@pytest.fixture
async def counted(isolated_stack, tensorrt_embedder, xlmr_reranker):
    """A repository whose counters a test replaces: (embedder count, reranker count, special tokens of each) -> the repository."""
    def build(embedder_count, reranker_count, text_specials=2, pair_specials=4):
        repo = isolated_stack.memory_repository(tensorrt_embedder, xlmr_reranker)
        repo.token_counter = None if embedder_count is None else Counts(
            [embedder_count], text_special_tokens=text_specials, profile=ModelProfile(repository="counted"),
        )
        repo.pair_window = None if reranker_count is None else Counts(
            [reranker_count], pair_special_tokens=pair_specials, window=MODEL_WINDOW,
        )
        return repo

    return build


@pytest.mark.parametrize(("embedder", "reranker", "specials", "reported"), [
    (100, 444, (2, 4), None),  # every view fits its own limit
    (510, 100, (2, 4), None),  # the embedder's own limit is 510
    (100, 445, (2, 4), (445, 444, RERANKER)),  # only the reranker's view is over: its limit has four special tokens
    (100, 446, (2, 3), (446, 445, RERANKER)),  # a BERT reranker: three
    (511, 100, (2, 4), (511, 510, EMBEDDER)),  # only the embedder's text is over
    (600, 100, (3, 4), (600, 509, EMBEDDER)),  # an embedder whose tokenizer adds three
    (100, 500, (2, 5), (500, 443, RERANKER)),  # any number of special tokens
    (520, 460, (2, 4), (460, 444, RERANKER)),  # both are over: the one that goes further over its limit is reported (16 over 10)
    (540, 460, (2, 4), (540, 510, EMBEDDER)),  # (30 over 16)
    (520, 454, (2, 4), (520, 510, EMBEDDER)),  # the same number over: the embedder's, the first
])
async def test_the_view_that_goes_furthest_over_its_limit_is_the_one_refused_and_reported(counted, embedder, reranker, specials, reported):
    repo = counted(embedder, reranker, *specials)

    if reported is None:
        repo._ensure_fits(A_MEMORY)
    else:
        with pytest.raises(MemoryTooLongError) as refused:
            repo._ensure_fits(A_MEMORY)
        assert (refused.value.tokens, refused.value.limit, refused.value.model) == reported


async def test_each_model_counts_the_one_text_it_reads(counted):
    repo = counted(10, 30)

    repo._ensure_fits(A_MEMORY)

    assert repo.token_counter.asked == [[build_embedding_text(A_MEMORY)]]
    assert repo.pair_window.asked == [[build_memory_text(A_MEMORY)]]


async def test_a_reranker_that_cannot_count_leaves_only_the_embedder_view(counted):
    repo = counted(511, None)

    with pytest.raises(MemoryTooLongError) as refused:
        repo._ensure_fits(A_MEMORY)

    assert repo.size_limit() == MemorySizeLimit(embedder=510, uncounted=(RERANKER,))
    assert (refused.value.tokens, refused.value.limit, refused.value.model) == (511, 510, EMBEDDER)


async def test_an_embedder_that_cannot_count_leaves_the_reranker_view_alone(counted, monkeypatch):
    repo = counted(None, 446)
    monkeypatch.setattr(settings, "MEMORY_QUERY_RESERVED_TOKENS", 0)

    repo._ensure_fits(A_MEMORY)  # 512 - 0 - 4 = 508
    with pytest.raises(MemoryTooLongError) as refused:
        counted(None, 509)._ensure_fits(A_MEMORY)

    assert repo.size_limit() == MemorySizeLimit(reranker=508, uncounted=(EMBEDDER,))
    assert (refused.value.tokens, refused.value.limit, refused.value.model) == (509, 508, RERANKER)


async def test_nothing_is_counted_or_refused_when_neither_model_has_a_tokenizer_here(counted):
    repo = counted(None, None)

    repo._ensure_fits(A_MEMORY)

    assert repo.size_views() == []
    assert repo.size_limit() == MemorySizeLimit(uncounted=(EMBEDDER, RERANKER))


async def test_a_refusal_is_counted_once_for_the_metrics(counted):
    repo = counted(100, 446, 2, 3)
    refused = []
    repo.metrics = type("Metrics", (), {"memory_refused": lambda self: refused.append(True)})()

    with pytest.raises(MemoryTooLongError):
        repo._ensure_fits(A_MEMORY)
    repo.pair_window.counts = [100]
    repo._ensure_fits(A_MEMORY)

    assert refused == [True]
