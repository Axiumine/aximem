# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The size a memory may have follows the window, the special tokens and the prefix of each model, not a constant of 512.

The embedder reads its window less the special tokens around a text and the tokens of the document prefix (``passage: `` for
e5, ``search_document: `` for nomic); the reranker reads its own window less the room kept for a query and the special tokens of
a pair, and has no prefix. A model with a longer window gives a longer limit and a shorter one a shorter limit, and the number a
client is told is the smaller of the limits the server holds. The tokenizers and the engines are the real ones: a model that
this machine has no engine of is the real embedder with the window and the prefixes that the model's profile would give
(``ProfiledEmbedder``), counted with the real tokenizer.
"""
import contextlib
import dataclasses
from uuid import uuid4

import pytest

from app.config.settings import settings
from app.exceptions import MemoryTooLongError
from app.repositories.embeddings import tensorrt_embedder as embedder_module
from app.repositories.embeddings import tensorrt_model
from app.repositories.embeddings.tensorrt_embedder import TensorRTEmbeddingsAdapter
from app.repositories.qdrant.memory_base import query_room
from app.routes.mcp.instructions import server_instructions
from app.utils.embedding_helpers import build_embedding_text, build_memory_text
from app.utils.token_window import EMBEDDER, RERANKER, MemorySizeLimit
from tests.embedding_doubles import ProfiledEmbedder, WindowedReranker
from tests.profile_files import BGE_FILES, E5_FILES, model_files
from tests.token_limit_support import memory_with_tokens

pytestmark = pytest.mark.gpu

BGE = "BAAI/bge-small-en-v1.5"
E5 = "intfloat/e5-small-v2"  # its ONNX graph comes from the Xenova mirror
# (model, window, document prefix, the tokens of that prefix, the limit): the numbers of the models the server supports, which
# the model files give (the windows) and their tokenizers count (the prefixes)
MODELS = [
    ("bge-small", 512, "", 0, 510),
    ("e5-small", 512, "passage: ", 2, 508),
    ("nomic with the default cap of 512", 512, "search_document: ", 4, 506),
    ("nomic read up to 2048", 2048, "search_document: ", 4, 2042),
    ("mpnet", 384, "", 0, 382),
    ("MiniLM-L6", 256, "", 0, 254),
    ("bge-m3 read up to 8192", 8192, "", 0, 8190),
]
IDS = [model[0] for model in MODELS]


def a_memory(counter, tokens, reads=build_embedding_text):
    """A memory with exactly ``tokens`` tokens in the text that ``reads`` gives, whatever the character limits of a request."""
    return memory_with_tokens(counter, tokens, reads, unvalidated=True)


@contextlib.contextmanager
def running(model, files, directory, **options):
    """A real embedder for ``model`` whose model directory holds ``files`` as its metadata (see ``test_embedder_profile``)."""
    cached = tensorrt_model.fetch_model(model, settings.EMBEDDING_MODEL_DIR, "EMBEDDING_MODEL")
    folder = model_files(directory, files)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(embedder_module, "fetch_model", lambda *_args, **_kwargs: dataclasses.replace(cached, directory=folder))
        adapter = TensorRTEmbeddingsAdapter(model=model)
    try:
        yield adapter
    finally:
        adapter.close()


@pytest.fixture
def alone(isolated_stack, tensorrt_embedder, monkeypatch):
    """A repository over a model of the test's choice and no reranker, on collections of its own."""
    monkeypatch.setattr(settings, "RERANKING_ENABLED", False)

    def build(**profile):
        return isolated_stack.memory_repository(ProfiledEmbedder(tensorrt_embedder, **profile))

    return build


# ---- The embedder: window less special tokens less the document prefix -------------------------------------------------------
@pytest.mark.parametrize(("name", "window", "prefix", "prefix_tokens", "limit"), MODELS, ids=IDS)
async def test_a_model_leaves_its_window_less_the_special_tokens_and_the_tokens_of_its_prefix(
    alone, tensorrt_embedder, name, window, prefix, prefix_tokens, limit,
):
    repo = alone(window=window, document_prefix=prefix)
    counter = repo.token_counter

    repo._ensure_fits(a_memory(counter, limit))
    with pytest.raises(MemoryTooLongError) as refused:
        repo._ensure_fits(a_memory(counter, limit + 1))

    assert tensorrt_embedder.count_tokens([prefix.strip()])[0] == prefix_tokens
    assert limit == window - 2 - prefix_tokens
    assert repo.size_limit() == MemorySizeLimit(embedder=limit)
    assert repo.size_limit().decisive == (EMBEDDER, limit)
    assert (refused.value.tokens, refused.value.limit, refused.value.model) == (limit + 1, limit, EMBEDDER)
    assert str(refused.value).startswith(
        f"This memory is {limit + 1} tokens counted with the embedder's tokenizer, the limit is {limit}:",
    )


async def test_a_longer_window_gives_a_longer_limit_and_a_shorter_one_a_shorter_limit(alone):
    limits = {window: alone(window=window).size_limit().embedder for window in (256, 384, 512, 2048, 8192)}

    assert limits == {256: 254, 384: 382, 512: 510, 2048: 2046, 8192: 8190}


async def test_the_query_prefix_is_not_the_document_prefix(alone):
    repo = alone(window=512, document_prefix="passage: ", query_prefix="search_query: ")

    assert repo.size_limit().embedder == 512 - 2 - 2  # the document prefix: "passage:"
    assert query_room(repo.token_counter) == 512 - 2 - 4  # the query's own: "search_query:"
    assert query_room(alone(window=512).token_counter) == 510


async def test_a_query_is_read_up_to_the_window_less_the_special_tokens_and_the_query_prefix(alone, monkeypatch):
    monkeypatch.setattr(settings, "LEXICAL_SEARCH_ENABLED", False)
    repo = alone(window=2048, query_prefix="search_query: ")

    long = repo._query_reading("word " * 3000, "", None)
    short = repo._query_reading("word " * 100, "", None)

    assert (long.query_tokens, long.embedder_read) == (3000, 2048 - 2 - 4)
    assert (short.query_tokens, short.embedder_read) == (100, 100)


@pytest.mark.parametrize(("prefix", "room"), [("a b c d e", 1), ("a b c d e f", 0), ("a b c d e f g h", -2)])
async def test_a_prefix_that_takes_all_the_window_leaves_no_room_and_the_server_says_so(alone, prefix, room):
    repo = alone(window=8, document_prefix=prefix)

    if room >= 1:
        assert repo.size_limit().embedder == room
        return
    with pytest.raises(ValueError, match="the embedder leaves no room for a memory") as refused:
        repo.size_limit()
    assert f"is {room} tokens" in str(refused.value)
    with pytest.raises(ValueError, match="no room"):
        repo._ensure_fits(a_memory(repo.token_counter, 5))  # a save is refused for the same reason, never let through


async def test_a_query_prefix_that_takes_all_the_window_leaves_a_query_none_of_it_read(alone, monkeypatch):
    monkeypatch.setattr(settings, "LEXICAL_SEARCH_ENABLED", False)
    repo = alone(window=8, query_prefix="a b c d e f g h")

    reading = repo._query_reading("alpha beta", "", None)

    assert (reading.query_tokens, reading.embedder_read) == (2, 0)  # never a negative number of tokens


# ---- The reranker: its own window less the reserved query less the special tokens of a pair ----------------------------------
@pytest.fixture
def paired(isolated_stack, tensorrt_embedder, tensorrt_reranker, monkeypatch):
    """A repository over a model of the test's choice and the real default reranker, reading a window of the test's choice."""
    monkeypatch.setattr(settings, "RERANKING_ENABLED", True)

    def build(*, embedder_window=512, document_prefix="", reranker_window=512):
        embedder = ProfiledEmbedder(tensorrt_embedder, window=embedder_window, document_prefix=document_prefix)
        return isolated_stack.memory_repository(embedder, WindowedReranker(tensorrt_reranker, reranker_window))

    return build


@pytest.mark.parametrize(("window", "limit"), [(256, 189), (512, 445), (2048, 1981), (8192, 8125)])
async def test_the_reranker_leaves_its_own_window_less_the_reserved_query_and_the_three_special_tokens_of_a_pair(paired, window, limit):
    repo = paired(embedder_window=8192, reranker_window=window)

    repo._ensure_fits(a_memory(repo.pair_window, limit, build_memory_text))
    with pytest.raises(MemoryTooLongError) as refused:
        repo._ensure_fits(a_memory(repo.pair_window, limit + 1, build_memory_text))

    assert limit == window - settings.MEMORY_QUERY_RESERVED_TOKENS - 3
    assert repo.size_limit().reranker == limit
    assert (refused.value.tokens, refused.value.limit, refused.value.model) == (limit + 1, limit, RERANKER)


async def test_the_reranker_has_no_prefix_so_a_prefix_of_the_embedder_costs_it_nothing(paired):
    repo = paired(embedder_window=512, document_prefix="search_document: ", reranker_window=512)

    assert repo.size_limit() == MemorySizeLimit(embedder=506, reranker=445)  # 512 - 2 - 4 for the embedder, no prefix in 445


@pytest.mark.parametrize(("embedder_window", "reranker_window", "limits", "decisive"), [
    (512, 512, (510, 445), (RERANKER, 445)),  # the models the server ships with
    (256, 512, (254, 445), (EMBEDDER, 254)),  # MiniLM-L6 beside the default reranker: the embedder leaves less room
    (384, 512, (382, 445), (EMBEDDER, 382)),  # mpnet
    (2048, 512, (2046, 445), (RERANKER, 445)),  # a long embedder window does not lift the reranker's limit
    (512, 8192, (510, 8125), (EMBEDDER, 510)),  # gte-reranker-modernbert beside the default embedder
    (8192, 8192, (8190, 8125), (RERANKER, 8125)),  # bge-m3 and a reranker of 8192 tokens: all long, the reranker's reserve decides
])
async def test_the_number_a_client_is_told_is_the_smaller_limit_of_the_two_models(
    paired, embedder_window, reranker_window, limits, decisive,
):
    repo = paired(embedder_window=embedder_window, reranker_window=reranker_window)

    limit = repo.size_limit()

    assert (limit.embedder, limit.reranker) == limits
    assert limit.decisive == decisive
    assert f"{decisive[1]} tokens, counted with the {decisive[0]}'s tokenizer" in server_instructions(limit)
    assert limit.startup_line() == f"memory size limit: {decisive[1]} tokens, counted with the {decisive[0]}'s tokenizer"


async def test_the_memory_at_the_told_number_is_stored_and_one_token_over_is_refused_by_the_model_that_decides(paired):
    repo = paired(embedder_window=256)  # MiniLM-L6 beside the default reranker: 254 decides, 445 is the reranker's
    model, told = repo.size_limit().decisive

    repo._ensure_fits(a_memory(repo.token_counter, told))
    with pytest.raises(MemoryTooLongError) as refused:
        repo._ensure_fits(a_memory(repo.token_counter, told + 1))

    assert (model, told) == (EMBEDDER, 254)
    assert (refused.value.tokens, refused.value.limit, refused.value.model) == (255, 254, EMBEDDER)
    labelled = repo.pair_window.count_tokens([build_memory_text(a_memory(repo.token_counter, 254))])[0]
    assert labelled < repo.size_limit().reranker == 445  # the labelled text of a memory at the told number is within the reranker's


async def test_a_reranker_whose_window_leaves_no_room_for_a_memory_stops_the_server_and_says_so(
    isolated_stack, tensorrt_embedder, xlmr_reranker, monkeypatch,
):
    monkeypatch.setattr(settings, "RERANKING_ENABLED", True)
    repo = isolated_stack.memory_repository(tensorrt_embedder, xlmr_reranker)  # a pair of four special tokens

    monkeypatch.setattr(settings, "MEMORY_QUERY_RESERVED_TOKENS", 507)  # 512 - 507 - 4 = 1
    assert repo.size_limit().reranker == 1
    monkeypatch.setattr(settings, "MEMORY_QUERY_RESERVED_TOKENS", 508)  # 512 - 508 - 4 = 0

    with pytest.raises(ValueError, match="the reranker leaves no room for a memory") as refused:
        repo.size_limit()
    assert "is 0 tokens" in str(refused.value)


# ---- The real adapters: the window and the prefix come from the model's profile -----------------------------------------------
async def test_the_real_e5_embedder_leaves_508_tokens_after_its_passage_prefix(isolated_stack, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "RERANKING_ENABLED", False)
    monkeypatch.setattr(settings, "LEXICAL_SEARCH_ENABLED", False)
    with running(E5, E5_FILES, tmp_path / "files") as e5:
        repo = isolated_stack.memory_repository(e5)

        repo._ensure_fits(a_memory(e5, 508))
        with pytest.raises(MemoryTooLongError) as refused:
            repo._ensure_fits(a_memory(e5, 509))
        reading = repo._query_reading("word " * 700, "", None)

        assert (e5.profile.window, e5.profile.document_prefix, e5.profile.query_prefix) == (512, "passage: ", "query: ")
        assert e5.count_tokens(["passage:"]) == [2]
        assert repo.size_limit() == MemorySizeLimit(embedder=508)
        assert (refused.value.tokens, refused.value.limit) == (509, 508)
        assert (reading.query_tokens, reading.embedder_read) == (700, 508)  # "query:" is two tokens too
        # what the limit promises: the embedder reads the whole of a memory at it, with its prefix, within its window
        def tokens_written(memory):
            return len(e5._counter.encode(e5.profile.document_prefix + build_embedding_text(memory)).ids)

        assert tokens_written(a_memory(e5, 508)) == 512  # the prefix, 508 tokens and the two special tokens fill the window
        assert tokens_written(a_memory(e5, 509)) == 513  # one more would have been cut off


async def test_the_real_embedder_with_a_window_cap_of_256_leaves_254_tokens(isolated_stack, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "RERANKING_ENABLED", False)
    monkeypatch.setattr(settings, "MODEL_WINDOW_CAP", 256)
    with running(BGE, BGE_FILES, tmp_path / "files") as small:
        repo = isolated_stack.memory_repository(small)

        repo._ensure_fits(a_memory(small, 254))
        with pytest.raises(MemoryTooLongError) as refused:
            repo._ensure_fits(a_memory(small, 255))

        assert small.profile.window == 256
        assert repo.size_limit() == MemorySizeLimit(embedder=254)
        assert (refused.value.tokens, refused.value.limit) == (255, 254)
        assert len(small._tokenizer.encode(build_embedding_text(a_memory(small, 254))).ids) == 256  # [CLS], 254 tokens, [SEP]


async def test_the_default_models_are_held_to_what_they_always_were(isolated_stack, tensorrt_embedder, tensorrt_reranker, monkeypatch):
    monkeypatch.setattr(settings, "RERANKING_ENABLED", True)
    repo = isolated_stack.memory_repository(tensorrt_embedder, tensorrt_reranker)

    assert (tensorrt_embedder.profile.window, tensorrt_embedder.profile.document_prefix) == (512, "")
    assert tensorrt_reranker.window == 512
    assert repo.size_limit() == MemorySizeLimit(embedder=510, reranker=445)
    assert repo.size_limit().decisive == (RERANKER, 445)
    stored = await repo.create_memory(uuid4(), memory_with_tokens(tensorrt_embedder, 445))
    assert stored.id is not None
