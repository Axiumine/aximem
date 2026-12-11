# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The token window both models read, the size a memory may have inside it, and the setting that reserves room for a query."""
import pytest
from pydantic import ValidationError

from app.config.settings import Settings, settings
from app.exceptions import MemoryTooLongError
from app.repositories.embeddings.tensorrt_model import MAX_SEQUENCE
from app.utils.token_window import (
    EMBEDDER,
    MAX_QUERY_RESERVE,
    MODEL_WINDOW,
    PAIR_SPECIAL_TOKENS,
    RERANKER,
    SINGLE_SPECIAL_TOKENS,
    TOKENIZER_SETTINGS,
    MemorySizeLimit,
    embedder_token_limit,
    memory_token_limit,
    tokenizer_of,
)


def test_both_models_read_512_tokens_and_the_engines_use_that_number():
    assert MODEL_WINDOW == MAX_SEQUENCE == 512
    assert (SINGLE_SPECIAL_TOKENS, PAIR_SPECIAL_TOKENS) == (2, 3)


def test_a_memory_may_have_the_window_minus_the_reserved_query_minus_the_three_special_tokens_of_a_pair():
    assert settings.MEMORY_QUERY_RESERVED_TOKENS == 64
    assert memory_token_limit(MODEL_WINDOW, settings.MEMORY_QUERY_RESERVED_TOKENS) == 512 - 64 - 3 == 445
    assert memory_token_limit(MODEL_WINDOW, 0) == 509
    assert memory_token_limit(MODEL_WINDOW, 200) == 309


def test_the_limit_of_a_reranker_follows_its_own_window():
    assert memory_token_limit(8192, 64) == 8192 - 64 - 3 == 8125  # gte-reranker-modernbert
    assert memory_token_limit(8192, 64, 4) == 8124  # bge-reranker-v2-m3: four special tokens
    assert memory_token_limit(256, 64) == 189


def test_the_largest_reserve_still_leaves_room_for_one_token_of_memory():
    assert MAX_QUERY_RESERVE == 508
    assert memory_token_limit(MODEL_WINDOW, MAX_QUERY_RESERVE) == 1


@pytest.mark.parametrize("reserve", [0, 64, MAX_QUERY_RESERVE])
def test_a_reserve_that_leaves_room_for_a_memory_is_accepted(reserve):
    assert reserve == Settings(MEMORY_QUERY_RESERVED_TOKENS=reserve).MEMORY_QUERY_RESERVED_TOKENS


@pytest.mark.parametrize("reserve", [-1, MAX_QUERY_RESERVE + 1, 512])
def test_a_reserve_that_leaves_no_room_for_a_memory_is_refused(reserve):
    with pytest.raises(ValidationError, match="MEMORY_QUERY_RESERVED_TOKENS"):
        Settings(MEMORY_QUERY_RESERVED_TOKENS=reserve)


def test_a_reranker_whose_pair_has_four_special_tokens_leaves_one_token_less():
    assert memory_token_limit(MODEL_WINDOW, settings.MEMORY_QUERY_RESERVED_TOKENS, 4) == 512 - 64 - 4 == 444
    assert memory_token_limit(MODEL_WINDOW, 0, 4) == 508
    assert memory_token_limit(MODEL_WINDOW, 64, 5) == 443


def test_the_embedder_may_have_its_window_minus_the_special_tokens_of_a_single_text_and_its_prefix():
    assert embedder_token_limit(MODEL_WINDOW) == embedder_token_limit(512, 2) == 512 - 2 == 510
    assert embedder_token_limit(512, 3) == 509
    assert embedder_token_limit(512, 0) == 512
    assert embedder_token_limit(512, 2, 2) == 508  # e5: "passage: " is two tokens
    assert embedder_token_limit(2048, 2, 4) == 2042  # nomic read up to 2048: "search_document: " is four
    assert embedder_token_limit(384, 2) == 382  # mpnet
    assert embedder_token_limit(256, 2) == 254  # MiniLM-L6
    assert embedder_token_limit(8191, 0) == 8191  # an OpenAI model counted by tiktoken adds no special token


def test_the_two_models_are_named_as_a_refusal_and_the_log_line_name_them():
    assert (EMBEDDER, RERANKER) == ("embedder", "reranker")
    assert TOKENIZER_SETTINGS == {EMBEDDER: "EMBEDDING_TOKENIZER", RERANKER: "RERANKING_TOKENIZER"}
    assert tokenizer_of(EMBEDDER) == "the embedder's tokenizer"
    assert tokenizer_of(RERANKER) == "the reranker's tokenizer"


@pytest.mark.parametrize(("limit", "decisive"), [
    (MemorySizeLimit(embedder=510, reranker=445), (RERANKER, 445)),  # both are held: the smaller decides, here the reranker's
    (MemorySizeLimit(embedder=510, reranker=444), (RERANKER, 444)),
    (MemorySizeLimit(embedder=254, reranker=445), (EMBEDDER, 254)),  # a short embedder window (MiniLM-L6): the embedder's is the smaller
    (MemorySizeLimit(embedder=8125, reranker=510), (RERANKER, 510)),
    (MemorySizeLimit(embedder=510, reranker=8125), (EMBEDDER, 510)),  # a long reranker window: the embedder leaves less room
    (MemorySizeLimit(embedder=445, reranker=445), (RERANKER, 445)),  # the same number: the reranker's, as before
    (MemorySizeLimit(embedder=444, reranker=445), (EMBEDDER, 444)),
    (MemorySizeLimit(embedder=None, reranker=444), (RERANKER, 444)),
    (MemorySizeLimit(embedder=510, reranker=None), (EMBEDDER, 510)),  # reranking off or untokenized: the embedder's is what is left
    (MemorySizeLimit(embedder=None, reranker=None), None),  # neither tokenizer is held
    (MemorySizeLimit(), None),
])
def test_the_limit_clients_are_told_is_the_smaller_of_what_the_server_holds_else_none(limit, decisive):
    assert limit.decisive == decisive


@pytest.mark.parametrize(("limit", "line"), [
    (MemorySizeLimit(embedder=510, reranker=445), "memory size limit: 445 tokens, counted with the reranker's tokenizer"),
    (MemorySizeLimit(embedder=510, reranker=444), "memory size limit: 444 tokens, counted with the reranker's tokenizer"),
    (MemorySizeLimit(embedder=254, reranker=445), "memory size limit: 254 tokens, counted with the embedder's tokenizer"),
    (MemorySizeLimit(embedder=510), "memory size limit: 510 tokens, counted with the embedder's tokenizer"),
    (MemorySizeLimit(), "memory size limit: no token limit, only the character limits apply"),
    (
        MemorySizeLimit(uncounted=(EMBEDDER,)),
        ("memory size limit: no token limit, only the character limits apply "
         "(the embedder is remote and has no tokenizer set: set EMBEDDING_TOKENIZER to count its tokens)"),
    ),
    (
        MemorySizeLimit(embedder=510, uncounted=(RERANKER,)),
        ("memory size limit: 510 tokens, counted with the embedder's tokenizer "
         "(the reranker is remote and has no tokenizer set: set RERANKING_TOKENIZER to count its tokens)"),
    ),
    (
        MemorySizeLimit(uncounted=(EMBEDDER, RERANKER)),
        ("memory size limit: no token limit, only the character limits apply "
         "(the embedder is remote and has no tokenizer set: set EMBEDDING_TOKENIZER to count its tokens) "
         "(the reranker is remote and has no tokenizer set: set RERANKING_TOKENIZER to count its tokens)"),
    ),
])
def test_the_start_up_line_says_the_number_and_the_tokenizer_that_counts_it(limit, line):
    assert limit.startup_line() == line


def test_the_refusal_names_the_count_the_model_that_counted_the_limit_and_what_to_do():
    error = MemoryTooLongError(520, 445, "reranker")

    assert (error.tokens, error.limit, error.model) == (520, 445, "reranker")
    assert str(error).startswith("This memory is 520 tokens counted with the reranker's tokenizer, the limit is 445:")
    assert str(MemoryTooLongError(511, 510, "embedder")).startswith(
        "This memory is 511 tokens counted with the embedder's tokenizer, the limit is 510:",
    )
    assert "Split it into linked memories, one concept each." in str(error)
    assert isinstance(error, ValueError)  # an MCP client is shown a ValueError as it is written
