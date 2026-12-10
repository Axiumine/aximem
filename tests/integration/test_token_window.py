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
    assert memory_token_limit(settings.MEMORY_QUERY_RESERVED_TOKENS) == 512 - 64 - 3 == 445
    assert memory_token_limit(0) == 509
    assert memory_token_limit(200) == 309


def test_the_largest_reserve_still_leaves_room_for_one_token_of_memory():
    assert MAX_QUERY_RESERVE == 508
    assert memory_token_limit(MAX_QUERY_RESERVE) == 1


@pytest.mark.parametrize("reserve", [0, 64, MAX_QUERY_RESERVE])
def test_a_reserve_that_leaves_room_for_a_memory_is_accepted(reserve):
    assert reserve == Settings(MEMORY_QUERY_RESERVED_TOKENS=reserve).MEMORY_QUERY_RESERVED_TOKENS


@pytest.mark.parametrize("reserve", [-1, MAX_QUERY_RESERVE + 1, 512])
def test_a_reserve_that_leaves_no_room_for_a_memory_is_refused(reserve):
    with pytest.raises(ValidationError, match="MEMORY_QUERY_RESERVED_TOKENS"):
        Settings(MEMORY_QUERY_RESERVED_TOKENS=reserve)


def test_a_reranker_whose_pair_has_four_special_tokens_leaves_one_token_less():
    assert memory_token_limit(settings.MEMORY_QUERY_RESERVED_TOKENS, 4) == 512 - 64 - 4 == 444
    assert memory_token_limit(0, 4) == 508
    assert memory_token_limit(64, 5) == 443


def test_the_embedder_may_have_the_window_minus_the_two_special_tokens_of_a_single_text():
    assert embedder_token_limit() == embedder_token_limit(2) == 512 - 2 == 510
    assert embedder_token_limit(3) == 509
    assert embedder_token_limit(0) == 512


def test_the_two_models_are_named_as_a_refusal_and_the_log_line_name_them():
    assert (EMBEDDER, RERANKER) == ("embedder", "reranker")
    assert tokenizer_of(EMBEDDER) == "the embedder's tokenizer"
    assert tokenizer_of(RERANKER) == "the reranker's tokenizer"


@pytest.mark.parametrize(("limit", "decisive"), [
    (MemorySizeLimit(embedder=510, reranker=445), (RERANKER, 445)),  # both are local: the reranker's decides in practice
    (MemorySizeLimit(embedder=510, reranker=444), (RERANKER, 444)),
    (MemorySizeLimit(embedder=None, reranker=444), (RERANKER, 444)),
    (MemorySizeLimit(embedder=510, reranker=None), (EMBEDDER, 510)),  # reranking off or remote: the embedder's is what is left
    (MemorySizeLimit(embedder=None, reranker=None), None),  # neither tokenizer is local
    (MemorySizeLimit(), None),
])
def test_the_limit_clients_are_told_is_the_rerankers_when_it_counts_then_the_embedders_else_none(limit, decisive):
    assert limit.decisive == decisive


@pytest.mark.parametrize(("limit", "line"), [
    (MemorySizeLimit(embedder=510, reranker=445), "memory size limit: 445 tokens, counted with the reranker's tokenizer"),
    (MemorySizeLimit(embedder=510, reranker=444), "memory size limit: 444 tokens, counted with the reranker's tokenizer"),
    (MemorySizeLimit(embedder=510), "memory size limit: 510 tokens, counted with the embedder's tokenizer"),
    (MemorySizeLimit(), "memory size limit: no token limit, only the character limits apply"),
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
