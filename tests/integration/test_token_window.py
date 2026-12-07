# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The token window both models read, the size a memory may have inside it, and the setting that reserves room for a query."""
import pytest
from pydantic import ValidationError

from app.config.settings import Settings, settings
from app.exceptions import MemoryTooLongError
from app.repositories.embeddings.tensorrt_model import MAX_SEQUENCE
from app.utils.token_window import (
    MAX_QUERY_RESERVE,
    MODEL_WINDOW,
    PAIR_SPECIAL_TOKENS,
    memory_token_limit,
)


def test_both_models_read_512_tokens_and_the_engines_use_that_number():
    assert MODEL_WINDOW == MAX_SEQUENCE == 512
    assert PAIR_SPECIAL_TOKENS == 3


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


def test_the_refusal_names_the_count_the_limit_and_what_to_do():
    error = MemoryTooLongError(520, 445)

    assert (error.tokens, error.limit) == (520, 445)
    assert str(error).startswith("This memory is 520 tokens, the limit is 445:")
    assert "Split it into linked memories, one concept each." in str(error)
    assert isinstance(error, ValueError)  # an MCP client is shown a ValueError as it is written
