# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The exact words that tell a client the size limit of a memory, and the refusal that names it.

A client reads these sentences to decide how to write a memory, so every word of them is part of the contract: the tests hold the
whole text of each case, not a keyword of it.
"""
import pytest

from app.exceptions import MemoryTooLongError
from app.routes.mcp.size_limit_text import refusal_clause, size_advice
from app.utils.token_window import EMBEDDER, RERANKER, MemorySizeLimit

RERANKER_LIMIT = MemorySizeLimit(embedder=510, reranker=445)
EMBEDDER_LIMIT = MemorySizeLimit(embedder=510, reranker=None)
# An embedder that reads 256 tokens (MiniLM-L6) beside the default reranker
SHORT_EMBEDDER_LIMIT = MemorySizeLimit(embedder=254, reranker=445)
NO_LIMIT = MemorySizeLimit()

SPLIT_ADVICE = (
    "which is about 1,200 characters of technical text, so a longer memory is refused, never cut: split it into several "
    "memories, one concept each, and tie them together with link_memories."
)
NO_LIMIT_ADVICE = (
    "This server has no token limit, only the character limits of each field apply, but the search models read a fixed window "
    "of tokens and drop the rest: keep one concept to about 1,200 characters of technical text and split a longer note into "
    "several memories, one concept each, tied together with link_memories."
)


def test_a_refusal_names_the_count_the_model_that_counted_the_limit_and_what_to_do():
    refusal = MemoryTooLongError(446, 445, RERANKER)

    assert str(refusal) == (
        "This memory is 446 tokens counted with the reranker's tokenizer, the limit is 445: the models that search read a "
        "fixed window of tokens and the rest of a longer memory could never be found. Split it into linked memories, one "
        "concept each."
    )
    assert (refusal.tokens, refusal.limit, refusal.model) == (446, 445, RERANKER)
    assert str(MemoryTooLongError(511, 510, EMBEDDER)).startswith(
        "This memory is 511 tokens counted with the embedder's tokenizer, the limit is 510: ",
    )


def test_the_refusal_is_a_value_error_so_that_a_client_reads_it_as_it_is_written():
    assert issubclass(MemoryTooLongError, ValueError)


@pytest.mark.parametrize(
    ("limit", "clause"),
    [
        (RERANKER_LIMIT, "a memory over 445 tokens, counted with the reranker's tokenizer, is refused"),
        (EMBEDDER_LIMIT, "a memory over 510 tokens, counted with the embedder's tokenizer, is refused"),
        (SHORT_EMBEDDER_LIMIT, "a memory over 254 tokens, counted with the embedder's tokenizer, is refused"),
        (NO_LIMIT, "this server has no token limit, only the character limits of each field apply"),
    ],
    ids=["the reranker decides", "the embedder alone", "the shorter embedder window decides", "no token limit"],
)
def test_the_clause_that_says_what_is_refused_names_the_limit_of_the_model_that_decides(limit, clause):
    assert refusal_clause(limit) == clause


@pytest.mark.parametrize(
    ("limit", "advice"),
    [
        (RERANKER_LIMIT, f"A memory may have at most 445 tokens, counted with the reranker's tokenizer, {SPLIT_ADVICE}"),
        (EMBEDDER_LIMIT, f"A memory may have at most 510 tokens, counted with the embedder's tokenizer, {SPLIT_ADVICE}"),
        (SHORT_EMBEDDER_LIMIT, f"A memory may have at most 254 tokens, counted with the embedder's tokenizer, {SPLIT_ADVICE}"),
        (NO_LIMIT, NO_LIMIT_ADVICE),
    ],
    ids=["the reranker decides", "the embedder alone", "the shorter embedder window decides", "no token limit"],
)
def test_the_advice_of_the_server_instructions_says_the_limit_and_what_to_do_with_a_longer_memory(limit, advice):
    assert size_advice(limit) == advice


@pytest.mark.parametrize(
    ("limit", "line"),
    [
        (RERANKER_LIMIT, "memory size limit: 445 tokens, counted with the reranker's tokenizer"),
        (EMBEDDER_LIMIT, "memory size limit: 510 tokens, counted with the embedder's tokenizer"),
        (SHORT_EMBEDDER_LIMIT, "memory size limit: 254 tokens, counted with the embedder's tokenizer"),
        (NO_LIMIT, "memory size limit: no token limit, only the character limits apply"),
    ],
    ids=["the reranker decides", "the embedder alone", "the shorter embedder window decides", "no token limit"],
)
def test_the_line_the_server_logs_at_start_says_what_it_enforces(limit, line):
    assert limit.startup_line() == line


def test_the_smaller_limit_decides_and_the_embedder_when_it_is_the_only_one_held():
    assert RERANKER_LIMIT.decisive == (RERANKER, 445)
    assert SHORT_EMBEDDER_LIMIT.decisive == (EMBEDDER, 254)
    assert EMBEDDER_LIMIT.decisive == (EMBEDDER, 510)
    assert NO_LIMIT.decisive is None
    assert MemorySizeLimit(embedder=None, reranker=444).decisive == (RERANKER, 444)
