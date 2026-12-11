# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""How the repository turns what the reranker kept of a query into the tokens the response reports.

The reranker says which start of its query side (``query: <query>, context: <reason>``) each pair kept, as text, because its
tokenizer is not always the embedder's. The repository takes the query's own part of the shortest of them and counts it with
the tokenizer that counts the query. These tests give it counts it can be told apart by (a character is a token, a word is a
token) and the texts a reranker of any family could answer, so that each step of the arithmetic is seen on its own; the end to
end proof, on the real models, is in ``test_query_cut.py``.
"""
from types import SimpleNamespace

import pytest

from app.config.settings import settings
from app.repositories.embeddings.model_profile import ModelProfile
from app.repositories.qdrant.memory_search import QdrantMemorySearchMixin
from app.utils.embedding_helpers import QUERY_PREFIX, build_contextual_query


class Counter:
    """A tokenizer that counts one token per character, or per word, and notes what it was asked.

    It reads 512 tokens, with two special tokens around a text and no prefix, as a BERT embedder does.
    """

    text_special_tokens = 2

    def __init__(self, unit, profile=None):
        self.unit, self.asked = unit, []
        self.profile = profile or ModelProfile(repository="counter")

    def count_tokens(self, texts):
        self.asked.append(list(texts))
        return [len(text) if self.unit == "character" else len(text.split()) for text in texts]


def reading(counter, query, context, pair_reads):
    repo = SimpleNamespace(token_counter=counter)
    return QdrantMemorySearchMixin._query_reading(repo, query, context, pair_reads)  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def keyword_leg_off(monkeypatch):
    monkeypatch.setattr(settings, "LEXICAL_SEARCH_ENABLED", False)


def test_the_prefix_of_the_reason_and_the_text_past_the_query_are_not_counted_as_the_query():
    query, context = "alpha beta gamma", "why I ask"
    side = build_contextual_query(query, context)
    kept_inside = side[: len(QUERY_PREFIX) + len("alpha beta")]
    kept_past = side[: len(QUERY_PREFIX) + len(query) + len(", context: why")]

    inside = reading(Counter("character"), query, context, [kept_inside])
    past = reading(Counter("character"), query, context, [kept_past])

    assert inside.reranker_read == len("alpha beta")
    assert (past.reranker_read, past.query_tokens) == (len(query), len(query))  # all of the query, and the reason is not added


def test_a_start_cut_inside_the_prefix_reads_none_of_the_query():
    side = build_contextual_query("alpha beta", "why")

    result = reading(Counter("character"), "alpha beta", "why", [side[:3]])

    assert result.reranker_read == 0


def test_without_a_reason_the_side_is_the_query_alone():
    result = reading(Counter("character"), "alpha beta gamma", "", ["alpha b"])

    assert result.reranker_read == len("alpha b")


def test_the_fewest_the_pairs_kept_is_what_the_reranker_read():
    query = "alpha beta gamma delta"

    result = reading(Counter("character"), query, "", ["alpha beta gamma", "alpha", "alpha beta"])

    assert result.reranker_read == len("alpha")


def test_the_shortest_of_the_texts_is_the_one_counted_not_the_first_or_the_last_or_the_least_in_order():
    counter = Counter("character")

    reading(counter, "alpha beta gamma", "", ["alpha beta", "alpha", "alpha beta gamma"])
    reading(counter, "zeta alpha beta", "", ["alpha beta", "zz", "alpha beta g"])  # the shortest is not the first in the alphabet

    assert [asked[-1] for asked in counter.asked[1::2]] == ["alpha", "zz"]


def test_the_part_that_is_counted_has_no_space_around_it_as_the_query_has_none_when_it_is_counted():
    counter = Counter("character")
    query = "  alpha beta  "
    side = build_contextual_query(query, "why")

    result = reading(counter, query, "why", [side[: len(QUERY_PREFIX) + len("  alpha b")]])

    assert counter.asked == [["alpha beta"], ["alpha b"]]  # the query, then the part of it the reranker kept: both stripped
    assert (result.query_tokens, result.reranker_read) == (len("alpha beta"), len("alpha b"))


def test_the_reranker_never_reads_more_than_the_query_has():
    result = reading(Counter("word"), "alpha beta", "", ["alpha beta gamma delta"])  # a reranker's text past the query

    assert result.reranker_read == result.query_tokens == 2


def test_a_reranker_that_cannot_say_leaves_its_read_out_and_so_does_a_search_that_reranked_nothing():
    assert reading(Counter("word"), "alpha beta", "", None).reranker_read is None
    assert reading(Counter("word"), "alpha beta", "", []).reranker_read is None


def test_nothing_is_reported_when_the_embedder_cannot_count():
    assert reading(None, "alpha beta", "", ["alpha"]) is None


def test_the_embedder_reads_at_most_its_window_less_its_two_special_tokens():
    result = reading(Counter("word"), " ".join(["w"] * 700), "", None)

    assert (result.query_tokens, result.embedder_read) == (700, 510)


@pytest.mark.parametrize(("window", "query_prefix", "document_prefix", "read"), [
    (512, "", "", 510),
    (512, "query: ", "passage: ", 510 - 1),  # a word is a token here, so the prefix "query:" costs one
    (2048, "search_query: ", "", 2046 - 1),
    (256, "", "", 254),
    (384, "", "search_document: ", 382),  # the document prefix is the other side's: it does not take room from a query
    (8, "a b c d e f", "", 0),  # a prefix as long as the window leaves no room for the query, and never a negative one
])
def test_the_embedder_reads_its_own_window_less_the_special_tokens_and_the_prefix_of_a_query(
    window, query_prefix, document_prefix, read,
):
    profile = ModelProfile(
        repository="counter", window=window, query_prefix=query_prefix, document_prefix=document_prefix,
    )

    result = reading(Counter("word", profile), " ".join(["w"] * 5000), "", None)

    assert (result.query_tokens, result.embedder_read) == (5000, read)


def test_a_query_shorter_than_the_room_is_read_whole():
    profile = ModelProfile(repository="counter", window=512, query_prefix="query: ")

    result = reading(Counter("word", profile), "alpha beta", "", None)

    assert (result.query_tokens, result.embedder_read) == (2, 2)


@pytest.mark.parametrize(("enabled", "words"), [(True, 3), (False, None)])
def test_keyword_search_reads_every_word_of_the_query_when_it_is_on(monkeypatch, enabled, words):
    monkeypatch.setattr(settings, "LEXICAL_SEARCH_ENABLED", enabled)

    assert reading(Counter("word"), "alpha beta #2335", "", None).keyword_read == words
