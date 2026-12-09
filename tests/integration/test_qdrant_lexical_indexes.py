# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The full-text indexes of the keyword leg: made at start, on a collection that exists too, and checked for their parameters.

A server older than 1.20.0 accepts the BM25 ``scoring`` parameter of an index, drops it, and refuses the first text query, so a
start that finds an index without it refuses to go on. The node is the real one (Qdrant 1.20); an index like the one an old
server leaves is made by naming no scoring.
"""
from uuid import uuid4

import pytest
from qdrant_client import models as qm

from app.config.settings import settings
from app.exceptions import QdrantStartupError
from app.repositories.qdrant.client import NodePool
from app.repositories.qdrant.schema import (
    QdrantSchema,
    _lexical_index_problem,
    lexical_index,
    memory_indexes,
)
from tests.memory_search_support import a_memory


@pytest.fixture
async def pool(isolated_qdrant):
    pool = NodePool()
    yield pool
    await pool.close()


@pytest.fixture
async def schema(pool):
    return QdrantSchema(pool)


async def payload_schema(pool, collection):
    return (await pool.clients[0].get_collection(collection)).payload_schema


def a_text_index(**changes) -> qm.TextIndexParams:
    values = {"type": qm.TextIndexType.TEXT, "tokenizer": qm.TokenizerType.WORD, **changes}
    return qm.TextIndexParams(**values)


async def replace_index(pool, collection, field, spec):
    client = pool.clients[0]
    await client.delete_payload_index(collection, field, wait=True)
    await client.create_payload_index(collection, field, field_schema=spec, wait=True)


def test_the_index_of_a_keyword_field_is_a_word_tokenized_bm25_text_index():
    assert lexical_index() == a_text_index(scoring=qm.TextScoringParams(type=qm.TextScoringType.BM25))


def test_the_memory_indexes_are_the_filter_indexes_and_a_text_index_for_each_field_of_the_keyword_leg(monkeypatch):
    filters = {"tenant_id", "project", "tags", "is_obsolete", "version", "importance", "created_at", "updated_at", "key"}
    assert set(memory_indexes()) == filters | {"content"}  # the default: the content alone

    monkeypatch.setattr(settings, "LEXICAL_SEARCH_FIELDS", ["keywords", "context"])
    assert set(memory_indexes()) == filters | {"keywords", "context"}

    monkeypatch.setattr(settings, "LEXICAL_SEARCH_ENABLED", False)
    assert set(memory_indexes()) == filters  # off: no text index


async def test_a_start_makes_the_text_indexes_with_bm25_scoring_and_the_word_tokenizer(schema, pool):
    await schema.ensure()

    indexed = await payload_schema(pool, await schema.live_generation())
    assert indexed["content"].data_type == qm.PayloadSchemaType.TEXT
    assert indexed["content"].params == a_text_index(scoring=qm.TextScoringParams(type=qm.TextScoringType.BM25))
    assert not {"title", "context", "keywords"} & set(indexed)  # only the fields the setting names get an index
    assert indexed["tags"].data_type == qm.PayloadSchemaType.KEYWORD  # the filter index of tags stays: a field has one index


async def test_with_the_keyword_leg_off_a_start_makes_no_text_index(schema, pool, monkeypatch):
    monkeypatch.setattr(settings, "LEXICAL_SEARCH_ENABLED", False)

    await schema.ensure()

    indexed = await payload_schema(pool, await schema.live_generation())
    assert {field for field, info in indexed.items() if info.data_type == qm.PayloadSchemaType.TEXT} == set()


async def test_turning_the_leg_on_indexes_the_memories_that_are_stored_and_they_are_found_without_being_stored_again(
    isolated_stack, tensorrt_embedder, monkeypatch,
):
    """The index is built from the stored payload at the next start: no re-embedding, no upload, no new collection."""
    monkeypatch.setattr(settings, "LEXICAL_SEARCH_ENABLED", False)
    monkeypatch.setattr(settings, "RERANKING_ENABLED", False)
    stack = isolated_stack
    repo = stack.memory_repository(tensorrt_embedder)
    tenant, generation = uuid4(), await stack.schema.live_generation()
    await stack.schema.ensure()
    stored = await repo.create_memory(tenant, a_memory("Nightly build", content="The queue is named zebra77. " * 2))
    await stack.pool.clients[0].delete_payload_index(generation, "content", wait=True)  # the start of the fixture made it
    assert "content" not in await payload_schema(stack.pool, generation)

    monkeypatch.setattr(settings, "LEXICAL_SEARCH_ENABLED", True)
    await stack.schema.ensure()

    assert await stack.schema.live_generation() == generation  # the same collection
    assert (await payload_schema(stack.pool, generation))["content"].data_type == qm.PayloadSchemaType.TEXT
    found = await stack.pool.clients[0].query_points(
        generation, query=qm.TextQuery(text="zebra77"), using="content", limit=3, with_payload=False,
    )
    assert [str(point.id) for point in found.points] == [str(stored.id)]


async def test_a_field_added_to_the_setting_gets_its_index_on_the_live_collection_at_the_next_start(schema, pool, monkeypatch):
    await schema.ensure()
    generation = await schema.live_generation()
    monkeypatch.setattr(settings, "LEXICAL_SEARCH_FIELDS", ["content", "title", "keywords", "context"])

    await schema.ensure()

    indexed = await payload_schema(pool, generation)
    for field in ("content", "title", "keywords", "context"):
        assert indexed[field].data_type == qm.PayloadSchemaType.TEXT, field


async def test_a_new_generation_of_a_re_embedding_has_the_text_indexes_too(schema, pool):
    await schema.ensure()

    generation = await schema.create_generation()

    indexed = await payload_schema(pool, generation)
    assert indexed["content"].data_type == qm.PayloadSchemaType.TEXT


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (qm.PayloadSchemaType.TEXT, "has no BM25 scoring (a server older than 1.20.0 accepts the parameter and drops it)"),
        (a_text_index(), "has no BM25 scoring (a server older than 1.20.0 accepts the parameter and drops it)"),
        (
            a_text_index(tokenizer=qm.TokenizerType.WHITESPACE, scoring=qm.TextScoringParams(type=qm.TextScoringType.BM25)),
            "uses the whitespace tokenizer but word is required",
        ),
    ],
    ids=["no parameters", "no scoring, as an old server leaves it", "another tokenizer"],
)
async def test_a_start_refuses_a_text_index_that_the_keyword_leg_cannot_use_and_says_how_to_have_it_made_again(
    schema, pool, spec, message,
):
    await schema.ensure()
    generation = await schema.live_generation()
    await replace_index(pool, generation, "content", spec)

    with pytest.raises(QdrantStartupError) as refused:
        await schema.ensure()

    assert str(refused.value) == (
        f"Qdrant collection {generation}: the full-text index of content {message}. Drop that payload index "
        "(DELETE /collections/<name>/index/<field>) and restart: it is created again with the right parameters"
    )


@pytest.mark.parametrize(
    ("found", "wanted", "message"),
    [
        (None, qm.TokenizerType.WORD, "uses the default tokenizer but word is required"),
        (qm.TokenizerType.WORD, None, "uses the word tokenizer but default is required"),
    ],
    ids=["an index made with no tokenizer", "a specification that names no tokenizer"],
)
def test_a_side_with_no_tokenizer_is_named_the_default_one(found, wanted, message):
    scoring = qm.TextScoringParams(type=qm.TextScoringType.BM25)
    existing = qm.PayloadIndexInfo(
        data_type=qm.PayloadSchemaType.TEXT, points=0, params=a_text_index(tokenizer=found, scoring=scoring),
    )

    assert _lexical_index_problem(existing, a_text_index(tokenizer=wanted, scoring=scoring)) == message


async def test_a_start_refuses_an_index_of_another_type_on_a_field_of_the_keyword_leg(schema, pool):
    await schema.ensure()
    generation = await schema.live_generation()
    await replace_index(pool, generation, "content", qm.PayloadSchemaType.KEYWORD)

    with pytest.raises(QdrantStartupError, match=r"the payload index of content is keyword but text is required"):
        await schema.ensure()


async def test_with_the_leg_off_an_index_without_scoring_is_not_looked_at(schema, pool, monkeypatch):
    await schema.ensure()
    generation = await schema.live_generation()
    await replace_index(pool, generation, "content", a_text_index())
    monkeypatch.setattr(settings, "LEXICAL_SEARCH_ENABLED", False)

    await schema.ensure()  # nothing asks for the index, so nothing refuses it
