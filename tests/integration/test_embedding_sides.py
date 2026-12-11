# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Which side of the embedder each caller uses: a search its query side, every write its document side.

A model may read a query and a stored text differently (a prefix before each), so a stored vector made on the query side,
or a search made on the document side, ranks wrongly without any error. The embedder is the real TensorRT model behind
call-recording spies (``embedding_spy``): ``embed_query`` is the query side, ``generate_embedding`` and
``generate_embeddings`` the document side. Each test runs one caller on a real Qdrant node and says which entry point it
awaited, and with what.
"""
from typing import Any
from uuid import uuid4

import pytest

from app.config.settings import settings
from app.models.memory_models import MemoryCreate, MemoryUpdate
from app.repositories.qdrant.archive import QdrantArchiveAdapter
from app.repositories.qdrant.store import Scope
from app.services.re_embedding_service import ReEmbeddingService
from app.utils.embedding_helpers import build_embedding_text
from tests.service_contract_support import seed_memories


def a_memory(title: str, **fields: Any) -> MemoryCreate:
    values = {"content": f"{title} content", "context": "Sides", "keywords": ["sides"], "tags": ["embedding"], "importance": 5, **fields}
    return MemoryCreate(title=title, **values)


@pytest.fixture
def world(isolated_stack, embedding_spy, monkeypatch):
    """A repository on collections of its own, built with the spies; no auto-links, no reranking."""
    monkeypatch.setattr(settings, "MEMORY_NUM_AUTO_LINK", 0)
    monkeypatch.setattr(settings, "RERANKING_ENABLED", False)
    return isolated_stack.memory_repository(embedding_spy, None), isolated_stack, embedding_spy


def forget_the_calls(embedder) -> None:
    for entry in (embedder.generate_embedding, embedder.generate_embeddings, embedder.embed_query):
        entry.reset_mock()


def embedded_nothing(embedder) -> None:
    for entry in (embedder.generate_embedding, embedder.generate_embeddings, embedder.embed_query):
        entry.assert_not_awaited()


# ---- the query side: a search -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("hybrid", [False, True])
async def test_a_search_embeds_its_stripped_query_on_the_query_side_and_nothing_on_the_document_side(world, monkeypatch, hybrid):
    monkeypatch.setattr(settings, "LEXICAL_SEARCH_ENABLED", hybrid)
    repo, _stack, embedder = world
    tenant = uuid4()
    await repo.create_memory(tenant, a_memory("Rotating the signing keys"))
    forget_the_calls(embedder)

    found = await repo.search(tenant, "  signing keys  ", "", 3, None, None, None)

    assert [memory.title for memory in found] == ["Rotating the signing keys"]
    embedder.embed_query.assert_awaited_once_with(text="signing keys")
    embedder.generate_embedding.assert_not_awaited()
    embedder.generate_embeddings.assert_not_awaited()


async def test_finding_the_memories_similar_to_a_stored_one_reads_its_stored_vector_and_embeds_nothing(world):
    repo, _stack, embedder = world
    tenant = uuid4()
    first = await repo.create_memory(tenant, a_memory("Rotating the signing keys"))
    await repo.create_memory(tenant, a_memory("Rotating the signing certificates"))
    forget_the_calls(embedder)

    similar = await repo.find_similar_memories(tenant, first.id, 3)

    assert [memory.title for memory in similar] == ["Rotating the signing certificates"]
    embedded_nothing(embedder)


# ---- the document side: every write -----------------------------------------------------------------------------------


async def test_a_save_embeds_the_stored_text_on_the_document_side(world):
    repo, _stack, embedder = world
    memory = a_memory("Archiving the audit log")

    await repo.create_memory(uuid4(), memory)

    embedder.generate_embedding.assert_awaited_once_with(text=build_embedding_text(memory_data=memory))
    embedder.embed_query.assert_not_awaited()
    embedder.generate_embeddings.assert_not_awaited()


async def test_an_edit_of_the_text_embeds_the_new_stored_text_on_the_document_side(world):
    repo, _stack, embedder = world
    tenant = uuid4()
    original = await repo.create_memory(tenant, a_memory("Before the edit"))
    forget_the_calls(embedder)

    await repo.update_memory(tenant, original.id, MemoryUpdate(title="After the edit"))

    expected = build_embedding_text(memory_data=a_memory("After the edit", content="Before the edit content"))
    embedder.generate_embedding.assert_awaited_once_with(text=expected)
    embedder.embed_query.assert_not_awaited()
    embedder.generate_embeddings.assert_not_awaited()


async def test_an_import_embeds_the_stored_texts_on_the_document_side(world, tmp_path):
    repo, stack, embedder = world
    tenant = uuid4()
    created = await repo.create_memory(tenant, a_memory("Restoring from the archive"))
    adapter = QdrantArchiveAdapter(stack.store, stack.schema, lambda: embedder)
    path = tmp_path / "donor.jsonl"
    await adapter.export_memories(path)
    await stack.store.delete(Scope.of(tenant), stack.schema.names.live, [created.id])
    forget_the_calls(embedder)

    summary = await adapter.import_memories(path)

    assert summary.memories == 1
    embedder.generate_embeddings.assert_awaited_once_with([build_embedding_text(memory_data=created)])
    embedder.embed_query.assert_not_awaited()
    embedder.generate_embedding.assert_not_awaited()


async def test_a_full_re_embedding_embeds_the_stored_texts_on_the_document_side(world):
    repo, _stack, embedder = world
    _tenant, seeded = await seed_memories(repo, 3)
    forget_the_calls(embedder)

    await ReEmbeddingService(repo, embedder, batch_size=2).re_embed_all()

    texts = [text for call in embedder.generate_embeddings.await_args_list for text in call.args[0]]
    assert sorted(texts) == sorted(build_embedding_text(memory) for memory in seeded)
    embedder.embed_query.assert_not_awaited()
    embedder.generate_embedding.assert_not_awaited()


async def test_a_targeted_rebuild_embeds_the_stored_texts_on_the_document_side(world):
    repo, _stack, embedder = world
    tenant, seeded = await seed_memories(repo, 2)
    forget_the_calls(embedder)

    await ReEmbeddingService(repo, embedder).rebuild_targeted(user_id=tenant)

    texts = [text for call in embedder.generate_embeddings.await_args_list for text in call.args[0]]
    assert sorted(texts) == sorted(build_embedding_text(memory) for memory in seeded)
    embedder.embed_query.assert_not_awaited()
    embedder.generate_embedding.assert_not_awaited()


async def test_a_targeted_rebuild_that_retries_one_memory_at_a_time_stays_on_the_document_side(world):
    repo, _stack, embedder = world
    tenant, seeded = await seed_memories(repo, 2)
    forget_the_calls(embedder)
    embedder.generate_embeddings.side_effect = RuntimeError("the batch is refused")

    await ReEmbeddingService(repo, embedder).rebuild_targeted(user_id=tenant)

    texts = [call.args[0] for call in embedder.generate_embedding.await_args_list]
    assert sorted(texts) == sorted(build_embedding_text(memory) for memory in seeded)
    embedder.embed_query.assert_not_awaited()

