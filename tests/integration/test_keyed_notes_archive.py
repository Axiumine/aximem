# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The key of a living note and its chain survive an export and an import, and a re-embedding copy.

An import stores the memories as they were exported (it creates no new version and settles nothing), so the key, the
obsolete flags and every ``superseded_by`` come back as they were, and a save under the key afterwards chains onto the
imported live version. A re-embedding copy writes the same payload into a new generation.
"""
import json
from uuid import uuid4

import pytest

from app.models.memory_models import MemoryCreate
from app.repositories.qdrant.archive import QdrantArchiveAdapter
from app.repositories.qdrant.store import SYSTEM
from app.utils.embedding_helpers import build_embedding_text

KEY = "deploy-runbook"


def note(version: str, *, key: str | None = KEY) -> MemoryCreate:
    return MemoryCreate(
        title="Deploy runbook", content=f"The deploy steps, {version}", context="a living note", keywords=["deploy"],
        tags=["runbook"], importance=7, project="atlas", key=key,
    )


@pytest.fixture
async def world(isolated_stack, tensorrt_embedder):
    repo = isolated_stack.memory_repository(tensorrt_embedder)
    tenant = uuid4()
    versions = [await repo.create_memory(tenant, note(f"v{number}")) for number in (1, 2, 3)]
    plain = await repo.create_memory(tenant, note("plain", key=None))
    return repo, tenant, versions, plain


def exported_memories(path) -> dict[str, dict]:
    records = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    return {record["memory"]["id"]: record["memory"] for record in records if record["kind"] == "memory"}


async def lose_the_data(stack) -> None:
    """Delete every memory and link, as in a Qdrant that lost its data."""
    for collection in (stack.schema.names.live, stack.schema.names.links):
        ids = [point.id async for point in stack.store.iterate(SYSTEM, collection, with_payload=False)]
        await stack.store.delete(SYSTEM, collection, ids)


@pytest.fixture
async def exported(world, isolated_stack, tensorrt_embedder, tmp_path):
    adapter = QdrantArchiveAdapter(isolated_stack.store, isolated_stack.schema, lambda: tensorrt_embedder)
    path = tmp_path / "notes.jsonl"
    await adapter.export_memories(path)
    return adapter, path


async def test_an_export_carries_the_key_the_flags_and_the_chain_of_every_version(world, exported):
    _repo, _tenant, versions, plain = world
    _adapter, path = exported

    memories = exported_memories(path)

    assert [memories[str(version.id)]["key"] for version in versions] == [KEY, KEY, KEY]
    assert [memories[str(version.id)]["is_obsolete"] for version in versions] == [True, True, False]
    assert [memories[str(version.id)]["superseded_by"] for version in versions] == [
        str(versions[1].id), str(versions[2].id), None,
    ]
    assert memories[str(plain.id)]["key"] is None


@pytest.fixture
async def imported(world, exported, isolated_stack):
    """The notes after the data was lost and the export was imported."""
    adapter, path = exported
    await lose_the_data(isolated_stack)
    return await adapter.import_memories(path)


async def test_an_import_restores_the_key_the_flags_and_the_chain(world, imported):
    repo, tenant, versions, plain = world

    restored = [await repo.get_memory_by_id(tenant, version.id) for version in versions]

    assert imported.memories == 4
    assert [memory.key for memory in restored] == [KEY, KEY, KEY]
    assert [memory.is_obsolete for memory in restored] == [True, True, False]
    assert [memory.superseded_by for memory in restored] == [versions[1].id, versions[2].id, None]
    assert (await repo.get_memory_by_id(tenant, plain.id)).key is None
    history, total = await repo.key_history(tenant, restored[2])
    assert ([version.id for version in history], total) == ([version.id for version in versions], 3)


async def test_a_save_after_an_import_chains_onto_the_imported_live_version(world, imported):
    repo, tenant, versions, _plain = world

    fourth = await repo.create_memory(tenant, note("v4"))

    assert (await repo.get_memory_by_id(tenant, versions[2].id)).superseded_by == fourth.id
    assert (await repo.get_memory_by_id(tenant, fourth.id)).is_obsolete is False
    assert (await repo.key_history(tenant, fourth))[1] == 4


async def test_a_re_embedding_copy_carries_the_key_into_the_new_generation(world, tensorrt_embedder):
    repo, tenant, versions, _plain = world
    source = await repo.live_generation()
    target = await repo.create_generation()
    outdated, _ = await repo.outdated_in(source, target, 100, None)
    vectors = [await tensorrt_embedder.generate_embedding(text=build_embedding_text(stored.memory)) for stored in outdated]

    copied = await repo.copy_into(target, list(zip(outdated, vectors, strict=True)))
    await repo.activate_generation(target)

    assert copied == 4
    moved = [await repo.get_memory_by_id(tenant, version.id) for version in versions]
    assert [memory.key for memory in moved] == [KEY, KEY, KEY]
    assert [memory.superseded_by for memory in moved] == [versions[1].id, versions[2].id, None]

    fourth = await repo.create_memory(tenant, note("v4"))  # the new generation has the key index: the settle finds the live version

    assert (await repo.get_memory_by_id(tenant, versions[2].id)).superseded_by == fourth.id
