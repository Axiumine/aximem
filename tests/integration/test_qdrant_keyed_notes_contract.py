# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Keyed living notes in Qdrant: what the settle step and the history ask of the node, exactly.

The repository writes and reads through the store, so the tests note the calls it makes there (see
``tests/memory_writes_support.py``). Which memories come out live is proved by tests/integration/test_qdrant_keyed_notes.py;
here the requests are pinned: a memory without a key settles nothing, a keyed save scans the live memories of its key in its
project completely and through a majority of the replicas, and the history is a count and a newest-first read of payload fields.
"""
import pytest

from app.repositories.qdrant.memory_reads import KEY_HISTORY_LIMIT
from app.repositories.qdrant.store import Scope, Where, equals, is_empty
from tests.memory_writes_support import a_memory, build_world, made

KEY = "deploy-runbook"


@pytest.fixture
async def world(isolated_stack, embedding_spy):
    return build_world(isolated_stack, embedding_spy)


def live_of_key(project: str | None) -> Where:
    return Where(must=(
        equals("key", KEY),
        equals("project", project) if project else is_empty("project"),
        equals("is_obsolete", False),
    ))


async def test_a_memory_without_a_key_is_one_insert_and_settles_nothing(world):
    repo, _stack, tenant, spy, _embedder = world

    await repo.create_memory(tenant, a_memory("Plain", project="alpha"))

    assert [call[0] for call in spy.calls] == ["insert"]


@pytest.mark.parametrize("project", ["alpha", None])
async def test_a_keyed_save_scans_the_live_memories_of_its_key_and_project_completely_and_reads_itself_back(world, project):
    repo, _stack, tenant, spy, _embedder = world

    saved = await repo.create_memory(tenant, a_memory("Keyed", project=project, key=KEY))

    scan, links = made(spy.calls, "iterate")  # the second one reads the links of the memory that is read back
    assert scan[1] == (Scope.of(tenant), repo.memories, live_of_key(project))
    assert scan[2] == {"with_payload": False, "quorum": True}
    assert links[1][:2] == (Scope.of(tenant), repo.links)
    assert [call[0] for call in spy.calls][:2] == ["insert", "iterate"]
    assert made(spy.calls, "get_agreed")[-1][1] == (Scope.of(tenant), repo.memories, [saved.id])


async def test_the_history_is_a_count_and_a_newest_first_read_of_the_version_fields(world):
    repo, _stack, tenant, spy, _embedder = world
    first = await repo.create_memory(tenant, a_memory("Keyed", project="alpha", key=KEY))
    await repo.create_memory(tenant, a_memory("Keyed", project="alpha", key=KEY))
    spy.calls.clear()

    await repo.key_history(tenant, first)

    where = Where(must=(equals("key", KEY), equals("project", "alpha")))
    assert [call[0] for call in spy.calls] == ["count", "scroll"]
    assert spy.calls[0][1] == (Scope.of(tenant), repo.memories, where)
    assert spy.calls[1][1] == (Scope.of(tenant), repo.memories, where)
    assert spy.calls[1][2] == {
        "limit": KEY_HISTORY_LIMIT, "order_by": ("created_at", "desc"),
        "with_payload": ["title", "created_at", "is_obsolete", "superseded_by"],
    }


async def test_the_history_of_a_memory_without_a_key_reads_nothing(world):
    repo, _stack, tenant, spy, _embedder = world
    plain = await repo.create_memory(tenant, a_memory("Plain"))
    spy.calls.clear()

    assert await repo.key_history(tenant, plain) == ([], 0)
    assert spy.calls == []


def test_the_history_limit_is_fifty_versions():
    assert KEY_HISTORY_LIMIT == 50
