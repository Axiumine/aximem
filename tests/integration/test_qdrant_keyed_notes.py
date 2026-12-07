# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Keyed "living notes" on a real Qdrant node: one live memory per tenant, project and key, the earlier ones kept as history.

``create_memory`` with a ``key`` inserts the new memory and then settles the key (``QdrantMemoryWriteMixin._settle_key``):
it reads every live memory of the key, completely, and marks each one but the greatest id obsolete, superseded by the next
one. Qdrant has no unique constraint, so the properties below are the whole guarantee, and the tests that race writers are
the ones that matter:

- when every save under a key has finished, exactly one memory of it is live, and no text was lost (every save is in the
  store, every ``superseded_by`` names a memory of the key);
- a save that a concurrent save with a later id overtook comes back already obsolete, and a version a writer left live (it
  died before it settled) is retired by the next save;
- two saves that mark the same version mark it once;
- keys are separate per tenant, per project and for a note without a project.
"""
import asyncio
import itertools
import re
from uuid import UUID, uuid4

import pytest

from app.exceptions import ConflictError
from app.models.memory_models import Memory, MemoryCreate
from app.repositories.qdrant import client as client_module
from app.repositories.qdrant import memory_reads
from app.repositories.qdrant.memory_writes import KEY_OBSOLETE_REASON
from app.repositories.qdrant.store import VERSION_KEY, Scope

KEY = "deploy-runbook"
PROJECT = "atlas"
WRITERS = 6


def note(version: str, *, key: str | None = KEY, project: str | None = PROJECT) -> MemoryCreate:
    return MemoryCreate(
        title="Deploy runbook", content=f"The deploy steps, {version}", context="a living note", keywords=["deploy"],
        tags=["runbook"], importance=7, project=project, key=key,
    )


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(client_module, "RETRY_BACKOFF_SECONDS", 0)


@pytest.fixture
async def repo(memory_repository):
    return memory_repository


async def live_ids(repo, tenant: UUID, *, key: str | None = KEY, project: str | None = PROJECT) -> list[UUID]:
    """The live memories of a key, read through the listing (not through the code under test), oldest first."""
    live, _ = await repo.list_memories(tenant, 100, project=project, sort_by="created_at", sort_order="asc")
    return [memory.id for memory in live if memory.key == key and memory.project == project]


async def stored_version(repo, tenant: UUID, memory_id: UUID) -> int:
    [point] = await repo.store.get(Scope.of(tenant), repo.memories, [memory_id])
    return int(point.payload[VERSION_KEY])


async def leave_unsettled(repo, monkeypatch, tenant: UUID, *notes: MemoryCreate) -> list:
    """Save the notes as writers that died before they settled: each one is inserted and left live."""
    with monkeypatch.context() as patch:
        async def skip(_user_id, memory, _key):
            return memory

        patch.setattr(repo, "_settle_key", skip)
        return [await repo.create_memory(tenant, each) for each in notes]


# ---- one writer ------------------------------------------------------------------------------------------------


async def test_saving_again_under_a_key_makes_the_new_memory_live_and_retires_the_old_one(repo):
    tenant = uuid4()

    first = await repo.create_memory(tenant, note("v1"))
    second = await repo.create_memory(tenant, note("v2"))

    assert (first.key, first.is_obsolete, first.superseded_by) == (KEY, False, None)
    assert (second.key, second.is_obsolete, second.superseded_by) == (KEY, False, None)
    retired = await repo.get_memory_by_id(tenant, first.id)
    assert retired.is_obsolete is True
    assert retired.superseded_by == second.id
    assert retired.obsolete_reason == KEY_OBSOLETE_REASON
    assert retired.obsoleted_at is not None
    assert retired.content == "The deploy steps, v1"  # nothing is lost: the old text is the history
    assert await live_ids(repo, tenant) == [second.id]
    assert (await repo.get_memory_by_id(tenant, second.id)).is_obsolete is False


async def test_a_search_finds_only_the_live_version(repo):
    tenant = uuid4()
    first = await repo.create_memory(tenant, note("v1"))
    second = await repo.create_memory(tenant, note("v2"))

    found = await repo.search(tenant, "deploy runbook steps", "which steps", 10, None, PROJECT, None)

    assert [memory.id for memory in found] == [second.id]
    assert first.id not in [memory.id for memory in found]


async def test_the_versions_of_a_note_form_a_chain_that_ends_at_the_live_one(repo):
    tenant = uuid4()
    versions = [await repo.create_memory(tenant, note(f"v{number}")) for number in (1, 2, 3)]

    stored = [await repo.get_memory_by_id(tenant, version.id) for version in versions]

    assert [memory.is_obsolete for memory in stored] == [True, True, False]
    assert [memory.superseded_by for memory in stored] == [versions[1].id, versions[2].id, None]


async def test_the_history_of_a_note_lists_every_version_oldest_first(repo):
    tenant = uuid4()
    versions = [await repo.create_memory(tenant, note(f"v{number}")) for number in (1, 2, 3)]
    stored = [await repo.get_memory_by_id(tenant, version.id) for version in versions]

    history, total = await repo.key_history(tenant, stored[2])

    assert [version.id for version in history] == [version.id for version in versions]
    assert [version.is_obsolete for version in history] == [True, True, False]
    assert [version.superseded_by for version in history] == [versions[1].id, versions[2].id, None]
    assert [version.title for version in history] == ["Deploy runbook"] * 3
    assert [version.created_at for version in history] == [memory.created_at for memory in stored]
    assert total == 3


async def test_a_memory_without_a_key_is_never_retired_and_has_no_history(repo):
    tenant = uuid4()

    first = await repo.create_memory(tenant, note("v1", key=None))
    second = await repo.create_memory(tenant, note("v1", key=None))
    keyed = await repo.create_memory(tenant, note("v1"))

    assert (first.key, second.key) == (None, None)
    assert await live_ids(repo, tenant, key=None) == [first.id, second.id]
    assert await live_ids(repo, tenant) == [keyed.id]
    assert await repo.key_history(tenant, first) == ([], 0)


async def test_the_history_lists_the_newest_versions_and_counts_them_all(repo, monkeypatch):
    monkeypatch.setattr(memory_reads, "KEY_HISTORY_LIMIT", 2)
    tenant = uuid4()
    versions = [await repo.create_memory(tenant, note(f"v{number}")) for number in (1, 2, 3)]

    history, total = await repo.key_history(tenant, versions[0])

    assert [version.id for version in history] == [versions[1].id, versions[2].id]
    assert total == 3


# ---- who shares a key ------------------------------------------------------------------------------------------


async def test_a_key_is_kept_apart_by_project_by_no_project_and_by_name(repo):
    tenant = uuid4()
    atlas = await repo.create_memory(tenant, note("v1"))
    other_project = await repo.create_memory(tenant, note("v1", project="borealis"))
    no_project = await repo.create_memory(tenant, note("v1", project=None))
    other_key = await repo.create_memory(tenant, note("v1", key="rollback"))

    newer_atlas = await repo.create_memory(tenant, note("v2"))
    newer_no_project = await repo.create_memory(tenant, note("v2", project=None))

    assert await live_ids(repo, tenant) == [newer_atlas.id]
    assert await live_ids(repo, tenant, project="borealis") == [other_project.id]
    assert await live_ids(repo, tenant, project=None) == [newer_no_project.id]
    assert await live_ids(repo, tenant, key="rollback") == [other_key.id]
    assert (await repo.get_memory_by_id(tenant, atlas.id)).superseded_by == newer_atlas.id
    assert (await repo.get_memory_by_id(tenant, no_project.id)).superseded_by == newer_no_project.id
    assert (await repo.get_memory_by_id(tenant, other_project.id)).is_obsolete is False
    assert (await repo.get_memory_by_id(tenant, other_key.id)).is_obsolete is False


async def test_two_tenants_with_the_same_project_and_key_never_touch_each_other(repo):
    mine, theirs = uuid4(), uuid4()
    mine_first = await repo.create_memory(mine, note("mine v1"))
    theirs_first = await repo.create_memory(theirs, note("theirs v1"))

    mine_second = await repo.create_memory(mine, note("mine v2"))

    assert await live_ids(repo, mine) == [mine_second.id]
    assert await live_ids(repo, theirs) == [theirs_first.id]
    assert (await repo.get_memory_by_id(mine, mine_first.id)).superseded_by == mine_second.id
    assert (await repo.get_memory_by_id(theirs, theirs_first.id)).is_obsolete is False
    history, total = await repo.key_history(theirs, theirs_first)
    assert ([version.id for version in history], total) == ([theirs_first.id], 1)
    theirs_second = await repo.create_memory(theirs, note("theirs v2"))
    assert (await repo.get_memory_by_id(theirs, theirs_first.id)).superseded_by == theirs_second.id
    assert await live_ids(repo, mine) == [mine_second.id]


# ---- writers that race -----------------------------------------------------------------------------------------


def hold_saves_until_all_are_inserted(monkeypatch, store, parties: int) -> None:
    """Make the first ``parties`` inserts wait for each other after they wrote, so every save is live before any settles."""
    barrier = asyncio.Barrier(parties)
    waiting = 0
    original = store.insert

    async def gated(*args, **kwargs):
        nonlocal waiting
        await original(*args, **kwargs)
        if waiting < parties:
            waiting += 1
            await barrier.wait()

    monkeypatch.setattr(store, "insert", gated)


async def assert_chain_is_valid(stored: dict[UUID, Memory]) -> None:
    """Every memory but the greatest id is retired, names a later memory of the key, and says why."""
    ids = sorted(stored)
    for memory_id in ids[:-1]:
        assert stored[memory_id].superseded_by in ids
        assert stored[memory_id].superseded_by > memory_id
        assert stored[memory_id].obsolete_reason == KEY_OBSOLETE_REASON


async def assert_one_live_and_nothing_lost(repo, tenant: UUID, saved: list) -> UUID:
    """Exactly one live memory of the key, the greatest id; every save is stored and every retired one names a later one."""
    ids = sorted(memory.id for memory in saved)
    stored = {memory_id: await repo.get_memory_by_id(tenant, memory_id) for memory_id in ids}
    live = [memory_id for memory_id, memory in stored.items() if not memory.is_obsolete]
    assert live == [ids[-1]]
    assert await live_ids(repo, tenant) == live
    await assert_chain_is_valid(stored)
    assert {memory.content for memory in stored.values()} == {memory.content for memory in saved}
    history, total = await repo.key_history(tenant, stored[ids[-1]])
    assert (sorted(version.id for version in history), total) == (ids, len(ids))
    return live[0]


async def test_writers_that_save_at_once_leave_one_live_memory_and_lose_no_text(repo, monkeypatch):
    tenant = uuid4()
    hold_saves_until_all_are_inserted(monkeypatch, repo.store, WRITERS)

    saved = await asyncio.gather(*(repo.create_memory(tenant, note(f"writer {number}")) for number in range(WRITERS)))

    live = await assert_one_live_and_nothing_lost(repo, tenant, saved)
    # What each writer is told is true: its memory comes back retired exactly when it is not the live one
    assert {memory.id for memory in saved if not memory.is_obsolete} == {live}
    for memory in saved:
        if memory.id != live:
            assert memory.is_obsolete is True
            assert memory.superseded_by is not None


@pytest.mark.parametrize("round_number", range(3))
async def test_writers_that_are_not_held_together_leave_one_live_memory_too(repo, round_number):
    tenant = uuid4()
    for step in range(2):  # a note that already has a live version when the writers come
        await repo.create_memory(tenant, note(f"earlier {step}"))

    saved = await asyncio.gather(*(repo.create_memory(tenant, note(f"round {round_number} writer {n}")) for n in range(4)))

    ids = [memory.id for memory in saved]
    live = await live_ids(repo, tenant)
    assert len(live) == 1
    assert live[0] == max(ids)
    # the two earlier versions and every writer's text are all in the store
    history, total = await repo.key_history(tenant, saved[0])
    assert total == 6
    assert {version.id for version in history} >= set(ids)
    assert [version.is_obsolete for version in history].count(False) == 1


async def test_two_saves_that_mark_the_same_version_leave_it_marked_once(repo, monkeypatch):
    tenant = uuid4()
    a, b = await leave_unsettled(repo, monkeypatch, tenant, note("a"), note("b"))
    assert await live_ids(repo, tenant) == [a.id, b.id]  # the window: two live memories until a save settles
    hold_saves_until_all_are_inserted(monkeypatch, repo.store, 2)
    barrier = asyncio.Barrier(2)
    marking = repo.mark_obsolete

    async def together(*args, **kwargs):
        await barrier.wait()  # both settlers have listed a, b, c and d before either marks one
        return await marking(*args, **kwargs)

    monkeypatch.setattr(repo, "mark_obsolete", together)

    c, d = await asyncio.gather(repo.create_memory(tenant, note("c")), repo.create_memory(tenant, note("d")))

    assert await live_ids(repo, tenant) == [max(c.id, d.id)]
    ids = sorted([a.id, b.id, c.id, d.id])
    for older, newer in itertools.pairwise(ids):
        assert (await repo.get_memory_by_id(tenant, older)).superseded_by == newer
        assert await stored_version(repo, tenant, older) == 2  # created at 1, marked once


async def test_a_save_that_a_later_id_overtook_comes_back_retired(repo, monkeypatch):
    tenant = uuid4()
    later = await repo.create_memory(tenant, note("saved first, greater id"))
    smaller = UUID(int=later.id.int - 1)
    monkeypatch.setattr("uuid.uuid7", lambda: smaller)

    overtaken = await repo.create_memory(tenant, note("saved second, smaller id"))

    assert overtaken.id == smaller
    assert overtaken.is_obsolete is True
    assert overtaken.superseded_by == later.id
    assert overtaken.obsolete_reason == KEY_OBSOLETE_REASON
    assert await live_ids(repo, tenant) == [later.id]
    assert (await repo.get_memory_by_id(tenant, smaller)).content == "The deploy steps, saved second, smaller id"


async def test_versions_that_writers_left_live_are_chained_and_retired_by_the_next_save(repo, monkeypatch):
    tenant = uuid4()
    a, b, c = await leave_unsettled(repo, monkeypatch, tenant, note("a"), note("b"), note("c"))
    assert await live_ids(repo, tenant) == [a.id, b.id, c.id]

    d = await repo.create_memory(tenant, note("d"))

    assert await live_ids(repo, tenant) == [d.id]
    assert [(await repo.get_memory_by_id(tenant, memory.id)).superseded_by for memory in (a, b, c)] == [b.id, c.id, d.id]


async def test_an_obsolete_version_that_a_user_retired_by_hand_is_left_as_it_is(repo):
    tenant = uuid4()
    first = await repo.create_memory(tenant, note("v1"))
    await repo.mark_obsolete(tenant, first.id, "wrong", None)

    second = await repo.create_memory(tenant, note("v2"))

    assert (await repo.get_memory_by_id(tenant, first.id)).obsolete_reason == "wrong"
    assert (await repo.get_memory_by_id(tenant, first.id)).superseded_by is None
    assert await live_ids(repo, tenant) == [second.id]


# ---- a settle that cannot finish -------------------------------------------------------------------------------


async def cannot_scan(*_args, **_kwargs):
    raise ConflictError("the replicas disagree")
    yield  # the iterate that fails is an async generator, like the real one


async def cannot_mark(*_args, **_kwargs):
    raise ConflictError("the replicas disagree")


def break_the_settle(repo, patch, failing: str) -> None:
    """Make a settle fail as a mark that conflicts, or a scan whose replicas never agree, would."""
    if failing == "iterate":
        patch.setattr(repo.store, "iterate", cannot_scan)
    else:
        patch.setattr(repo, "mark_obsolete", cannot_mark)


async def save_that_cannot_settle(repo, monkeypatch, tenant: UUID, failing: str) -> tuple[UUID, str]:
    """A second save under the key whose settle fails: the id of the memory it stored, and the text of the error."""
    with monkeypatch.context() as patch:
        break_the_settle(repo, patch, failing)
        with pytest.raises(ConflictError) as raised:
            await repo.create_memory(tenant, note("v2"))
    message = str(raised.value)
    return UUID(re.match(r"Memory ([0-9a-f-]{36}) was saved", message).group(1)), message


@pytest.mark.parametrize("failing", ["mark_obsolete", "iterate"])
async def test_a_settle_that_cannot_finish_says_the_memory_was_saved_and_names_it(repo, monkeypatch, failing):
    tenant = uuid4()
    first = await repo.create_memory(tenant, note("v1"))

    saved, message = await save_that_cannot_settle(repo, monkeypatch, tenant, failing)

    assert f"saved under the key '{KEY}'" in message
    assert "more than one is live for now" in message
    assert "the replicas disagree" in message
    assert "The next save under the key retires them." in message
    assert (await repo.get_memory_by_id(tenant, saved)).content == "The deploy steps, v2"  # stored, not lost
    assert await live_ids(repo, tenant) == [first.id, saved]


@pytest.mark.parametrize("failing", ["mark_obsolete", "iterate"])
async def test_the_next_save_retires_the_versions_that_a_failed_settle_left_live(repo, monkeypatch, failing):
    tenant = uuid4()
    first = await repo.create_memory(tenant, note("v1"))
    saved, _message = await save_that_cannot_settle(repo, monkeypatch, tenant, failing)

    third = await repo.create_memory(tenant, note("v3"))

    assert await live_ids(repo, tenant) == [third.id]
    assert (await repo.get_memory_by_id(tenant, first.id)).superseded_by == saved
    assert (await repo.get_memory_by_id(tenant, saved)).superseded_by == third.id
