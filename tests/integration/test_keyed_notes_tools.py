# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Keyed "living notes" through the service and the tool adapters: what an agent saves, reads back and is told.

The repository keeps the rule (tests/integration/test_qdrant_keyed_notes.py). Here the layers above it are checked: the
service lists the versions of a key for ``get_memory``, leaves a version that a concurrent save already replaced out of the
link graph, and does not warn about the version a save has just replaced; the adapters take ``key`` on create, answer with it,
and refuse it on update.
"""
from uuid import UUID, uuid4

import pytest

from app.config.settings import settings
from app.models.memory_models import MemoryCreate, MemoryCreateResponse, MemoryDetail
from app.routes.mcp.adapters.memory import MemoryToolAdapters
from tests.mcp_adapter_support import (
    capture_adapter_log,
    local_ctx,
    local_tenant_id,
    spy_on_re_embedding,
    spy_on_service,
)

KEY = "deploy-runbook"
SAME_TEXT = "The deploy steps: build the wheel, install it with uv tool, restart the server and check /health."


def note(title: str = "Deploy runbook", *, key: str | None = KEY, project: str | None = "atlas", content: str = SAME_TEXT):
    return MemoryCreate(
        title=title, content=content, context="a living note", keywords=["deploy"], tags=["runbook"], importance=7,
        project=project, key=key,
    )


@pytest.fixture
def tenant_id():
    return local_tenant_id()


@pytest.fixture(autouse=True)
def adapter_log(caplog, monkeypatch):
    capture_adapter_log(caplog, monkeypatch)


@pytest.fixture
def adapters(test_memory_service, memory_repository, tensorrt_embedder, monkeypatch):
    service = spy_on_service(test_memory_service, monkeypatch)
    return MemoryToolAdapters(service, spy_on_re_embedding(memory_repository, tensorrt_embedder))


# ---- the service -----------------------------------------------------------------------------------------------


async def test_get_memory_detail_lists_the_versions_of_the_key_of_the_memory(test_memory_service):
    user_id = uuid4()
    first, _ = await test_memory_service.create_memory(user_id, note(content="Steps, first draft"))
    second, _ = await test_memory_service.create_memory(user_id, note(content="Steps, second draft"))

    detail = await test_memory_service.get_memory_detail(user_id, first.id)

    assert isinstance(detail, MemoryDetail)
    assert (detail.id, detail.key, detail.is_obsolete, detail.superseded_by) == (first.id, KEY, True, second.id)
    assert [version.id for version in detail.history] == [first.id, second.id]
    assert [version.is_obsolete for version in detail.history] == [True, False]
    assert detail.history_total == 2
    live = await test_memory_service.get_memory_detail(user_id, second.id)
    assert [version.id for version in live.history] == [first.id, second.id]
    assert live.model_dump(exclude={"history", "history_total"}) == (
        await test_memory_service.get_memory(user_id, second.id)
    ).model_dump()


async def test_get_memory_detail_of_a_memory_without_a_key_has_no_history(test_memory_service):
    user_id = uuid4()
    plain, _ = await test_memory_service.create_memory(user_id, note(key=None))

    detail = await test_memory_service.get_memory_detail(user_id, plain.id)

    assert (detail.key, detail.history, detail.history_total) == (None, [], 0)


async def test_a_save_that_a_later_id_overtook_is_not_linked_into_the_graph(test_memory_service, monkeypatch):
    monkeypatch.setattr(settings, "MEMORY_NUM_AUTO_LINK", 3)
    user_id = uuid4()
    later, _ = await test_memory_service.create_memory(user_id, note())
    monkeypatch.setattr("uuid.uuid7", lambda: UUID(int=later.id.int - 1))

    overtaken, similar = await test_memory_service.create_memory(user_id, note(content=SAME_TEXT + " Overtaken."))

    assert overtaken.is_obsolete is True
    assert (similar, overtaken.linked_memory_ids) == ([], [])
    assert (await test_memory_service.get_memory(user_id, later.id)).linked_memory_ids == []


async def test_a_live_version_is_linked_by_the_automatic_linking_but_not_to_the_version_it_replaced(
    test_memory_service, monkeypatch,
):
    monkeypatch.setattr(settings, "MEMORY_NUM_AUTO_LINK", 3)
    user_id = uuid4()
    neighbour, _ = await test_memory_service.create_memory(user_id, note("Deploy neighbour", key=None))
    first, _ = await test_memory_service.create_memory(user_id, note())

    second, similar = await test_memory_service.create_memory(user_id, note(content=SAME_TEXT + " Now with a rollback."))

    assert first.id not in [summary.id for summary in similar]  # already obsolete when the linking looked for neighbours
    assert neighbour.id in second.linked_memory_ids
    assert first.id not in second.linked_memory_ids


async def test_the_version_that_a_save_replaced_is_no_obsolete_match_but_one_retired_by_hand_is(
    test_memory_service, monkeypatch,
):
    monkeypatch.setattr(settings, "OBSOLETE_WARNING_ENABLED", True)
    monkeypatch.setattr(settings, "OBSOLETE_WARNING_THRESHOLD", 0.5)
    user_id = uuid4()
    first, _ = await test_memory_service.create_memory(user_id, note())
    by_hand, _ = await test_memory_service.create_memory(user_id, note("Old deploy notes", key=None))
    await test_memory_service.mark_memory_obsolete(user_id, by_hand.id, "outdated")

    second, _ = await test_memory_service.create_memory(user_id, note())

    assert (await test_memory_service.get_memory(user_id, first.id)).superseded_by == second.id
    matches = await test_memory_service.find_obsolete_matches(user_id, second.id)
    assert [match.id for match in matches] == [by_hand.id]


# ---- the adapters ----------------------------------------------------------------------------------------------


async def test_create_memory_answers_with_the_key_and_get_memory_with_the_versions(adapters):
    ctx = local_ctx()
    first = await adapters.create_memory(
        ctx=ctx, title="Deploy runbook", content="Steps v1", context="note", keywords=["deploy"], tags=["runbook"],
        importance=7, project="atlas", key=KEY,
    )
    second = await adapters.create_memory(
        ctx=ctx, title="Deploy runbook", content="Steps v2", context="note", keywords=["deploy"], tags=["runbook"],
        importance=7, project="atlas", key=KEY,
    )

    detail = await adapters.get_memory(ctx=ctx, memory_id=str(first.id))

    assert isinstance(first, MemoryCreateResponse)
    assert (first.key, first.superseded_by) == (KEY, None)
    assert (second.key, second.superseded_by) == (KEY, None)
    assert isinstance(detail, MemoryDetail)
    assert (detail.key, detail.is_obsolete, detail.superseded_by) == (KEY, True, second.id)
    assert [(version.id, version.is_obsolete) for version in detail.history] == [(first.id, True), (second.id, False)]
    assert detail.history_total == 2


async def test_create_memory_says_when_a_save_with_a_later_id_replaced_it_at_once(adapters, monkeypatch):
    ctx = local_ctx()
    later = await adapters.create_memory(
        ctx=ctx, title="Runbook", content="Saved first", context="note", keywords=["x"], tags=["x"], importance=5,
        project="atlas", key=KEY,
    )
    monkeypatch.setattr("uuid.uuid7", lambda: UUID(int=later.id.int - 1))

    overtaken = await adapters.create_memory(
        ctx=ctx, title="Runbook", content="Saved second", context="note", keywords=["x"], tags=["x"], importance=5,
        project="atlas", key=KEY,
    )

    assert overtaken.superseded_by == later.id
    assert overtaken.key == KEY


async def test_update_memory_does_not_take_a_key(adapters, test_memory_service, tenant_id):
    stored, _ = await test_memory_service.create_memory(tenant_id, note())

    with pytest.raises(ValueError) as refused:
        await adapters.update_memory(ctx=local_ctx(), memory_id=str(stored.id), key="another-key")

    assert str(refused.value) == "update_memory got unexpected parameter(s): key"
    assert (await test_memory_service.get_memory(tenant_id, stored.id)).key == KEY
