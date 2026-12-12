# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The REST routes of the memories, for living notes: ``POST`` with a ``key`` and ``GET`` of a version, over a real service.

The routes are registered on a real server (``memories.register``) with the real registry and a ``MemoryService`` on the
Qdrant repository, and driven through the ASGI application without a credential, as a server on loopback serves them
(``AUTH_MODE=none``, the single local tenant). The same behaviour is checked end to end in
tests/e2e/test_memories_rest_routes_e2e.py; this file is in the selection of the mutation gate, which that one is not.
"""
from uuid import UUID, uuid4

import httpx
import pytest

from app.config.settings import settings
from app.routes.api import memories
from app.routes.mcp.scope_resolver import parse_scopes, resolve_permitted_tools
from app.routes.mcp.tool_metadata_registry import register_all_tools_metadata
from app.routes.mcp.tool_registry import ToolRegistry
from app.routes.server_state import AximemMCP
from app.services.memory_service import MemoryService
from app.services.re_embedding_service import ReEmbeddingService

API = "/api/v1/memories"
MEMORY = {
    "title": "Deploy runbook", "content": "The deploy steps", "context": "a living note", "keywords": ["deploy"],
    "tags": ["runbook"], "importance": 7, "project": "atlas", "key": "deploy-runbook",
}


@pytest.fixture
async def http(memory_repository, tensorrt_embedder, monkeypatch):
    monkeypatch.setattr(settings, "AUTH_MODE", "none")
    monkeypatch.setattr(settings, "MEMORY_NUM_AUTO_LINK", 0)
    monkeypatch.setattr(settings, "DEFAULT_TENANT", f"living-notes-{uuid4()}")  # a tenant of this test alone
    service = MemoryService(memory_repository)
    registry = ToolRegistry()
    register_all_tools_metadata(
        registry=registry, memory_service=service,
        re_embedding_service=ReEmbeddingService(memory_repository, tensorrt_embedder),
        size_limit=memory_repository.size_limit(),
    )
    mcp = AximemMCP("rest-living-notes")
    mcp.registry = registry
    mcp.memory_service = service
    mcp.token_cache = None
    scopes = parse_scopes("*")
    mcp._instance_permitted_tools = resolve_permitted_tools(scopes, registry)
    mcp._instance_scopes = scopes
    memories.register(mcp)
    transport = httpx.ASGITransport(app=mcp.http_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8123") as client:
        yield client


async def test_a_create_with_a_key_answers_with_the_key_and_a_second_one_retires_the_first(http):
    first = await http.post(API, json={**MEMORY, "content": "Steps, v1"})
    second = await http.post(API, json={**MEMORY, "content": "Steps, v2"})

    assert (first.status_code, second.status_code) == (201, 201)
    assert (first.json()["key"], first.json()["superseded_by"]) == ("deploy-runbook", None)
    assert (second.json()["key"], second.json()["superseded_by"]) == ("deploy-runbook", None)
    old = (await http.get(f"{API}/{first.json()['id']}")).json()
    assert (old["key"], old["is_obsolete"], old["superseded_by"]) == ("deploy-runbook", True, second.json()["id"])


async def test_a_create_that_a_later_id_overtook_answers_with_the_memory_that_replaced_it(http, monkeypatch):
    later = (await http.post(API, json={**MEMORY, "content": "Saved first"})).json()
    monkeypatch.setattr("uuid.uuid7", lambda: UUID(int=UUID(later["id"]).int - 1))

    overtaken = await http.post(API, json={**MEMORY, "content": "Saved second"})

    assert overtaken.status_code == 201
    assert overtaken.json()["superseded_by"] == later["id"]


async def test_a_get_lists_the_versions_of_the_key_oldest_first(http):
    first = (await http.post(API, json={**MEMORY, "content": "Steps, v1"})).json()
    second = (await http.post(API, json={**MEMORY, "content": "Steps, v2"})).json()

    body = (await http.get(f"{API}/{second['id']}")).json()

    assert [version["id"] for version in body["history"]] == [first["id"], second["id"]]
    assert [version["is_obsolete"] for version in body["history"]] == [True, False]
    assert [version["superseded_by"] for version in body["history"]] == [second["id"], None]
    assert body["history_total"] == 2
    listed = (await http.get(API, params={"project": "atlas"})).json()["memories"]
    assert [memory["id"] for memory in listed if memory["key"] == "deploy-runbook"] == [second["id"]]


async def test_a_get_of_a_memory_without_a_key_has_an_empty_history(http):
    created = (await http.post(API, json={**MEMORY, "key": None})).json()

    body = (await http.get(f"{API}/{created['id']}")).json()

    assert (created["key"], body["key"], body["history"], body["history_total"]) == (None, None, [], 0)


async def test_a_get_of_a_missing_memory_is_a_404(http):
    response = await http.get(f"{API}/{uuid4()}")

    assert (response.status_code, response.json()) == (404, {"error": "Memory not found"})


@pytest.mark.parametrize("key", ["", "   ", "k" * 201])
async def test_a_blank_or_too_long_key_is_a_bad_request(http, key):
    response = await http.post(API, json={**MEMORY, "key": key})

    assert response.status_code == 400
