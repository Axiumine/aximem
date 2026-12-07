# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Living notes beside hybrid search and the size limit: what the three features do together.

A memory saved under a key retires the version it replaces, and a search (the dense leg, the keyword leg and the reranker)
carries the filter ``is_obsolete == false`` on every leg, so the exact token of a living note finds its newest version once
and never an older one. The note stays findable after an export and an import and after a re-embedding copy into a new
generation, which must carry the key and build the full-text index again. The size limit of a memory (445 tokens) applies
to every version: a save under a key that is over it is refused before anything is read or written, so the live version
stays live. The node, the embedder and the reranker are the real ones.
"""
from uuid import UUID

import pytest

from app.config.settings import settings
from app.exceptions import MemoryTooLongError
from app.models.memory_models import MemoryCreate
from app.repositories.qdrant.archive import QdrantArchiveAdapter
from app.repositories.qdrant.store import SYSTEM
from app.utils.embedding_helpers import build_embedding_text
from tests.memory_search_support import a_memory, ask, build_world, seed
from tests.token_limit_support import memory_with_tokens

KEY = "nightly-build"
LIMIT = 445
LONG_NOTE = (
    "The nightly build pipeline compiles the importer, runs the unit tests, packs the container image and uploads the "
    "artifacts to the registry. When the registry is slow the upload step is retried three times with a growing delay. "
) * 3
CANDIDATES = 20  # DENSE_SEARCH_CANDIDATES, the size of each leg


def version(label: str) -> MemoryCreate:
    """A version of a long living note that names an issue and a host once, in its last sentence."""
    return a_memory(
        "Nightly build pipeline",
        content=f"{LONG_NOTE}Version {label}. Related: see #2335 for the retry bug. The registry mirror runs on db77.",
        context="Build notes", keywords=["build"], tags=["ci"], project="atlas", key=KEY,
    )


def triage(number: int) -> MemoryCreate:
    return a_memory(
        f"Issue #{number} triage", content=f"Triaged issue #{number}: labelled, assigned and scheduled for the next sprint.",
    )


@pytest.fixture
def world(isolated_stack, embedding_spy, tensorrt_embedder, tensorrt_reranker, monkeypatch):
    built = build_world(isolated_stack, embedding_spy, tensorrt_embedder, tensorrt_reranker, monkeypatch)
    monkeypatch.setattr(settings, "LEXICAL_SEARCH_ENABLED", True)
    return built


@pytest.fixture
async def versions(world) -> tuple[UUID, UUID]:
    """Forty short notes about issues, then two saves of the long living note: the second one is the live version."""
    await seed(world, *(triage(2300 + index) for index in range(40)))
    [first] = await seed(world, version("one"))
    [second] = await seed(world, version("two"))
    return first.id, second.id


async def found_by_the_token(world) -> list[UUID]:
    return [memory.id for memory, _ in await ask(world, "#2335", k=5)]


async def lose_the_data(stack) -> None:
    """Delete every memory and link, as in a Qdrant that lost its data."""
    for collection in (stack.schema.names.live, stack.schema.names.links):
        ids = [point.id async for point in stack.store.iterate(SYSTEM, collection, with_payload=False)]
        await stack.store.delete(SYSTEM, collection, ids)


async def change_the_copy(how: str, world, isolated_stack, tensorrt_embedder, tmp_path) -> None:
    """Put the notes through an export and an import, or through a re-embedding copy, or leave them as they were saved."""
    if how == "import":
        adapter = QdrantArchiveAdapter(isolated_stack.store, isolated_stack.schema, lambda: tensorrt_embedder)
        path = tmp_path / "notes.jsonl"
        await adapter.export_memories(path)
        await lose_the_data(isolated_stack)
        await adapter.import_memories(path)
    elif how == "re-embed":
        repo = world.repo
        source = await repo.live_generation()
        target = await repo.create_generation()
        outdated, _ = await repo.outdated_in(source, target, 100, None)
        vectors = [await tensorrt_embedder.generate_embedding(text=build_embedding_text(stored.memory)) for stored in outdated]
        await repo.copy_into(target, list(zip(outdated, vectors, strict=True)))
        await repo.activate_generation(target)


@pytest.mark.parametrize(
    "how", ["as saved", "import", "re-embed"], ids=["as saved", "after an export and an import", "after a re-embedding copy"],
)
async def test_the_token_of_a_living_note_finds_its_live_version_and_never_the_one_it_replaced(
    world, versions, isolated_stack, tensorrt_embedder, tmp_path, monkeypatch, how,
):
    first, second = versions
    await change_the_copy(how, world, isolated_stack, tensorrt_embedder, tmp_path)

    monkeypatch.setattr(settings, "LEXICAL_SEARCH_ENABLED", False)
    dense_only = [memory.id for memory, _ in await ask(world, "#2335", k=CANDIDATES)]
    monkeypatch.setattr(settings, "LEXICAL_SEARCH_ENABLED", True)
    hybrid = await found_by_the_token(world)

    assert second not in dense_only  # the premise: the vector alone does not find the note among the forty short ones
    assert second in hybrid
    assert first not in hybrid  # the obsolete version carries the same token, and no leg returns it
    stored = await world.repo.get_memory_by_id(world.tenant, second)
    assert (stored.key, stored.is_obsolete) == (KEY, False)


async def test_a_save_under_a_key_over_the_size_limit_is_refused_and_the_live_version_stays_live(world, tensorrt_embedder):
    at_the_limit = memory_with_tokens(tensorrt_embedder, LIMIT, project="atlas", key=KEY)
    over = memory_with_tokens(tensorrt_embedder, LIMIT + 1, project="atlas", key=KEY)
    first = await world.repo.create_memory(world.tenant, at_the_limit)
    world.store.calls.clear()

    with pytest.raises(MemoryTooLongError) as refused:
        await world.repo.create_memory(world.tenant, over)

    assert (refused.value.tokens, refused.value.limit) == (LIMIT + 1, LIMIT)
    assert world.store.calls == []  # refused before the key was read, so before any version could be retired
    live = await world.repo.get_memory_by_id(world.tenant, first.id)
    assert (live.is_obsolete, live.superseded_by) == (False, None)
    assert (await world.repo.key_history(world.tenant, live))[1] == 1


async def test_every_version_of_a_living_note_may_be_as_long_as_the_limit(world, tensorrt_embedder):
    first = await world.repo.create_memory(
        world.tenant, memory_with_tokens(tensorrt_embedder, LIMIT, project="atlas", key=KEY),
    )

    second = await world.repo.create_memory(
        world.tenant, memory_with_tokens(tensorrt_embedder, LIMIT, title="Limit again", project="atlas", key=KEY),
    )

    assert (await world.repo.get_memory_by_id(world.tenant, first.id)).superseded_by == second.id
    assert (await world.repo.get_memory_by_id(world.tenant, second.id)).is_obsolete is False
