# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The layout guard on a real Qdrant node with the real TensorRT embedder: the profile of the embedder is recorded,
checked at every start, and written again by ``aximem-admin re-embed``.

Stored vectors are comparable with a query vector only when the same model made them with the same pooling and the
same prefixes. These tests change the settings that describe the profile (the real embedder keeps the vectors it
has, which is all the bookkeeping needs) and show the refusal of a start, the CLI run that records the new profile,
a collection that records none (every collection that exists today) and a server that is running while another
process moves the memories to another profile.
"""
import argparse
from uuid import uuid4

import pytest

import main
from app.config.settings import settings
from app.exceptions import EmbedderChangedError, QdrantStartupError
from app.models.memory_models import MemoryCreate
from app.repositories.qdrant.memory_repository import QdrantStack
from app.repositories.qdrant.schema import EMBEDDER_KEY, embedder_identity
from app.services.re_embedding_service import ReEmbeddingService
from tests.backup_restore_cases import assert_originals_present, seed_memories
from tests.schema_support import identity_before_profiles

DEFAULT_RECORD = {
    "provider": "TensorRT", "model": "BAAI/bge-small-en-v1.5", "dimensions": 384, "precision": "fp32",
    "pooling": "cls", "query_prefix": "", "document_prefix": "",
}
NEW_PROFILE = {"EMBEDDING_POOLING": "mean", "EMBEDDING_QUERY_PREFIX": "query: ", "EMBEDDING_DOCUMENT_PREFIX": "passage: "}
WHAT_DIFFERS = (
    "pooling is 'cls' in the collection but 'mean' in the settings; "
    "query_prefix is '' in the collection but 'query: ' in the settings; "
    "document_prefix is '' in the collection but 'passage: ' in the settings"
)


@pytest.fixture
def quiet_cli(monkeypatch, tensorrt_embedder):
    """Run ``main._run_reembed`` in this process, with the real embedder and without reconfiguring the test's logging."""
    import app.bootstrap
    import app.config.logging_config

    monkeypatch.setattr(app.config.logging_config, "configure_logging", lambda **_: None)
    monkeypatch.setattr(main.atexit, "register", lambda *_: None)
    monkeypatch.setattr(app.bootstrap, "get_embedding_adapter", lambda: tensorrt_embedder)


def use_new_profile(monkeypatch):
    for name, value in NEW_PROFILE.items():
        monkeypatch.setattr(settings, name, value)


def use_default_profile(monkeypatch):
    for name in NEW_PROFILE:
        monkeypatch.setattr(settings, name, "")


async def record_of(stack, collection):
    return dict((await stack.pool.clients[0].get_collection(collection)).config.metadata or {})


async def start(embedder):
    """Open Qdrant the way a freshly started process does; the caller closes the stack."""
    stack = QdrantStack.from_settings()
    await stack.schema.ensure()
    return stack, stack.memory_repository(embedder)


async def refused_start():
    stack = QdrantStack.from_settings()
    try:
        with pytest.raises(QdrantStartupError, match="re-embed needed") as refused:
            await stack.schema.ensure()
    finally:
        await stack.close()
    return str(refused.value)


async def test_a_start_with_another_profile_is_refused_until_re_embed_has_written_the_new_one(
    isolated_stack, tensorrt_embedder, monkeypatch, quiet_cli, capsys,
):
    repo = isolated_stack.memory_repository(tensorrt_embedder)
    user_id, originals = await seed_memories(repo)
    before = await isolated_stack.schema.live_generation()
    assert (await record_of(isolated_stack, before))[EMBEDDER_KEY] == DEFAULT_RECORD
    await isolated_stack.close()
    use_new_profile(monkeypatch)

    assert f"re-embed needed ({WHAT_DIFFERS})." in await refused_start()
    await main._run_reembed(argparse.Namespace(batch_size=5, dry_run=False))

    assert "Successfully re-embedded 3 memories" in capsys.readouterr().out
    stack, repo = await start(tensorrt_embedder)  # the server starts with the new profile
    try:
        after = await stack.schema.live_generation()
        assert after != before
        assert (await record_of(stack, after))[EMBEDDER_KEY] == {
            "provider": "TensorRT", "model": "BAAI/bge-small-en-v1.5", "dimensions": 384, "precision": "fp32",
            "pooling": "mean", "query_prefix": "query: ", "document_prefix": "passage: ",
        }
        assert (await record_of(stack, before))[EMBEDDER_KEY] == DEFAULT_RECORD  # the old vectors keep their own profile
        await assert_originals_present(repo, user_id, originals)
    finally:
        await stack.close()
    use_default_profile(monkeypatch)
    assert "(pooling is 'mean' in the collection but 'cls' in the settings; " in await refused_start()


async def test_a_collection_that_records_no_profile_starts_unchanged_and_is_refused_when_a_setting_changes(
    isolated_stack, tensorrt_embedder, monkeypatch, quiet_cli, capsys,
):
    repo = isolated_stack.memory_repository(tensorrt_embedder)
    user_id, originals = await seed_memories(repo)
    generation = await isolated_stack.schema.live_generation()
    old_record = {EMBEDDER_KEY: identity_before_profiles(384)}  # what every collection that exists today records
    await isolated_stack.pool.clients[0].update_collection(generation, metadata=old_record)
    await isolated_stack.close()

    stack, repo = await start(tensorrt_embedder)  # the live data keeps starting
    try:
        assert await stack.schema.live_generation() == generation
        assert await record_of(stack, generation) == old_record  # and nothing was rewritten
        await assert_originals_present(repo, user_id, originals)
    finally:
        await stack.close()
    use_new_profile(monkeypatch)
    assert (
        "holds vectors made with provider TensorRT, model BAAI/bge-small-en-v1.5, dimensions 384, precision fp32, "
        "pooling cls, query_prefix '', document_prefix '', but the settings describe "
    ) in await refused_start()
    use_default_profile(monkeypatch)

    await main._run_reembed(argparse.Namespace(batch_size=5, dry_run=False))  # re-embed under the unchanged settings

    assert "Successfully re-embedded 3 memories" in capsys.readouterr().out
    stack, repo = await start(tensorrt_embedder)
    try:
        assert (await record_of(stack, await stack.schema.live_generation()))[EMBEDDER_KEY] == embedder_identity(384)
        await assert_originals_present(repo, user_id, originals)
    finally:
        await stack.close()


async def test_a_server_that_runs_while_another_process_moves_the_memories_to_another_profile_refuses_to_write(
    isolated_stack, tensorrt_embedder, monkeypatch,
):
    running = isolated_stack.memory_repository(tensorrt_embedder)
    user_id = uuid4()
    await running.create_memory(user_id, MemoryCreate(
        title="Before", content="Written before the switch", context="profile", keywords=["a"], tags=["a"], importance=5,
    ))
    use_new_profile(monkeypatch)
    other = QdrantStack.from_settings()
    try:
        await other.schema.ensure(replacing=True)  # what `aximem-admin re-embed` asks of the layout
        result = await ReEmbeddingService(other.memory_repository(tensorrt_embedder), tensorrt_embedder).re_embed_all()
    finally:
        await other.close()
    assert result.validation.all_passed
    use_default_profile(monkeypatch)  # the running server still has the settings it started with

    with pytest.raises(EmbedderChangedError, match="now holds vectors made with") as refused:
        await running.create_memory(user_id, MemoryCreate(
            title="After", content="Written after the switch", context="profile", keywords=["b"], tags=["b"], importance=5,
        ))

    assert "pooling mean, query_prefix 'query: ', document_prefix 'passage: ', but this server embeds with" in str(refused.value)
    assert await running.count_all_memories() == 1
