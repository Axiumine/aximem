# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The layout guard knows the profile of an embedder, not only the width of its vectors.

Stored vectors are comparable with a query vector only when the same model made them with the same pooling and the same
text written before them. A memory generation records that profile (the revision of the model, its pooling, the prefix of
a stored text and the prefix of a query) next to the model and the width, a start with another profile is refused with
``re-embed needed`` and what differs, a collection that records no profile holds what the code of its time made (CLS
pooling, no prefix), and ``re-embed`` writes the new profile. The node is the real one; an older collection is made by
creating it the way an earlier server did.
"""
import logging

import pytest

from app.config.settings import settings
from app.exceptions import EmbedderChangedError, QdrantStartupError
from app.repositories.embeddings.model_profile import ModelProfile
from app.repositories.embeddings.supported_models import SUPPORTED_MODELS
from app.repositories.qdrant import schema as schema_module
from app.repositories.qdrant.client import NodePool
from app.repositories.qdrant.embedder_profile import claimed_record, profile_record
from app.repositories.qdrant.schema import (
    EMBEDDER_KEY,
    LEGACY_EMBEDDER_KEY,
    QdrantSchema,
    Written,
    _describe_identity,
    _identity_differences,
    embedder_identity,
)
from tests.schema_support import (
    Calls,
    changes,
    identity_before_profiles,
    live_with_metadata,
    record_requests,
)

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
MODEL = "intfloat/e5-small-v2"
E5 = ModelProfile(
    repository=MODEL, revision="rev-1", pooling="mean", query_prefix="query: ", document_prefix="passage: ",
)
CLS_DEFAULTS = {"pooling": "cls", "query_prefix": "", "document_prefix": ""}
WRITES = ("create_collection", "create_payload_index", "update_collection_aliases", "update_collection", "delete_collection")
SETTINGS_NAMED = (
    "EMBEDDING_PROVIDER, EMBEDDING_MODEL, EMBEDDING_DIMENSIONS, EMBEDDING_TF32, GATEWAY_BACKEND, GATEWAY_MODEL, "
    "EMBEDDING_POOLING, EMBEDDING_QUERY_PREFIX, EMBEDDING_DOCUMENT_PREFIX"
)


@pytest.fixture
async def pool(isolated_qdrant):
    pool = NodePool()
    yield pool
    await pool.close()


@pytest.fixture
async def schema(pool):
    return QdrantSchema(pool)


@pytest.fixture(autouse=True)
def default_model_unlisted(monkeypatch):
    """The default model has no entry of its own in the table: what is proved of it here is what an unlisted model gets."""
    monkeypatch.delitem(SUPPORTED_MODELS, DEFAULT_MODEL, raising=False)


@pytest.fixture
def e5(monkeypatch):
    """The settings name a model whose profile the table knows (mean pooling, a prefix on each side, a revision)."""
    monkeypatch.setitem(SUPPORTED_MODELS, MODEL, E5)
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", MODEL)


async def record_of(pool, collection):
    return dict((await pool.clients[0].get_collection(collection)).config.metadata or {})


def refusal(generation, recorded, wanted, differences):
    return (
        f"Qdrant collection {generation} holds vectors made with {recorded}, but the settings describe {wanted}: "
        f"re-embed needed ({differences}). The settings that describe the embedder are {SETTINGS_NAMED}. Run "
        "`aximem-admin re-embed` to embed the memories again with the configured embedder, or change the settings back"
    )


# ---- the profile the settings give the embedder -----------------------------------------------------------------------


def test_a_model_the_table_does_not_know_has_the_profile_the_server_always_used():
    assert profile_record("TensorRT") == CLS_DEFAULTS


def test_the_profile_of_a_model_of_the_table_is_what_the_settings_leave_blank(e5):
    assert profile_record("TensorRT") == {
        "revision": "rev-1", "pooling": "mean", "query_prefix": "query: ", "document_prefix": "passage: ",
    }


@pytest.mark.parametrize(
    ("setting", "value", "key"),
    [
        ("EMBEDDING_POOLING", "cls", "pooling"),
        ("EMBEDDING_QUERY_PREFIX", "q: ", "query_prefix"),
        ("EMBEDDING_DOCUMENT_PREFIX", "d: ", "document_prefix"),
    ],
)
def test_a_setting_that_is_set_wins_over_the_table_and_only_for_its_own_key(e5, monkeypatch, setting, value, key):
    monkeypatch.setattr(settings, setting, value)

    assert profile_record("TensorRT") == {
        "revision": "rev-1", "pooling": "mean", "query_prefix": "query: ", "document_prefix": "passage: ", key: value,
    }


def test_the_settings_alone_give_the_profile_of_a_model_nobody_listed(monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_POOLING", "mean")
    monkeypatch.setattr(settings, "EMBEDDING_QUERY_PREFIX", "query: ")
    monkeypatch.setattr(settings, "EMBEDDING_DOCUMENT_PREFIX", "passage: ")

    assert profile_record("TensorRT") == {"pooling": "mean", "query_prefix": "query: ", "document_prefix": "passage: "}


def test_only_the_provider_that_pools_records_a_pooling(e5, monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_POOLING", "cls")

    for provider in ("Ollama", "OpenAI", "Azure", "Google", "gateway"):
        assert profile_record(provider) == {"revision": "rev-1", "query_prefix": "query: ", "document_prefix": "passage: "}


def test_the_identity_of_an_embedder_ends_with_its_profile_in_the_order_the_record_is_written_in(e5, monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "TensorRT")
    monkeypatch.setattr(settings, "EMBEDDING_TF32", False)

    identity = embedder_identity(384)

    assert identity == {
        "provider": "TensorRT", "model": MODEL, "dimensions": 384, "precision": "fp32",
        "revision": "rev-1", "pooling": "mean", "query_prefix": "query: ", "document_prefix": "passage: ",
    }
    assert list(identity) == [
        "provider", "model", "dimensions", "precision", "revision", "pooling", "query_prefix", "document_prefix",
    ]


# ---- what a record claims ---------------------------------------------------------------------------------------------


def test_a_record_made_before_profiles_holds_what_the_code_of_its_time_made():
    before = {"provider": "TensorRT", "model": "m", "dimensions": 384, "precision": "fp32"}

    assert claimed_record(before, {}) == before | CLS_DEFAULTS
    assert before == {"provider": "TensorRT", "model": "m", "dimensions": 384, "precision": "fp32"}


def test_a_record_of_a_provider_that_does_not_pool_claims_no_pooling():
    assert claimed_record({"provider": "Ollama", "model": "m", "dimensions": 8}, {}) == {
        "provider": "Ollama", "model": "m", "dimensions": 8, "query_prefix": "", "document_prefix": "",
    }


def test_what_a_record_names_of_its_profile_is_kept_and_only_the_rest_is_filled_in():
    record = {"provider": "TensorRT", "model": "m", "revision": "r", "pooling": "mean", "document_prefix": "passage: "}

    assert claimed_record(record, {}) == record | {"query_prefix": ""}


def test_a_generation_that_records_nothing_is_the_configured_embedder_with_the_profile_of_its_time():
    wanted = {
        "provider": "TensorRT", "model": "m", "dimensions": 8, "precision": "fp32",
        "revision": "r", "pooling": "mean", "query_prefix": "query: ", "document_prefix": "passage: ",
    }

    assert claimed_record(None, wanted) == {
        "provider": "TensorRT", "model": "m", "dimensions": 8, "precision": "fp32", **CLS_DEFAULTS,
    }
    assert claimed_record(None, {"provider": "gateway", "model": "m", "pooling": "mean"}) == {
        "provider": "gateway", "model": "m", "query_prefix": "", "document_prefix": "",
    }


@pytest.mark.parametrize("not_a_record", ["garbage", 7, ["provider"], False])
def test_a_record_that_is_not_a_mapping_is_handed_back_for_the_caller_to_call_unreadable(not_a_record):
    assert claimed_record(not_a_record, {"provider": "TensorRT"}) is not_a_record


# ---- how a record differs ---------------------------------------------------------------------------------------------

WANTED = {
    "provider": "TensorRT", "model": "m", "dimensions": 8, "precision": "fp32",
    "revision": "r1", "pooling": "cls", "query_prefix": "", "document_prefix": "",
}


def test_vectors_of_the_same_embedder_and_profile_do_not_differ():
    assert _identity_differences(WANTED, WANTED) == []
    assert _identity_differences(claimed_record({"provider": "Ollama", "model": "m"}, {}), {
        "provider": "Ollama", "model": "m", "query_prefix": "", "document_prefix": "",
    }) == []


@pytest.mark.parametrize(
    ("key", "recorded", "phrase"),
    [
        ("pooling", "mean", "pooling is 'mean' in the collection but 'cls' in the settings"),
        ("query_prefix", "query: ", "query_prefix is 'query: ' in the collection but '' in the settings"),
        ("document_prefix", "passage: ", "document_prefix is 'passage: ' in the collection but '' in the settings"),
        ("model", "other", "model is 'other' in the collection but 'm' in the settings"),
        ("dimensions", 16, "dimensions is 16 in the collection but 8 in the settings"),
        ("revision", "r0", "revision is 'r0' in the collection but 'r1' in the settings"),
    ],
)
def test_each_key_that_differs_is_named_with_both_values(key, recorded, phrase):
    assert _identity_differences(WANTED | {key: recorded}, WANTED) == [phrase]


def test_a_key_that_one_side_lacks_is_a_difference_and_the_phrases_come_in_the_order_of_the_record():
    recorded = {"provider": "TensorRT", "model": "m", "dimensions": 8, "gateway": "a/b", "pooling": "mean"}
    wanted = {"provider": "TensorRT", "model": "m", "dimensions": 8, "precision": "fp32", "pooling": "cls"}

    assert _identity_differences(recorded, wanted) == [
        "precision is not set in the collection but 'fp32' in the settings",
        "gateway is 'a/b' in the collection but not set in the settings",
        "pooling is 'mean' in the collection but 'cls' in the settings",
    ]


def test_a_key_that_holds_none_is_not_a_key_that_is_missing():
    assert _identity_differences({"model": "m", "gateway": None}, {"model": "m"}) == [
        "gateway is None in the collection but not set in the settings",
    ]
    assert _identity_differences({"model": "m"}, {"model": "m", "gateway": None}) == [
        "gateway is not set in the collection but None in the settings",
    ]
    assert _identity_differences({"model": "m", "gateway": None}, {"model": "m", "gateway": None}) == []


@pytest.mark.parametrize(
    ("recorded", "wanted"),
    [
        ({"revision": "r0"}, {}),
        ({}, {"revision": "r1"}),
        ({"revision": None}, {"revision": "r1"}),
        ({"revision": "r0"}, {"revision": None}),
        ({}, {}),
    ],
)
def test_a_revision_counts_only_when_both_sides_name_one(recorded, wanted):
    base = {key: value for key, value in WANTED.items() if key != "revision"}

    assert _identity_differences(base | recorded, base | wanted) == []


@pytest.mark.parametrize("not_a_record", ["garbage", None, 7, ["provider"]])
def test_a_record_that_cannot_be_read_differs_from_every_embedder(not_a_record):
    assert _identity_differences(not_a_record, WANTED) == ["the record of the embedder cannot be read"]


def test_the_keys_nobody_named_follow_in_the_order_of_their_names_whatever_their_type():
    assert _describe_identity({10: "a", "provider": "gateway", 9: "b", "alpha": "c"}) == (
        "provider gateway, 10 a, 9 b, alpha c"
    )


def test_a_prefix_is_shown_in_quotes_so_that_an_empty_one_and_a_trailing_space_can_be_seen():
    record = {"provider": "TensorRT", "pooling": "mean", "document_prefix": "passage: ", "query_prefix": ""}

    assert _describe_identity(record) == "provider TensorRT, pooling mean, query_prefix '', document_prefix 'passage: '"


# ---- a collection records the profile that fills it -------------------------------------------------------------------


async def test_a_new_memory_collection_records_the_profile_of_the_embedder_that_fills_it(schema, pool, e5):
    await schema.ensure()

    generation = await schema.live_generation()
    assert (await record_of(pool, generation))[EMBEDDER_KEY] == {
        "provider": "TensorRT", "model": MODEL, "dimensions": settings.EMBEDDING_DIMENSIONS, "precision": "fp32",
        "revision": "rev-1", "pooling": "mean", "query_prefix": "query: ", "document_prefix": "passage: ",
    }


async def test_a_new_collection_of_the_default_embedder_records_cls_pooling_and_no_prefix(schema, pool):
    await schema.ensure()

    assert (await record_of(pool, await schema.live_generation()))[EMBEDDER_KEY] == {
        "provider": "TensorRT", "model": "BAAI/bge-small-en-v1.5", "dimensions": settings.EMBEDDING_DIMENSIONS,
        "precision": "fp32", **CLS_DEFAULTS,
    }


# ---- a start with another profile is refused ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("setting", "value", "phrase"),
    [
        ("EMBEDDING_POOLING", "mean", "pooling is 'cls' in the collection but 'mean' in the settings"),
        ("EMBEDDING_QUERY_PREFIX", "query: ", "query_prefix is '' in the collection but 'query: ' in the settings"),
        ("EMBEDDING_DOCUMENT_PREFIX", "passage: ", "document_prefix is '' in the collection but 'passage: ' in the settings"),
    ],
)
async def test_a_start_with_another_pooling_or_prefix_refuses_with_re_embed_needed_and_what_differs(
    schema, pool, monkeypatch, setting, value, phrase,
):
    await schema.ensure()
    generation = await schema.live_generation()
    recorded = (await record_of(pool, generation))[EMBEDDER_KEY]
    monkeypatch.setattr(settings, setting, value)

    with pytest.raises(QdrantStartupError) as refused:
        await schema.ensure()

    assert str(refused.value) == refusal(generation, _describe_identity(recorded), _describe_identity(embedder_identity(
        schema.dimensions)), phrase)
    assert (await record_of(pool, generation))[EMBEDDER_KEY] == recorded  # a refusal changes nothing


async def test_the_refusal_names_every_difference_of_the_profile_at_once(schema, pool, monkeypatch):
    await schema.ensure()
    monkeypatch.setattr(settings, "EMBEDDING_POOLING", "mean")
    monkeypatch.setattr(settings, "EMBEDDING_QUERY_PREFIX", "query: ")
    monkeypatch.setattr(settings, "EMBEDDING_DOCUMENT_PREFIX", "passage: ")

    with pytest.raises(QdrantStartupError, match="re-embed needed") as refused:
        await schema.ensure()

    assert (
        "re-embed needed (pooling is 'cls' in the collection but 'mean' in the settings; "
        "query_prefix is '' in the collection but 'query: ' in the settings; "
        "document_prefix is '' in the collection but 'passage: ' in the settings)."
    ) in str(refused.value)


async def test_a_model_of_the_table_that_has_another_profile_than_the_collection_is_refused(schema, pool, monkeypatch):
    await schema.ensure()
    monkeypatch.setitem(SUPPORTED_MODELS, "BAAI/bge-small-en-v1.5", ModelProfile(
        repository="BAAI/bge-small-en-v1.5", pooling="mean", query_prefix="Represent this sentence: ",
    ))

    with pytest.raises(QdrantStartupError, match="re-embed needed") as refused:
        await schema.ensure()

    assert (
        "(pooling is 'cls' in the collection but 'mean' in the settings; "
        "query_prefix is '' in the collection but 'Represent this sentence: ' in the settings)"
    ) in str(refused.value)


async def test_a_collection_made_with_another_revision_is_refused_and_one_that_names_none_is_not(schema, pool, monkeypatch):
    monkeypatch.setitem(SUPPORTED_MODELS, "BAAI/bge-small-en-v1.5", ModelProfile(
        repository="BAAI/bge-small-en-v1.5", revision="rev-1",
    ))
    await schema.ensure()
    generation = await schema.live_generation()
    monkeypatch.setitem(SUPPORTED_MODELS, "BAAI/bge-small-en-v1.5", ModelProfile(
        repository="BAAI/bge-small-en-v1.5", revision="rev-2",
    ))

    with pytest.raises(QdrantStartupError, match="re-embed needed") as refused:
        await schema.ensure()

    assert "(revision is 'rev-1' in the collection but 'rev-2' in the settings)" in str(refused.value)
    monkeypatch.delitem(SUPPORTED_MODELS, "BAAI/bge-small-en-v1.5")
    await schema.ensure()  # the model has no revision of its own now: nothing to differ from
    assert (await record_of(pool, generation))[EMBEDDER_KEY]["revision"] == "rev-1"


# ---- nothing changes while the configuration does not --------------------------------------------------------------------


async def test_an_unchanged_configuration_starts_again_and_writes_nothing(schema, pool, caplog):
    await schema.ensure()
    generation = await schema.live_generation()
    before = await record_of(pool, generation)
    calls = record_requests(pool)
    caplog.set_level(logging.INFO, logger=schema_module.logger.name)

    await schema.ensure()
    await schema.ensure()

    assert await schema.live_generation() == generation
    assert changes(calls, *WRITES) == []
    assert await record_of(pool, generation) == before
    assert [record.getMessage() for record in caplog.records if record.name == schema_module.logger.name] == []


async def test_a_changed_setting_that_is_changed_back_starts_again(schema, monkeypatch):
    await schema.ensure()
    monkeypatch.setattr(settings, "EMBEDDING_DOCUMENT_PREFIX", "passage: ")
    with pytest.raises(QdrantStartupError, match="re-embed needed"):
        await schema.ensure()
    monkeypatch.setattr(settings, "EMBEDDING_DOCUMENT_PREFIX", "")

    await schema.ensure()


# ---- a collection that records no profile ----------------------------------------------------------------------------------


async def test_a_collection_that_records_no_profile_keeps_starting_and_is_not_rewritten(schema, pool):
    before = identity_before_profiles(schema.dimensions)
    generation = await live_with_metadata(pool, schema, {EMBEDDER_KEY: before})
    await schema.ensure()  # makes the links, which this test does not
    calls: Calls = record_requests(pool)

    await schema.ensure()
    await schema.ensure()

    assert await schema.live_generation() == generation
    assert (await record_of(pool, generation)) == {EMBEDDER_KEY: before}
    assert changes(calls, "update_collection", "create_collection", "delete_collection", "update_collection_aliases") == []


@pytest.mark.parametrize(
    ("setting", "value", "phrase"),
    [
        ("EMBEDDING_POOLING", "mean", "pooling is 'cls' in the collection but 'mean' in the settings"),
        ("EMBEDDING_QUERY_PREFIX", "query: ", "query_prefix is '' in the collection but 'query: ' in the settings"),
        ("EMBEDDING_DOCUMENT_PREFIX", "passage: ", "document_prefix is '' in the collection but 'passage: ' in the settings"),
    ],
)
async def test_a_collection_that_records_no_profile_is_cls_pooled_and_unprefixed_and_a_changed_setting_is_refused(
    schema, pool, monkeypatch, setting, value, phrase,
):
    before = identity_before_profiles(schema.dimensions)
    generation = await live_with_metadata(pool, schema, {EMBEDDER_KEY: before})
    monkeypatch.setattr(settings, setting, value)

    with pytest.raises(QdrantStartupError) as refused:
        await schema.ensure()

    assert str(refused.value) == refusal(
        generation, _describe_identity(before | CLS_DEFAULTS), _describe_identity(embedder_identity(schema.dimensions)), phrase,
    )
    assert (await record_of(pool, generation)) == {EMBEDDER_KEY: before}


async def test_a_collection_of_a_model_that_the_table_lists_now_holds_the_vectors_the_old_code_made(schema, pool, e5):
    before = identity_before_profiles(schema.dimensions)
    generation = await live_with_metadata(pool, schema, {EMBEDDER_KEY: before})

    with pytest.raises(QdrantStartupError, match="re-embed needed") as refused:
        await schema.ensure()

    assert (
        "(pooling is 'cls' in the collection but 'mean' in the settings; "
        "query_prefix is '' in the collection but 'query: ' in the settings; "
        "document_prefix is '' in the collection but 'passage: ' in the settings)"
    ) in str(refused.value)
    assert (await record_of(pool, generation)) == {EMBEDDER_KEY: before}


async def test_a_collection_that_records_nothing_is_the_configured_embedder_with_no_profile_and_is_refused_for_one(
    schema, pool, monkeypatch,
):
    generation = await live_with_metadata(pool, schema, {})
    monkeypatch.setattr(settings, "EMBEDDING_POOLING", "mean")

    with pytest.raises(QdrantStartupError, match="re-embed needed") as refused:
        await schema.ensure()

    assert "(pooling is 'cls' in the collection but 'mean' in the settings)" in str(refused.value)
    assert (await record_of(pool, generation)) == {}  # nothing is recorded for a collection that is refused
    monkeypatch.setattr(settings, "EMBEDDING_POOLING", "")
    await schema.ensure()
    assert (await record_of(pool, generation))[EMBEDDER_KEY] == embedder_identity(schema.dimensions)


async def test_a_collection_of_a_release_candidate_that_records_no_profile_is_judged_the_same_way(schema, pool, monkeypatch):
    before = identity_before_profiles(schema.dimensions)
    generation = await live_with_metadata(pool, schema, {LEGACY_EMBEDDER_KEY: before})
    monkeypatch.setattr(settings, "EMBEDDING_QUERY_PREFIX", "query: ")
    with pytest.raises(QdrantStartupError, match="re-embed needed"):
        await schema.ensure()
    assert EMBEDDER_KEY not in await record_of(pool, generation)
    monkeypatch.setattr(settings, "EMBEDDING_QUERY_PREFIX", "")

    await schema.ensure()

    assert (await record_of(pool, generation))[EMBEDDER_KEY] == embedder_identity(schema.dimensions)


async def test_a_collection_that_names_no_revision_starts_under_a_model_that_has_one_and_is_not_rewritten(
    schema, pool, monkeypatch,
):
    before = identity_before_profiles(schema.dimensions)
    generation = await live_with_metadata(pool, schema, {EMBEDDER_KEY: before})
    monkeypatch.setitem(SUPPORTED_MODELS, "BAAI/bge-small-en-v1.5", ModelProfile(
        repository="BAAI/bge-small-en-v1.5", revision="rev-1",
    ))

    await schema.ensure()

    assert (await record_of(pool, generation)) == {EMBEDDER_KEY: before}


# ---- a server that keeps running while another embedder takes over ------------------------------------------------------------


async def test_a_write_is_refused_when_the_live_generation_holds_another_profile(schema, pool, monkeypatch):
    await schema.ensure()
    monkeypatch.setattr(settings, "EMBEDDING_DOCUMENT_PREFIX", "passage: ")
    other = QdrantSchema(pool, schema.names)
    generation = await other.create_generation()
    await other.activate(generation)
    monkeypatch.setattr(settings, "EMBEDDING_DOCUMENT_PREFIX", "")
    server = QdrantSchema(pool, schema.names)

    with pytest.raises(EmbedderChangedError) as refused:
        await server.writable_generation()

    assert str(refused.value) == (
        f"The memory collection {generation} now holds vectors made with "
        "provider TensorRT, model BAAI/bge-small-en-v1.5, dimensions 384, precision fp32, pooling cls, "
        "query_prefix '', document_prefix 'passage: ', but this server embeds with "
        "provider TensorRT, model BAAI/bge-small-en-v1.5, dimensions 384, precision fp32, pooling cls, "
        "query_prefix '', document_prefix '': `aximem-admin re-embed` switched the memories to another embedder while the "
        "server was running. Nothing was written. Restart the server with the settings of the new embedder (and stop "
        "every server before the next `aximem-admin re-embed`)"
    )


async def test_a_write_goes_on_into_a_generation_that_records_no_profile_while_the_settings_are_the_default(schema, pool):
    generation = await live_with_metadata(pool, schema, {EMBEDDER_KEY: identity_before_profiles(schema.dimensions)})

    assert await QdrantSchema(pool, schema.names).writable_generation() == generation


async def test_a_write_is_refused_by_a_generation_that_records_no_profile_once_a_setting_changes(schema, pool, monkeypatch):
    generation = await live_with_metadata(pool, schema, {EMBEDDER_KEY: identity_before_profiles(schema.dimensions)})
    monkeypatch.setattr(settings, "EMBEDDING_POOLING", "mean")

    with pytest.raises(EmbedderChangedError) as refused:
        await QdrantSchema(pool, schema.names).writable_generation(written=Written.MEMORY)

    assert str(refused.value) == (
        f"The memory collection {generation} now holds vectors made with "
        "provider TensorRT, model BAAI/bge-small-en-v1.5, dimensions 384, precision fp32, pooling cls, "
        "query_prefix '', document_prefix '', but this server embeds with "
        "provider TensorRT, model BAAI/bge-small-en-v1.5, dimensions 384, precision fp32, pooling mean, "
        "query_prefix '', document_prefix '': `aximem-admin re-embed` switched the memories to another embedder while the "
        "server was running. The write was made just before the switch, into the previous collection, and "
        "`aximem-admin re-embed` may or may not have carried it into the new one: look for the memory before repeating "
        "the request. Restart the server with the settings of the new embedder (and stop every server before the "
        "next `aximem-admin re-embed`)"
    )


async def test_a_write_is_refused_by_a_generation_that_records_nothing_once_a_setting_changes(schema, pool, monkeypatch):
    generation = await live_with_metadata(pool, schema, {})
    monkeypatch.setattr(settings, "EMBEDDING_QUERY_PREFIX", "query: ")

    with pytest.raises(EmbedderChangedError, match=f"The memory collection {generation} now holds vectors made with"):
        await QdrantSchema(pool, schema.names).writable_generation()
    monkeypatch.setattr(settings, "EMBEDDING_QUERY_PREFIX", "")
    assert await QdrantSchema(pool, schema.names).writable_generation() == generation


# ---- re-embed writes the new profile -----------------------------------------------------------------------------------------


async def test_a_new_generation_records_the_new_profile_and_the_start_that_follows_judges_by_it(schema, pool, monkeypatch):
    await schema.ensure()
    old = await schema.live_generation()
    monkeypatch.setattr(settings, "EMBEDDING_POOLING", "mean")
    monkeypatch.setattr(settings, "EMBEDDING_DOCUMENT_PREFIX", "passage: ")
    with pytest.raises(QdrantStartupError, match="re-embed needed"):
        await schema.ensure()

    await schema.ensure(replacing=True)  # what `aximem-admin re-embed` asks: it replaces the layout, the width and the embedder
    new = await schema.create_generation()
    await schema.activate(new)

    assert (await record_of(pool, new))[EMBEDDER_KEY] == embedder_identity(schema.dimensions)
    assert (await record_of(pool, new))[EMBEDDER_KEY]["pooling"] == "mean"
    assert (await record_of(pool, new))[EMBEDDER_KEY]["document_prefix"] == "passage: "
    assert (await record_of(pool, old))[EMBEDDER_KEY]["pooling"] == "cls"  # the previous generation keeps its own record
    await schema.ensure()
    monkeypatch.setattr(settings, "EMBEDDING_POOLING", "")
    with pytest.raises(QdrantStartupError, match="re-embed needed") as refused:
        await schema.ensure()
    assert "re-embed needed (pooling is 'mean' in the collection but 'cls' in the settings)." in str(refused.value)
