# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The metadata files of a model (its configuration, pooling and prompts) and the mirrors that hold the ONNX export of a model whose own
repository has none.

Metadata is looked for in the call that had to download a model file and in no other, in the repository of the model itself, and what
the repository does not have is no cause for a word. The files are held to the manifest like the model files.
"""
import hashlib
import json
import logging

import httpx
import pytest
from huggingface_hub.errors import HfHubHTTPError

from app.exceptions import TensorRTStartupError
from app.repositories.embeddings import tensorrt_model
from app.repositories.embeddings.tensorrt_model import (
    MANIFEST_FILE,
    MAX_METADATA_BYTES,
    METADATA_FILES,
    ONNX_FILE,
    ONNX_SOURCES,
    PINNED_METADATA_REVISIONS,
    PINNED_REVISIONS,
    PINNED_SHA256,
    TOKENIZER_FILE,
    fetch_model,
)
from tests.model_files_support import (
    CONTENT,
    DIGESTS,
    LOGGER,
    REPOSITORY,
    SLUG,
    FakeHub,
    offline,
    pin,
    write_model,
)

CONFIG = b'{"hidden_size": 8}'
POOLING = b'{"pooling_mode_cls_token": true}'
METADATA = {"config.json": CONFIG, "1_Pooling/config.json": POOLING}
WITH_METADATA = {**CONTENT, **METADATA}
MIRROR = "acme/tiny-mirror"


def digest(content):
    return hashlib.sha256(content).hexdigest()


def warnings(caplog):
    return [(record.name, record.getMessage()) for record in caplog.records if record.levelno >= logging.WARNING]


def test_the_metadata_files_are_the_ones_the_embedder_reads_and_are_small():
    assert METADATA_FILES == (
        "config.json",
        "tokenizer_config.json",
        "modules.json",
        "1_Pooling/config.json",
        "config_sentence_transformers.json",
        "sentence_bert_config.json",
    )
    assert MAX_METADATA_BYTES == 1024 * 1024


def test_the_mirrors_and_the_revisions_of_the_repositories_they_stand_for_are_the_ones_that_were_checked():
    assert ONNX_SOURCES == {
        "intfloat/e5-small-v2": "Xenova/e5-small-v2",
        "BAAI/bge-reranker-v2-m3": "onnx-community/bge-reranker-v2-m3-ONNX",
    }
    assert PINNED_METADATA_REVISIONS == {
        "intfloat/e5-small-v2": "ffb93f3bd4047442299a41ebb6fa998a38507c52",
        "BAAI/bge-reranker-v2-m3": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
    }


@pytest.mark.parametrize("supported", [True, False], ids=["a pinned model", "a model that is not pinned"])
def test_the_files_the_repository_has_are_kept_beside_the_model_and_the_others_are_passed_over_in_silence(
    tmp_path, monkeypatch, caplog, supported,
):
    revision = pin(monkeypatch) if supported else None
    hub = FakeHub(monkeypatch, contents=WITH_METADATA)
    caplog.set_level(logging.INFO, logger=LOGGER)
    root = tmp_path / SLUG

    fetch_model(REPOSITORY, tmp_path)

    assert [request["filename"] for request in hub.requests] == [ONNX_FILE, TOKENIZER_FILE, *METADATA_FILES]
    assert hub.looked_for == [
        {"repo_id": REPOSITORY, "filename": name, "revision": revision, "local_dir": root} for name in METADATA_FILES
    ]
    assert (root / "config.json").read_bytes() == CONFIG
    assert (root / "1_Pooling" / "config.json").read_bytes() == POOLING
    assert sorted(path.name for path in root.iterdir()) == ["1_Pooling", "config.json", MANIFEST_FILE, "onnx", TOKENIZER_FILE]
    assert [m for m in caplog.messages if m.startswith("Looking for")] == [
        f"Looking for {name} of {REPOSITORY} on Hugging Face" for name in METADATA_FILES
    ]
    assert [message for _name, message in warnings(caplog) if "supported list" not in message] == []


def test_the_manifest_records_the_metadata_that_was_found_with_its_hashes(tmp_path, monkeypatch):
    FakeHub(monkeypatch, contents=WITH_METADATA)

    fetch_model(REPOSITORY, tmp_path)

    recorded = json.loads((tmp_path / SLUG / MANIFEST_FILE).read_text())["sha256"]
    assert recorded == {
        **DIGESTS, "config.json": digest(CONFIG), "1_Pooling/config.json": digest(POOLING),
    }


def test_a_model_whose_repository_has_no_metadata_gets_none_and_a_manifest_of_its_files(tmp_path, monkeypatch):
    hub = FakeHub(monkeypatch)

    fetch_model(REPOSITORY, tmp_path)

    assert len(hub.looked_for) == len(METADATA_FILES)
    assert json.loads((tmp_path / SLUG / MANIFEST_FILE).read_text())["sha256"] == DIGESTS


def test_files_that_are_there_already_are_not_fetched_for_their_metadata_either(offline_model_with_metadata, monkeypatch):
    model_dir, root = offline_model_with_metadata
    hub = FakeHub(monkeypatch, contents=WITH_METADATA)

    fetch_model(REPOSITORY, model_dir)

    assert hub.requests == []
    recorded = json.loads((root / MANIFEST_FILE).read_text())["sha256"]
    assert recorded == {**DIGESTS, "config.json": digest(CONFIG)}  # what is there is recorded, never fetched


def test_a_model_file_that_is_fetched_again_looks_for_the_metadata_that_is_not_there_and_only_that(
    offline_model_with_metadata, monkeypatch,
):
    model_dir, root = offline_model_with_metadata
    fetch_model(REPOSITORY, model_dir)
    (root / ONNX_FILE).unlink()
    hub = FakeHub(monkeypatch, contents=WITH_METADATA)

    fetch_model(REPOSITORY, model_dir)

    assert [request["filename"] for request in hub.fetched] == [ONNX_FILE]
    assert [request["filename"] for request in hub.looked_for] == [name for name in METADATA_FILES if name != "config.json"]
    assert (root / "1_Pooling" / "config.json").read_bytes() == POOLING  # fetched now, and not in the manifest


def test_a_metadata_file_that_no_longer_matches_the_manifest_is_refused_like_the_other_files(offline_model_with_metadata):
    model_dir, root = offline_model_with_metadata
    fetch_model(REPOSITORY, model_dir)
    (root / "config.json").write_bytes(b'{"hidden_size": 9}')

    with pytest.raises(TensorRTStartupError) as raised:
        fetch_model(REPOSITORY, model_dir)

    assert raised.value.cause == "model-unavailable"
    assert str(raised.value) == (
        f"config.json in {root} no longer matches the SHA-256 recorded in {root / MANIFEST_FILE}. "
        f"Delete {root} to fetch the model again."
    )


def test_a_metadata_file_that_the_manifest_does_not_know_is_left_alone_and_so_is_the_manifest(offline_model_with_metadata):
    """A directory from before the metadata was fetched, or one that somebody added a file to: the file is not a reason to refuse."""
    model_dir, root = offline_model_with_metadata
    (root / MANIFEST_FILE).write_text(json.dumps({"repository": REPOSITORY, "revision": "main", "sha256": DIGESTS}))
    before = (root / MANIFEST_FILE).read_text()

    files = fetch_model(REPOSITORY, model_dir)

    assert files.onnx_sha256 == DIGESTS[ONNX_FILE]
    assert (root / MANIFEST_FILE).read_text() == before


def test_a_metadata_file_that_the_manifest_holds_and_that_is_gone_is_not_missed(offline_model_with_metadata):
    model_dir, root = offline_model_with_metadata
    fetch_model(REPOSITORY, model_dir)
    (root / "config.json").unlink()

    assert fetch_model(REPOSITORY, model_dir).onnx_sha256 == DIGESTS[ONNX_FILE]


@pytest.mark.parametrize(
    "failure",
    [
        HfHubHTTPError("503 Server Error: unavailable", response=httpx.Response(503, request=httpx.Request("GET", "https://hf.co/x"))),
        httpx.ConnectError("name resolution failed"),
        OSError(28, "No space left on device"),
        ValueError("filename is empty"),
    ],
    ids=lambda failure: type(failure).__name__,
)
def test_a_metadata_file_that_cannot_be_fetched_is_reported_and_the_model_is_used_without_it(tmp_path, monkeypatch, caplog, failure):
    FakeHub(monkeypatch, failure, only="config.json", contents=WITH_METADATA)
    caplog.set_level(logging.INFO, logger=LOGGER)
    root = tmp_path / SLUG

    files = fetch_model(REPOSITORY, tmp_path)

    assert files.onnx_sha256 == DIGESTS[ONNX_FILE]
    assert not (root / "config.json").exists()
    assert (root / "1_Pooling" / "config.json").read_bytes() == POOLING  # the next one was still asked for
    assert [message for _name, message in warnings(caplog) if "supported list" not in message] == [
        f"cannot fetch config.json of {REPOSITORY} from Hugging Face ({type(failure).__name__}: {failure}); the model is used without it",
    ]
    assert "config.json" not in json.loads((root / MANIFEST_FILE).read_text())["sha256"]


def test_a_failure_that_is_not_about_the_download_is_not_taken_for_one_when_the_metadata_is_fetched(tmp_path, monkeypatch):
    FakeHub(monkeypatch, RuntimeError("a bug"), only="config.json")

    with pytest.raises(RuntimeError, match="a bug"):
        fetch_model(REPOSITORY, tmp_path)


@pytest.mark.parametrize(("size", "kept"), [(MAX_METADATA_BYTES, True), (MAX_METADATA_BYTES + 1, False)], ids=["at the limit", "over it"])
def test_a_metadata_file_over_a_mebibyte_is_removed_and_said_so(tmp_path, monkeypatch, caplog, size, kept):
    FakeHub(monkeypatch, contents={**CONTENT, "config.json": b"x" * size})
    root = tmp_path / SLUG

    fetch_model(REPOSITORY, tmp_path)

    assert (root / "config.json").exists() is kept
    expected = [] if kept else [f"config.json of {REPOSITORY} is over 1048576 bytes, removed"]
    assert [message for _name, message in warnings(caplog) if "supported list" not in message] == expected
    assert ("config.json" in json.loads((root / MANIFEST_FILE).read_text())["sha256"]) is kept


@pytest.fixture
def mirrored(monkeypatch):
    """``REPOSITORY`` as a model whose ONNX export is in ``MIRROR``, pinned at one revision there and at another in its own repository."""
    monkeypatch.setitem(ONNX_SOURCES, REPOSITORY, MIRROR)
    monkeypatch.setitem(PINNED_REVISIONS, REPOSITORY, "2" * 40)
    monkeypatch.setitem(PINNED_METADATA_REVISIONS, REPOSITORY, "3" * 40)
    monkeypatch.setitem(PINNED_SHA256, REPOSITORY, DIGESTS)


def test_a_model_on_a_mirror_takes_its_files_from_the_mirror_and_its_metadata_from_its_own_repository(tmp_path, monkeypatch, mirrored):
    hub = FakeHub(monkeypatch, contents=WITH_METADATA)
    root = tmp_path / SLUG

    files = fetch_model(REPOSITORY, tmp_path)

    assert hub.fetched == [
        {"repo_id": MIRROR, "filename": name, "revision": "2" * 40, "local_dir": root} for name in (ONNX_FILE, TOKENIZER_FILE)
    ]
    assert hub.looked_for == [
        {"repo_id": REPOSITORY, "filename": name, "revision": "3" * 40, "local_dir": root} for name in METADATA_FILES
    ]
    assert files.directory == root
    assert json.loads((root / MANIFEST_FILE).read_text()) == {
        "repository": REPOSITORY,
        "revision": "2" * 40,
        "source": MIRROR,
        "sha256": {**DIGESTS, "config.json": digest(CONFIG), "1_Pooling/config.json": digest(POOLING)},
    }


def test_a_model_on_a_mirror_that_is_not_pinned_is_fetched_at_main_everywhere_and_warned_about(tmp_path, monkeypatch, caplog):
    monkeypatch.setitem(ONNX_SOURCES, REPOSITORY, MIRROR)
    hub = FakeHub(monkeypatch)

    fetch_model(REPOSITORY, tmp_path)

    assert {request["revision"] for request in hub.requests} == {None}
    assert {request["repo_id"] for request in hub.fetched} == {MIRROR}
    assert {request["repo_id"] for request in hub.looked_for} == {REPOSITORY}
    assert [message for _name, message in warnings(caplog)] == [
        (
            f"EMBEDDING_MODEL={REPOSITORY} is not in the supported list, untested: it is fetched at revision main, "
            "which can change, and nothing proves that it works."
        ),
    ]
    assert json.loads((tmp_path / SLUG / MANIFEST_FILE).read_text())["revision"] == "main"


def test_a_file_of_a_mirror_that_cannot_be_fetched_names_the_mirror_and_where_to_copy_it(tmp_path, monkeypatch, mirrored):
    FakeHub(monkeypatch, httpx.ConnectError("name resolution failed"))

    with pytest.raises(TensorRTStartupError) as raised:
        fetch_model(REPOSITORY, tmp_path)

    assert str(raised.value) == (
        f"cannot fetch {ONNX_FILE} of {MIRROR} from Hugging Face (ConnectError: name resolution failed). "
        f"Check the network, or copy the file to {tmp_path / SLUG / ONNX_FILE} by hand."
    )


def test_the_mirror_of_a_model_is_not_noted_in_the_manifest_of_one_that_has_none(tmp_path, monkeypatch):
    FakeHub(monkeypatch)

    fetch_model(REPOSITORY, tmp_path)

    assert "source" not in json.loads((tmp_path / SLUG / MANIFEST_FILE).read_text())
    assert tensorrt_model.ONNX_SOURCES.get(REPOSITORY) is None


@pytest.fixture
def offline_model_with_metadata(tmp_path):
    """The files of ``REPOSITORY`` and its ``config.json``, copied beside each other with no manifest."""
    model_dir, root = offline(tmp_path)
    (root / "config.json").write_bytes(CONFIG)
    return model_dir, root


def test_the_files_that_were_fetched_are_returned_in_the_order_they_were_asked_for(tmp_path, monkeypatch):
    FakeHub(monkeypatch)
    root = tmp_path / SLUG
    write_model(root, TOKENIZER_FILE)

    assert tensorrt_model._download(REPOSITORY, root, [ONNX_FILE, TOKENIZER_FILE]) == [ONNX_FILE]
    assert tensorrt_model._download(REPOSITORY, root, [ONNX_FILE, TOKENIZER_FILE]) == []


def metadata_pinned(monkeypatch, digests):
    """``REPOSITORY`` pinned for its model files and for the metadata files of ``digests``."""
    pin(monkeypatch)
    monkeypatch.setitem(PINNED_SHA256, REPOSITORY, {**PINNED_SHA256[REPOSITORY], **digests})


def test_pinned_metadata_is_accepted_and_a_pinned_file_that_is_not_there_is_not_missed(offline_model_with_metadata, monkeypatch):
    model_dir, _root = offline_model_with_metadata
    metadata_pinned(monkeypatch, {"config.json": digest(CONFIG), "modules.json": digest(b"[]")})

    assert fetch_model(REPOSITORY, model_dir).onnx_sha256 == DIGESTS[ONNX_FILE]


def test_metadata_that_is_not_the_pinned_one_is_refused_before_anything_is_recorded(offline_model_with_metadata, monkeypatch):
    model_dir, root = offline_model_with_metadata
    metadata_pinned(monkeypatch, {"config.json": digest(b"{}")})

    with pytest.raises(TensorRTStartupError) as raised:
        fetch_model(REPOSITORY, model_dir)

    assert raised.value.cause == "model-unavailable"
    assert str(raised.value) == (
        f"config.json in {root} does not match the SHA-256 that this server pins for {REPOSITORY} at revision {'1' * 40}. "
        f"Delete {root} to fetch the model again."
    )
    assert not (root / MANIFEST_FILE).exists()


def test_metadata_that_is_fetched_is_held_to_the_pins_too(tmp_path, monkeypatch):
    metadata_pinned(monkeypatch, {"config.json": digest(b"{}")})
    FakeHub(monkeypatch, contents=WITH_METADATA)

    with pytest.raises(TensorRTStartupError, match=r"^config\.json in .* does not match the SHA-256 that this server pins for"):
        fetch_model(REPOSITORY, tmp_path)


def test_metadata_that_the_pins_do_not_list_is_not_compared_with_them(offline_model_with_metadata, monkeypatch):
    model_dir, root = offline_model_with_metadata
    metadata_pinned(monkeypatch, {"modules.json": digest(b"[]")})

    fetch_model(REPOSITORY, model_dir)

    assert json.loads((root / MANIFEST_FILE).read_text())["sha256"]["config.json"] == digest(CONFIG)
