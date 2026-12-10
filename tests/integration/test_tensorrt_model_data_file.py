# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""A model whose weights are in ``onnx/model.onnx_data``: that file is fetched, hashed and recorded like the other two, and a graph that
names any other file is refused.
"""
import json
import logging

import httpx
import pytest

from app.exceptions import TensorRTStartupError
from app.repositories.embeddings import tensorrt_model
from app.repositories.embeddings.tensorrt_model import (
    MANIFEST_FILE,
    ONNX_DATA_FILE,
    ONNX_FILE,
    PINNED_REVISIONS,
    PINNED_SHA256,
    TOKENIZER_FILE,
    ModelFiles,
    fetch_model,
    sha256_of,
)
from tests.model_files_support import (
    CONTENT,
    LOGGER,
    REPOSITORY,
    SLUG,
    SPLIT_CONTENT,
    SPLIT_DIGESTS,
    FakeHub,
    offline,
    write_model,
)
from tests.onnx_support import field, graph, model, onnx_bytes, tensor

CHANGED_GRAPH = model(graph(initializers=(tensor("model.onnx_data"),)), after=field(30, "changed"))


@pytest.fixture
def offline_model(tmp_path):
    return offline(tmp_path)


@pytest.fixture
def offline_split_model(tmp_path):
    return offline(tmp_path, SPLIT_CONTENT)


@pytest.mark.parametrize("repository_pinned", [False, True], ids=["a model that is not pinned", "a pinned model"])
def test_a_graph_that_names_the_data_file_gets_it_fetched_after_the_other_two_and_recorded_with_its_hash(
    tmp_path, monkeypatch, caplog, repository_pinned,
):
    revision = None
    if repository_pinned:
        revision = "2" * 40
        monkeypatch.setitem(PINNED_REVISIONS, REPOSITORY, revision)
        monkeypatch.setitem(PINNED_SHA256, REPOSITORY, SPLIT_DIGESTS)
    hub = FakeHub(monkeypatch, contents=SPLIT_CONTENT)
    caplog.set_level(logging.INFO, logger=LOGGER)
    root = tmp_path / SLUG

    files = fetch_model(REPOSITORY, tmp_path)

    names = (ONNX_FILE, TOKENIZER_FILE, ONNX_DATA_FILE)
    assert hub.requests == [{"repo_id": REPOSITORY, "filename": name, "revision": revision, "local_dir": root} for name in names]
    assert files == ModelFiles(
        root / ONNX_FILE, root / TOKENIZER_FILE, SPLIT_DIGESTS[ONNX_FILE], root, root / ONNX_DATA_FILE, SPLIT_DIGESTS[ONNX_DATA_FILE],
    )
    assert json.loads((root / MANIFEST_FILE).read_text()) == {
        "repository": REPOSITORY, "revision": revision or "main", "sha256": SPLIT_DIGESTS,
    }
    assert [m for m in caplog.messages if m.startswith("Fetching")] == [
        f"Fetching {name} of {REPOSITORY} from Hugging Face into {root}" for name in names
    ]


def test_a_model_with_all_its_weights_in_the_graph_has_no_data_file_and_none_is_asked_for(tmp_path, monkeypatch):
    hub = FakeHub(monkeypatch)

    files = fetch_model(REPOSITORY, tmp_path)

    assert (files.onnx_data, files.onnx_data_sha256) == (None, None)
    assert [request["filename"] for request in hub.requests] == [ONNX_FILE, TOKENIZER_FILE]


def test_a_data_file_that_is_already_there_is_never_fetched_and_is_hashed(offline_split_model, monkeypatch):
    model_dir, root = offline_split_model
    hub = FakeHub(monkeypatch, contents=SPLIT_CONTENT)

    files = fetch_model(REPOSITORY, model_dir)

    assert hub.requests == []
    assert (files.onnx_data, files.onnx_data_sha256) == (root / ONNX_DATA_FILE, SPLIT_DIGESTS[ONNX_DATA_FILE])
    assert json.loads((root / MANIFEST_FILE).read_text())["sha256"] == SPLIT_DIGESTS


def test_only_the_data_file_is_fetched_when_it_is_the_one_that_is_missing(offline_split_model, monkeypatch):
    model_dir, root = offline_split_model
    (root / ONNX_DATA_FILE).unlink()
    hub = FakeHub(monkeypatch, contents=SPLIT_CONTENT)

    fetch_model(REPOSITORY, model_dir)

    assert [request["filename"] for request in hub.requests] == [ONNX_DATA_FILE]
    assert (root / ONNX_DATA_FILE).read_bytes() == SPLIT_CONTENT[ONNX_DATA_FILE]


def test_a_data_file_that_cannot_be_fetched_is_named_with_the_cause_and_the_place_to_copy_it_to(tmp_path, monkeypatch):
    failure = httpx.ConnectError("name resolution failed")
    hub = FakeHub(monkeypatch, failure, only=ONNX_DATA_FILE, contents=SPLIT_CONTENT)
    root = tmp_path / SLUG

    with pytest.raises(TensorRTStartupError) as raised:
        fetch_model(REPOSITORY, tmp_path)

    assert raised.value.cause == "model-unavailable"
    assert str(raised.value) == (
        f"cannot fetch {ONNX_DATA_FILE} of {REPOSITORY} from Hugging Face (ConnectError: name resolution failed). "
        f"Check the network, or copy the file to {root / ONNX_DATA_FILE} by hand."
    )
    assert [request["filename"] for request in hub.requests] == [ONNX_FILE, TOKENIZER_FILE, ONNX_DATA_FILE]
    assert not (root / MANIFEST_FILE).exists()


@pytest.mark.parametrize(
    ("replaced", "named"),
    [((ONNX_DATA_FILE,), ONNX_DATA_FILE), ((ONNX_FILE, ONNX_DATA_FILE), ONNX_FILE)],
    ids=["the data file", "the graph and the data file, of which the graph is checked first"],
)
def test_a_file_of_a_split_model_that_no_longer_matches_the_manifest_is_named(offline_split_model, replaced, named):
    model_dir, root = offline_split_model
    fetch_model(REPOSITORY, model_dir)
    for name in replaced:
        (root / name).write_bytes(SPLIT_CONTENT[name] + b"!" if name == ONNX_DATA_FILE else CHANGED_GRAPH)

    with pytest.raises(TensorRTStartupError) as raised:
        fetch_model(REPOSITORY, model_dir)

    assert raised.value.cause == "model-unavailable"
    assert str(raised.value) == (
        f"{named} in {root} no longer matches the SHA-256 recorded in {root / MANIFEST_FILE}. "
        f"Delete {root} to fetch the model again."
    )


def test_a_data_file_that_is_fetched_again_must_match_the_manifest_like_any_other(offline_split_model, monkeypatch):
    model_dir, root = offline_split_model
    fetch_model(REPOSITORY, model_dir)
    (root / ONNX_DATA_FILE).unlink()
    FakeHub(monkeypatch, contents={**SPLIT_CONTENT, ONNX_DATA_FILE: b"other weights"})

    with pytest.raises(TensorRTStartupError, match=f"^{ONNX_DATA_FILE} in .* no longer matches the SHA-256 recorded in"):
        fetch_model(REPOSITORY, model_dir)


def test_a_data_file_that_cannot_be_read_is_named_with_the_reason(offline_split_model, monkeypatch):
    model_dir, root = offline_split_model
    sha256 = sha256_of

    def unreadable(path):
        if path.name == "model.onnx_data":
            raise OSError(5, "Input/output error")
        return sha256(path)

    monkeypatch.setattr(tensorrt_model, "sha256_of", unreadable)

    with pytest.raises(TensorRTStartupError) as raised:
        fetch_model(REPOSITORY, model_dir)

    assert str(raised.value) == f"cannot read the model files in {root} (OSError: [Errno 5] Input/output error)"


@pytest.mark.parametrize(
    ("locations", "named"),
    [
        (("other.bin",), "'other.bin'"),
        (("../../etc/passwd",), "'../../etc/passwd'"),
        (("/etc/passwd",), "'/etc/passwd'"),
        (("onnx/model.onnx_data",), "'onnx/model.onnx_data'"),
        (("sub/model.onnx_data",), "'sub/model.onnx_data'"),
        (("model.onnx_data/",), "'model.onnx_data/'"),
        (("MODEL.ONNX_DATA",), "'MODEL.ONNX_DATA'"),
        (("",), "''"),
        (("model.onnx_data", "b.bin", "a.bin"), "'a.bin', 'b.bin'"),
    ],
)
def test_a_graph_that_reads_its_weights_from_any_other_path_is_refused_with_nothing_fetched(tmp_path, monkeypatch, locations, named):
    root = tmp_path / SLUG
    write_model(root, ONNX_FILE, TOKENIZER_FILE, contents={**CONTENT, ONNX_FILE: onnx_bytes(*locations)})
    hub = FakeHub(monkeypatch, contents=SPLIT_CONTENT)

    with pytest.raises(TensorRTStartupError) as raised:
        fetch_model(REPOSITORY, tmp_path)

    assert raised.value.cause == "model-unavailable"
    assert str(raised.value) == (
        f"the graph in {root / ONNX_FILE} keeps weights in {named}, but only {ONNX_DATA_FILE} is supported "
        "as a file of weights beside the graph."
    )
    assert hub.requests == []
    assert not (root / MANIFEST_FILE).exists()
    assert not (root / ONNX_DATA_FILE).exists()


def test_a_graph_that_cannot_be_read_is_refused_with_the_reason_and_the_directory_to_delete(tmp_path, monkeypatch):
    FakeHub(monkeypatch, contents={**CONTENT, ONNX_FILE: b"the onnx export"})
    root = tmp_path / SLUG

    with pytest.raises(TensorRTStartupError) as raised:
        fetch_model(REPOSITORY, tmp_path)

    assert raised.value.cause == "model-unavailable"
    assert str(raised.value) == (
        f"{root / ONNX_FILE} cannot be read as an ONNX model (ValueError: a field has the wire type 4, "
        f"which ONNX does not use). Delete {root} to fetch the model again."
    )
    assert isinstance(raised.value.__cause__, ValueError)
    assert not (root / MANIFEST_FILE).exists()


def test_a_graph_that_the_process_may_not_read_is_named_the_same_way(offline_model, monkeypatch):
    model_dir, root = offline_model

    def refuse(path):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(tensorrt_model, "external_data_locations", refuse)

    with pytest.raises(TensorRTStartupError) as raised:
        fetch_model(REPOSITORY, model_dir)

    assert str(raised.value) == (
        f"{root / ONNX_FILE} cannot be read as an ONNX model (PermissionError: [Errno 13] Permission denied). "
        f"Delete {root} to fetch the model again."
    )


