# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The supported models: the revision and the SHA-256 of each file that the server pins, how a fetched or copied file is held to them,
and the warning about a model that is not on the list.
"""
import json
import logging

import pytest

from app.exceptions import TensorRTStartupError
from app.repositories.embeddings import tensorrt_model
from app.repositories.embeddings.supported_models import SUPPORTED_MODELS
from app.repositories.embeddings.tensorrt_model import (
    MANIFEST_FILE,
    ONNX_DATA_FILE,
    ONNX_FILE,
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
    SPLIT_CONTENT,
    SPLIT_DIGESTS,
    FakeHub,
    offline,
    pin,
)
from tests.onnx_support import onnx_bytes

UNSUPPORTED = (
    "{setting}=acme/tiny-encoder is not in the supported list, untested: it is fetched at revision main, "
    "which can change, and nothing proves that it works."
)


@pytest.fixture
def offline_model(tmp_path):
    return offline(tmp_path)


@pytest.fixture
def offline_split_model(tmp_path):
    return offline(tmp_path, SPLIT_CONTENT)


@pytest.fixture
def pinned(monkeypatch):
    return pin(monkeypatch)


# The supported models: the revision of each, and the SHA-256 of its graph and of its tokenizer
SUPPORTED = {
    "Xenova/ms-marco-MiniLM-L-12-v2": (
        "42a4a787e30451cf9dbd09080c2a5b8dde332c1e",
        "3a6d50ce60de831c8c68197df674eeb878d4ff34bb1aca5d1f3cb346c9075dba",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
    "BAAI/bge-small-en-v1.5": (
        "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
    "Xenova/bge-small-en-v1.5": (
        "ea104dacec62c0de699686887e3f920caeb4f3e3",
        "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
    "BAAI/bge-base-en-v1.5": (
        "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
        "9bc579acdba21c253c62a9bf866891355a63ffa3442b52c8a37d75b2ccb91848",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
    "Xenova/e5-small-v2": (
        "02af79985278377e65c724a76275707cb0333c70",
        "b2a43b66f7f9b6f29643a21340ad7c03d2d91e6bd5d43429a77799a9ee880eb0",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
    "intfloat/e5-small-v2": (
        "02af79985278377e65c724a76275707cb0333c70",
        "b2a43b66f7f9b6f29643a21340ad7c03d2d91e6bd5d43429a77799a9ee880eb0",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
    "intfloat/e5-base-v2": (
        "f52bf8ec8c7124536f0efb74aca902b2995e5bcd",
        "157f97ef1957d34f52efa26f8031371bf9043acc45460cec7ebe94631ac0e96b",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
    "intfloat/multilingual-e5-small": (
        "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
        "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    ),
    "nomic-ai/nomic-embed-text-v1.5": (
        "e9b6763023c676ca8431644204f50c2b100d9aab",
        "147d5aa88c2101237358e17796cf3a227cead1ec304ec34b465bb08e9d952965",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
    "Snowflake/snowflake-arctic-embed-m-v1.5": (
        "e58a8f756156a1293d763f17e3aae643474e9b8a",
        "bc6f7662487a0796e6f86229c8e5c3ab2f7059e08e0bb2f524125273f72171c4",
        "91f1def9b9391fdabe028cd3f3fcc4efd34e5d1f08c3bf2de513ebb5911a1854",
    ),
    "sentence-transformers/all-MiniLM-L6-v2": (
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    ),
    "sentence-transformers/all-mpnet-base-v2": (
        "e8c3b32edf5434bc2275fc9bab85f82640a19130",
        "74187b16d9c946fea252e120cfd7a12c5779d8b8b86838a2e4c56573c47941bd",
        "b8be2c30ba5dd723a6d5ee26d013da103d5408d92ddcb23747622f9e48f1d842",
    ),
    "cross-encoder/ms-marco-MiniLM-L-6-v2": (
        "233902d25c440f23af6f7d6e94d2946bac0bee0a",
        "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
    "cross-encoder/ms-marco-MiniLM-L-12-v2": (
        "7b0235231ca2674cb8ca8f022859a6eba2b1c968",
        "2ac389ab6abe08dcbddf2c41a69b6a18853e0dca440adbc2abc1adfcee46483f",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
    "BAAI/bge-reranker-base": (
        "2cfc18c9415c912f9d8155881c133215df768a70",
        "15b9a8c3da82eddf263df571281166e00e9308fe19d077084b642ebfcaf06d2b",
        "9eb652ac4e40cc093272bbbe0f55d521cf67570060227109b5cdc20945a4489e",
    ),
    "mixedbread-ai/mxbai-rerank-base-v1": (
        "800f24c113213a187e65bde9db00c15a2bb12738",
        "acd44aff3ed526079ed44cffac2e549ce70805ea193d70973c98b67e09efec1a",
        "305674b4d785287feecfb5f73f24aa75e9b57c87c579cfe24fbd207987d4b4c4",
    ),
    "Alibaba-NLP/gte-reranker-modernbert-base": (
        "f7481e6055501a30fb19d090657df9ec1f79ab2c",
        "c6d3226502addbcd4d2cf273802957ebf8a2a6bf94037dcb9b1d95bfc01e5d93",
        "2aea6ff4701d063e7e029b6be695a1659f2caaa2ae4fb0e8b18285818271becd",
    ),
}


def test_the_supported_models_are_pinned_to_the_revisions_and_the_digests_that_were_checked():
    revisions = {repository: revision for repository, (revision, _onnx, _tokenizer) in SUPPORTED.items()}
    digests = {
        repository: {ONNX_FILE: onnx, TOKENIZER_FILE: tokenizer} for repository, (_revision, onnx, tokenizer) in SUPPORTED.items()
    }
    assert dict(PINNED_REVISIONS) == revisions
    assert dict(PINNED_SHA256) == digests
    assert list(PINNED_REVISIONS) == list(SUPPORTED)  # the order the table is read in



def test_every_supported_model_is_pinned_to_a_revision_and_to_the_digest_of_each_of_its_files():
    assert set(PINNED_SHA256) == set(PINNED_REVISIONS)
    assert set(SUPPORTED_MODELS) <= set(PINNED_REVISIONS)
    for repository, revision in PINNED_REVISIONS.items():
        assert len(revision) == 40
        assert set(revision) <= set("0123456789abcdef")
        assert {ONNX_FILE, TOKENIZER_FILE} <= set(PINNED_SHA256[repository]) <= {ONNX_FILE, TOKENIZER_FILE, ONNX_DATA_FILE}
        for digest in PINNED_SHA256[repository].values():
            assert len(digest) == 64
            assert set(digest) <= set("0123456789abcdef")


def test_files_that_are_the_pinned_ones_are_accepted_without_a_warning(offline_model, pinned, caplog):
    model_dir, root = offline_model
    caplog.set_level(logging.INFO, logger=LOGGER)

    files = fetch_model(REPOSITORY, model_dir)

    assert files.onnx_sha256 == DIGESTS[ONNX_FILE]
    assert [record for record in caplog.records if record.levelno >= logging.WARNING] == []
    assert json.loads((root / MANIFEST_FILE).read_text())["revision"] == pinned


@pytest.mark.parametrize(
    ("replaced", "named"),
    [
        ((ONNX_FILE,), ONNX_FILE),
        ((TOKENIZER_FILE,), TOKENIZER_FILE),
        ((ONNX_FILE, TOKENIZER_FILE), f"{ONNX_FILE}, {TOKENIZER_FILE}"),
    ],
)
def test_a_file_that_is_not_the_pinned_one_is_refused_before_anything_is_recorded(offline_model, pinned, replaced, named):
    model_dir, root = offline_model
    for name in replaced:
        (root / name).write_bytes(b"replaced" if name == TOKENIZER_FILE else onnx_bytes(raw=b"replaced"))

    with pytest.raises(TensorRTStartupError) as raised:
        fetch_model(REPOSITORY, model_dir)

    assert raised.value.cause == "model-unavailable"
    assert str(raised.value) == (
        f"{named} in {root} does not match the SHA-256 that this server pins for {REPOSITORY} at revision {pinned}. "
        f"Delete {root} to fetch the model again."
    )
    assert not (root / MANIFEST_FILE).exists()


def test_a_fetched_file_that_is_not_the_pinned_one_is_refused_too(tmp_path, monkeypatch, pinned):
    FakeHub(monkeypatch, contents={**CONTENT, TOKENIZER_FILE: b'{"another": "tokenizer"}'})

    with pytest.raises(TensorRTStartupError, match=f"^{TOKENIZER_FILE} in .* does not match the SHA-256 that this server pins for"):
        fetch_model(REPOSITORY, tmp_path)


def test_a_file_that_the_pins_do_not_list_is_recorded_and_not_compared_with_them(offline_split_model, monkeypatch, pinned):
    model_dir, root = offline_split_model
    monkeypatch.setitem(
        PINNED_SHA256, REPOSITORY, {name: SPLIT_DIGESTS[name] for name in (ONNX_FILE, TOKENIZER_FILE)},
    )

    files = fetch_model(REPOSITORY, model_dir)

    assert files.onnx_data_sha256 == SPLIT_DIGESTS[ONNX_DATA_FILE]
    assert json.loads((root / MANIFEST_FILE).read_text())["sha256"] == SPLIT_DIGESTS


def test_the_graph_is_not_read_before_its_digest_has_been_checked(offline_split_model, monkeypatch, pinned):
    """A file that is not the pinned one is refused before anything in it is read, so it has no say in what is fetched."""
    model_dir, root = offline_split_model
    (root / ONNX_FILE).write_bytes(b"replaced")
    reads = []
    monkeypatch.setattr(tensorrt_model, "external_data_locations", reads.append)

    with pytest.raises(TensorRTStartupError, match=f"^{ONNX_FILE} in .* does not match the SHA-256 that this server pins"):
        fetch_model(REPOSITORY, model_dir)

    assert reads == []


def test_a_pinned_data_file_is_checked_like_the_other_files(offline_split_model, monkeypatch, pinned):
    model_dir, root = offline_split_model
    monkeypatch.setitem(PINNED_SHA256, REPOSITORY, SPLIT_DIGESTS)

    assert fetch_model(REPOSITORY, model_dir).onnx_data_sha256 == SPLIT_DIGESTS[ONNX_DATA_FILE]

    (root / ONNX_DATA_FILE).write_bytes(b"other weights")
    (root / MANIFEST_FILE).unlink()
    with pytest.raises(TensorRTStartupError, match=f"^{ONNX_DATA_FILE} in {root} does not match the SHA-256 that this server pins for"):
        fetch_model(REPOSITORY, model_dir)


@pytest.mark.parametrize(("setting", "arguments"), [("EMBEDDING_MODEL", ()), ("RERANKING_MODEL", ("RERANKING_MODEL",))])
def test_a_model_that_is_not_supported_warns_once_at_every_start_whether_its_files_are_fetched_or_not(
    tmp_path, monkeypatch, caplog, setting, arguments,
):
    caplog.set_level(logging.INFO, logger=LOGGER)
    FakeHub(monkeypatch)

    fetch_model(REPOSITORY, tmp_path, *arguments)  # the first start fetches the files, the second one finds them
    fetch_model(REPOSITORY, tmp_path, *arguments)

    warnings = [(record.name, record.levelno, record.getMessage()) for record in caplog.records if record.levelno >= logging.WARNING]
    assert warnings == [(LOGGER, logging.WARNING, UNSUPPORTED.format(setting=setting))] * 2


def test_the_warning_comes_before_the_first_download(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    FakeHub(monkeypatch)

    fetch_model(REPOSITORY, tmp_path)

    assert [record.levelno for record in caplog.records][:2] == [logging.WARNING, logging.INFO]
    assert caplog.messages[1].startswith("Fetching ")


@pytest.mark.parametrize("repository", sorted(PINNED_REVISIONS))
def test_a_model_of_the_supported_list_is_not_warned_about(tmp_path, monkeypatch, caplog, repository):
    caplog.set_level(logging.INFO, logger=LOGGER)
    monkeypatch.setitem(PINNED_SHA256, repository, {})
    FakeHub(monkeypatch)

    fetch_model(repository, tmp_path)

    assert [record for record in caplog.records if record.levelno >= logging.WARNING] == []
