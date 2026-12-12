# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""A model whose weights are in ``onnx/model.onnx_data``, from the files on disk to an engine on the real GPU.

The model is two files of a few bytes: a graph that multiplies its input by one weight, and the weight (a float) in the
data file. What comes out of the engine is the weight, so it shows which data file the engine was built from.
"""
import struct

import numpy as np
import pytest

from app.exceptions import TensorRTStartupError
from app.repositories.embeddings.tensorrt_cache import open_engine
from app.repositories.embeddings.tensorrt_model import (
    DATA_LOCATION,
    ONNX_DATA_FILE,
    ONNX_FILE,
    TOKENIZER_FILE,
    fetch_model,
)
from app.repositories.embeddings.tensorrt_runtime import OptimizationProfile, probe_gpu
from tests.onnx_support import scaling_model

pytestmark = pytest.mark.gpu

REPOSITORY = "acme/tiny-scaler"
PROFILE = OptimizationProfile(min_shape=(1, 2), opt_shape=(2, 4), max_shape=(2, 4))


def write_scaler(models, weight):
    """The model ``REPOSITORY`` with its weight in the data file, as copied onto an offline host."""
    root = models / "acme--tiny-scaler"
    (root / "onnx").mkdir(parents=True, exist_ok=True)
    (root / ONNX_FILE).write_bytes(scaling_model(DATA_LOCATION))
    (root / ONNX_DATA_FILE).write_bytes(struct.pack("<f", weight))
    (root / TOKENIZER_FILE).write_text("{}")
    return root


def engine_for(models, cache):
    """The files of the model in ``models`` checked, and an engine opened from them with both digests."""
    files = fetch_model(REPOSITORY, models)
    return files, open_engine(
        onnx_path=files.onnx,
        model_sha256=files.onnx_sha256,
        data_sha256=files.onnx_data_sha256,
        group_name="scaler",
        cache_dir=cache,
        gpu=probe_gpu(),
        tf32=False,
        profile=PROFILE,
        contexts=1,
    )


def scaled(opened):
    try:
        return opened.engine.infer({"x": np.ones((2, 4), dtype=np.float32)})
    finally:
        opened.engine.close()


def test_an_engine_is_built_from_the_graph_and_the_data_file_beside_it(tmp_path):
    write_scaler(tmp_path / "models", 3.0)

    files, opened = engine_for(tmp_path / "models", tmp_path / "cache")

    assert files.onnx_data == tmp_path / "models" / "acme--tiny-scaler" / ONNX_DATA_FILE
    assert (opened.cache_hit, opened.reason) == (False, "no cached engine")
    assert scaled(opened).tolist() == [[3.0] * 4] * 2


def test_an_engine_of_one_data_file_is_not_taken_for_the_engine_of_another_with_the_same_graph(tmp_path):
    """The graph is the same file in both models, so only the digest of the data file tells the engines apart."""
    write_scaler(tmp_path / "models", 3.0)
    first_files, first = engine_for(tmp_path / "models", tmp_path / "cache")
    assert scaled(first).tolist() == [[3.0] * 4] * 2

    second_models = tmp_path / "other"
    write_scaler(second_models, 5.0)
    second_files, second = engine_for(second_models, tmp_path / "cache")

    assert second_files.onnx_sha256 == first_files.onnx_sha256
    assert second_files.onnx_data_sha256 != first_files.onnx_data_sha256
    assert second.cache_hit is False
    assert second.reason == (
        f"fingerprint changed: model_data_sha256 ({first_files.onnx_data_sha256[:40]} -> {second_files.onnx_data_sha256[:40]})"
    )
    assert scaled(second).tolist() == [[5.0] * 4] * 2


def test_the_engine_is_found_again_on_the_next_start_and_still_computes_with_the_data_file(tmp_path):
    write_scaler(tmp_path / "models", 3.0)
    scaled(engine_for(tmp_path / "models", tmp_path / "cache")[1])

    _files, again = engine_for(tmp_path / "models", tmp_path / "cache")

    assert (again.cache_hit, again.reason) == (True, "cache hit")
    assert scaled(again).tolist() == [[3.0] * 4] * 2


def test_a_data_file_that_was_replaced_stops_the_start_before_any_engine_is_built(tmp_path):
    root = write_scaler(tmp_path / "models", 3.0)
    scaled(engine_for(tmp_path / "models", tmp_path / "cache")[1])
    (root / ONNX_DATA_FILE).write_bytes(struct.pack("<f", 9.0))

    with pytest.raises(TensorRTStartupError, match=f"^{ONNX_DATA_FILE} in .* no longer matches the SHA-256 recorded in"):
        engine_for(tmp_path / "models", tmp_path / "cache")
