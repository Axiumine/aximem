# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""What both TensorRT adapters share: the start-up report line an operator reads, the finite check and batch padding.

The report is built from real values (a GPU description, a memory reading, the installed TensorRT version) and its text is
compared whole, because it is the one line the log holds about how the engine came up. The padding is checked on real
``tokenizers`` encodings of a small word-level vocabulary: ``pad_batch`` only reads ``ids``, ``attention_mask`` and
``type_ids`` of an encoding.
"""
from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit

from app.exceptions import TensorRTError
from app.repositories.embeddings.tensorrt_common import (
    StartupReport,
    engine_profile,
    ensure_finite,
    layer_norm,
    pad_batch,
)
from app.repositories.embeddings.tensorrt_runtime import (
    GpuInfo,
    GpuMemory,
    OptimizationProfile,
    tensorrt_version,
)

GPU = GpuInfo(name="NVIDIA Test GPU", compute_capability="8.6", driver_version="580.65.06", total_bytes=26_340_000_000)
MEMORY = GpuMemory(process_bytes=int(4.5 * 1024**3), used_bytes=6 * 1024**3, total_bytes=25_447_170_048)


def report(*, cache_hit, tf32, role="embedder", reason="the fingerprint changed"):
    return StartupReport(
        role=role, seconds=1.236, cache_hit=cache_hit, reason=reason, engine_dir=Path("/cache/engines/0123456789abcdef"),
        gpu=GPU, tf32=tf32, workers=3, max_batch=12, cuda_context=0xABC123, memory=MEMORY,
    )


@pytest.mark.parametrize(
    ("cache_hit", "tf32", "source", "precision"),
    [
        (True, False, "cache hit", "strict fp32"),
        (True, True, "cache hit", "TF32"),
        (False, False, "rebuilt (the fingerprint changed)", "strict fp32"),
        (False, True, "rebuilt (the fingerprint changed)", "TF32"),
    ],
)
def test_the_start_up_report_is_one_line_that_names_everything_the_engine_came_up_with(cache_hit, tf32, source, precision):
    summary = report(cache_hit=cache_hit, tf32=tf32).summary()

    assert summary == (
        f"TensorRT {tensorrt_version()} embedder ready in 1.24s: engine {source}; "
        "NVIDIA Test GPU (25 GiB), compute capability 8.6, driver 580.65.06; "
        f"{precision}; 3 worker(s); batches of up to 12; /cache/engines/0123456789abcdef; "
        "CUDA context 0xabc123; this process holds 4.50 GiB; the device has 6.00 of 24 GiB in use"
    )


@pytest.mark.parametrize(("max_batch", "profile"), [
    (5, OptimizationProfile((1, 2), (5, 336), (5, 512))),  # tuned for no more rows than the largest batch holds
    (20, OptimizationProfile((1, 2), (20, 336), (20, 512))),
    (30, OptimizationProfile((1, 2), (20, 336), (30, 512))),
    (1, OptimizationProfile((1, 2), (1, 336), (1, 512))),
])
def test_an_engine_is_built_for_one_to_the_largest_batch_of_rows_and_two_to_512_tokens(max_batch, profile):
    assert engine_profile(max_batch, typical=(20, 336)) == profile


@pytest.mark.parametrize(("window", "profile"), [
    (512, OptimizationProfile((1, 2), (16, 128), (16, 512))),  # the window of the bge models, and the default
    (256, OptimizationProfile((1, 2), (16, 128), (16, 256))),
    (64, OptimizationProfile((1, 2), (16, 64), (16, 64))),  # tuned for no more tokens than the window holds
    (8192, OptimizationProfile((1, 2), (16, 128), (16, 8192))),
])
def test_an_engine_is_built_for_two_tokens_up_to_the_window_of_its_model(window, profile):
    assert engine_profile(16, typical=(16, 128), window=window) == profile


def test_an_engine_is_built_for_a_window_of_512_unless_the_model_has_another():
    assert engine_profile(16, typical=(16, 128)) == engine_profile(16, typical=(16, 128), window=512)


def test_the_start_up_report_names_the_role_of_the_adapter():
    assert " reranker ready in " in report(cache_hit=True, tf32=False, role="reranker").summary()


def test_the_start_up_report_cannot_be_changed_after_it_was_made():
    with pytest.raises(AttributeError):
        report(cache_hit=True, tf32=False).tf32 = True


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize(("role", "what"), [("embedder", "embeddings"), ("reranker", "scores")])
def test_a_result_that_is_not_a_number_is_refused_with_the_role_and_the_kind_of_result(bad, role, what):
    with pytest.raises(TensorRTError) as raised:
        ensure_finite(np.array([[1.0, 2.0], [bad, 3.0]], dtype=np.float32), role, what)

    assert str(raised.value) == f"the TensorRT {role} produced non-finite {what}"


@pytest.mark.parametrize(
    "values",
    [np.array([0.0, -1.5, 3.4e38], dtype=np.float32), np.zeros((3, 2)), np.empty((0, 4))],
)
def test_numbers_pass_the_finite_check(values):
    assert ensure_finite(values, "embedder", "embeddings") is None


@pytest.fixture(scope="module")
def encode():
    """Encodings of a five-word vocabulary: ``encode("red green")`` is one text, ``encode("red", "blue")`` a pair."""
    vocabulary = {"[PAD]": 0, "[UNK]": 1, "red": 2, "green": 3, "blue": 4}
    tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    return tokenizer.encode


def test_a_batch_is_padded_to_its_longest_text_row_by_row(encode):
    encodings = [encode("red", "blue green"), encode("green"), encode("blue red green")]

    for pad_id in (7, np.int32(7), np.uint8(7), 7.0):  # the model takes int64 whatever type the id of the padding has
        features = pad_batch(encodings, pad_id=pad_id, minimum=2)

        assert list(features) == ["input_ids", "attention_mask", "token_type_ids"]
        assert features["input_ids"].tolist() == [[2, 4, 3], [3, 7, 7], [4, 2, 3]]
        assert features["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0], [1, 1, 1]]
        assert features["token_type_ids"].tolist() == [[0, 1, 1], [0, 0, 0], [0, 0, 0]]
        assert {array.dtype for array in features.values()} == {np.dtype(np.int64)}


@pytest.mark.parametrize(
    ("minimum", "width"),
    [(2, 3), (3, 3), (5, 5)],
    ids=["the longest text is wider", "as wide as the minimum", "the minimum is wider"],
)
def test_a_batch_is_never_padded_to_fewer_tokens_than_the_minimum(encode, minimum, width):
    features = pad_batch([encode("red green blue"), encode("blue")], pad_id=9, minimum=minimum)

    assert {array.shape for array in features.values()} == {(2, width)}
    assert features["input_ids"][1].tolist() == [4] + [9] * (width - 1)
    assert features["attention_mask"][1].tolist() == [1] + [0] * (width - 1)


def test_a_single_short_text_is_padded_up_to_the_minimum(encode):
    features = pad_batch([encode("red")], pad_id=7, minimum=2)

    assert features["input_ids"].tolist() == [[2, 7]]
    assert features["attention_mask"].tolist() == [[1, 0]]
    assert features["token_type_ids"].tolist() == [[0, 0]]


def test_the_layer_norm_centres_each_row_and_divides_it_by_its_spread_plus_torchs_epsilon():
    rows = np.array([[0.0, 2.0], [10.0, 12.0]])  # two rows of two: mean 1 and 11, variance 1
    wide = np.array([[1.0, 3.0, 5.0, 7.0]])  # mean 4, variance 5

    assert layer_norm(rows) == pytest.approx(
        np.array([[-1.0, 1.0], [-1.0, 1.0]]) / np.sqrt(1.0 + 1e-5), abs=1e-14,
    )
    assert layer_norm(wide) == pytest.approx(np.array([[-3.0, -1.0, 1.0, 3.0]]) / np.sqrt(5.0 + 1e-5), abs=1e-14)


def test_each_row_is_divided_by_its_own_spread_and_not_by_the_spread_of_all_the_rows():
    rows = np.array([[0.0, 2.0], [0.0, 20.0], [-3.0, 3.0]])  # variances 1, 100 and 9: only a per-row norm tells them apart

    assert layer_norm(rows) == pytest.approx(
        np.array([[-1.0 / np.sqrt(1.0 + 1e-5), 1.0 / np.sqrt(1.0 + 1e-5)],
                  [-10.0 / np.sqrt(100.0 + 1e-5), 10.0 / np.sqrt(100.0 + 1e-5)],
                  [-3.0 / np.sqrt(9.0 + 1e-5), 3.0 / np.sqrt(9.0 + 1e-5)]]),
        abs=1e-14,
    )


def test_the_layer_norm_gives_one_row_per_row_and_keeps_the_shape_whatever_the_spreads():
    rows = np.array([[1.0, 2.0, 4.0], [10.0, 10.0, 40.0]])

    normed = layer_norm(rows)

    assert normed.shape == (2, 3)
    assert normed.mean(axis=1) == pytest.approx([0.0, 0.0], abs=1e-12)
    assert normed.var(axis=1) == pytest.approx([1.0, 1.0], rel=1e-4)  # each row is a unit spread, which one norm of all of them is not


def test_a_row_of_equal_values_has_a_layer_norm_of_zeros_and_not_a_division_by_zero():
    assert layer_norm(np.array([[2.5, 2.5, 2.5]])) == pytest.approx(np.zeros((1, 3)), abs=0)
