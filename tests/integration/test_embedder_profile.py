# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The embedder's model profile on the real GPU: the bge vectors stay what they were, and a mean-pooling model works.

Three real models run in strict fp32 on TensorRT. ``BAAI/bge-small-en-v1.5`` is the default (CLS pooling, no prefix): its
vectors were recorded from the code before profiles existed (``tests/fixtures/embedder``) and must come out bit for bit the
same. ``intfloat/e5-small-v2`` (its ONNX file comes from the mirror ``Xenova/e5-small-v2``) pools with the mean over the attention mask and
writes ``query: `` and ``passage: `` before a text, and ``multi-qa-distilbert-cos-v1`` is a DistilBERT model, whose graph has no
``token_type_ids``. Their golden values come from a CPU fp32 reference of the same ONNX files (ONNX Runtime on the CPU, the same
tokenizer, the same pooling, in float64), so the tolerances are small but not bit-exact.

A model directory is the one the tests already cache the ONNX file and tokenizer in; the metadata files that a profile reads are
written into a directory of the test's own (``tests/profile_files.py``: the values of the real repositories), so that what the
test proves does not depend on which files the fetch of the model happens to bring.
"""
import contextlib
import dataclasses
import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pytest

from app.config.settings import settings
from app.exceptions import TensorRTError, TensorRTStartupError
from app.repositories.embeddings import supported_models, tensorrt_model
from app.repositories.embeddings import tensorrt_embedder as embedder_module
from app.repositories.embeddings.model_profile import DEFAULT_INPUT_NAMES, ModelProfile
from app.repositories.embeddings.tensorrt_common import (
    MIN_SEQUENCE,
    engine_profile,
    pad_batch,
)
from app.repositories.embeddings.tensorrt_embedder import (
    TYPICAL_SHAPE,
    TensorRTEmbeddingsAdapter,
)
from app.repositories.embeddings.tensorrt_runtime import (
    OptimizationProfile,
    process_gpu_bytes,
)
from tests.profile_files import (
    BGE_FILES,
    DISTIL_FILES,
    E5_FILES,
    PIPELINE_WITHOUT_NORMALIZE,
    model_files,
)

pytestmark = pytest.mark.gpu

BGE = "BAAI/bge-small-en-v1.5"
E5 = "intfloat/e5-small-v2"  # its graph and tokenizer come from the mirror Xenova/e5-small-v2 (ONNX_SOURCES)
DISTIL_MIRROR = "Xenova/multi-qa-distilbert-cos-v1"
BEFORE_PROFILES = json.loads(
    (Path(__file__).parent.parent / "fixtures" / "embedder" / "bge-small-en-v1.5-before-profiles.json").read_text(),
)
TOLERANCE = 1e-5
LOGGER = "app.repositories.embeddings.tensorrt_embedder"

TEXTS = [
    "The cat sat on the mat.",
    "A kitten rests on a rug.",
    "Quarterly revenue grew 12 percent.",
    "Use uv tool install for pinned global CLI tooling",
    "x",
]
# The first six components of the e5-small-v2 vector of each text, with ``passage: `` before it, with ``query: `` before it, and
# with nothing before it (CPU fp32 reference).
E5_PASSAGE = [
    [-0.039884, 0.027189, 0.029267, 0.059256, -0.028574, 0.042884],
    [-0.058344, 0.034571, 0.054032, 0.050401, -0.03333, 0.032218],
    [-0.071883, 0.02002, 0.006773, 0.018232, -0.02607, 0.031328],
    [-0.077061, 0.019206, 0.032743, 0.011747, 0.005513, 0.013922],
    [-0.066888, 0.035261, 0.05903, -0.003616, -0.025611, 0.011217],
]
E5_QUERY = [
    [-0.049357, 0.005708, 0.026672, 0.060097, -0.019487, 0.033871],
    [-0.056037, 0.028072, 0.03792, 0.053421, -0.046694, 0.036131],
    [-0.085126, 0.013521, 0.008734, 0.006241, -0.031015, 0.008148],
    [-0.100012, 0.022721, 0.028012, 0.014622, 0.016538, -0.028683],
    [-0.061697, 0.034608, 0.061986, -0.017676, -0.017898, -0.020581],
]
E5_RAW = [
    [-0.038769, 0.019686, 0.03088, 0.061343, -0.028972, 0.037523],
    [-0.056233, 0.034165, 0.049434, 0.050729, -0.035993, 0.027276],
    [-0.086338, 0.022019, 0.011563, 0.015492, -0.036471, 0.015113],
    [-0.09702, 0.026152, 0.031343, 0.006913, 0.015482, -0.026259],
    [-0.063433, 0.04366, 0.072442, -0.020132, -0.014432, -0.006729],
]
# The cosine of each passage vector to every other one, and of each query vector to its own passage vector
E5_PASSAGE_COSINES = [
    [1.0, 0.846161, 0.672085, 0.719926, 0.74838],
    [0.846161, 1.0, 0.665757, 0.722505, 0.715875],
    [0.672085, 0.665757, 1.0, 0.751127, 0.737592],
    [0.719926, 0.722505, 0.751127, 1.0, 0.805422],
    [0.74838, 0.715875, 0.737592, 0.805422, 1.0],
]
E5_QUERY_TO_PASSAGE = [0.898997, 0.945852, 0.904885, 0.948374, 0.936296]
# The same passage vectors cut to 256 and to 128 components and scaled to length 1, without and with the layer norm before the cut
E5_CUT = {
    (256, False): [
        [-0.049332, 0.03363, 0.0362, 0.073293, -0.035344, 0.053043],
        [-0.071152, 0.042161, 0.065893, 0.061465, -0.040647, 0.03929],
        [-0.088409, 0.024622, 0.00833, 0.022424, -0.032064, 0.03853],
        [-0.09588, 0.023896, 0.040738, 0.014616, 0.006859, 0.017321],
        [-0.081782, 0.043113, 0.072175, -0.004421, -0.031314, 0.013715],
    ],
    (256, True): [
        [-0.049219, 0.033748, 0.036318, 0.073413, -0.03523, 0.053162],
        [-0.070926, 0.042393, 0.066127, 0.061699, -0.040419, 0.039523],
        [-0.088105, 0.024937, 0.008644, 0.022739, -0.031754, 0.038846],
        [-0.095669, 0.024113, 0.040956, 0.014832, 0.007075, 0.017538],
        [-0.080971, 0.043934, 0.072998, -0.003603, -0.030499, 0.014534],
    ],
    (128, False): [
        [-0.069416, 0.047322, 0.050938, 0.103131, -0.049732, 0.074638],
        [-0.099595, 0.059014, 0.092234, 0.086036, -0.056896, 0.054997],
        [-0.125905, 0.035065, 0.011863, 0.031934, -0.045663, 0.054871],
        [-0.141795, 0.035339, 0.060247, 0.021615, 0.010143, 0.025616],
        [-0.112872, 0.059502, 0.099612, -0.006101, -0.043218, 0.018929],
    ],
    (128, True): [
        [-0.069246, 0.04748, 0.051095, 0.103283, -0.049565, 0.074793],
        [-0.099258, 0.059328, 0.092542, 0.086345, -0.056565, 0.055311],
        [-0.125401, 0.035493, 0.012303, 0.032364, -0.045196, 0.055291],
        [-0.141449, 0.035651, 0.060555, 0.02193, 0.01046, 0.02593],
        [-0.111643, 0.060576, 0.10065, -0.004968, -0.042052, 0.020039],
    ],
}
# multi-qa-distilbert-cos-v1 (mean pooling, no prefix): the first six components and the cosines (CPU fp32 reference)
DISTIL_VECTORS = [
    [-0.063167, -0.050052, -0.020274, 0.013967, 0.003103, -9.8e-05],
    [-0.066266, -0.012744, -0.011792, -0.025631, 0.021358, 0.013887],
    [-0.087496, -0.053741, 0.011309, 0.04526, -0.016566, 0.022606],
    [-0.019682, -0.006254, 0.012557, -0.003473, 0.001975, 0.018192],
    [-0.025141, 0.030766, 0.033707, 0.013588, -0.022309, -0.026423],
]
DISTIL_COSINES = [
    [1.0, 0.772161, 0.040919, -0.053561, 0.161201],
    [0.772161, 1.0, 0.029322, -0.089982, 0.17963],
    [0.040919, 0.029322, 1.0, -0.116112, 0.112378],
    [-0.053561, -0.089982, -0.116112, 1.0, -0.010325],
    [0.161201, 0.17963, 0.112378, -0.010325, 1.0],
]


def unit(rows):
    rows = np.asarray(rows, dtype=np.float64)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def cosines(vectors):
    unit_vectors = unit(vectors)
    return unit_vectors @ unit_vectors.T


@contextlib.contextmanager
def running(model, source, metadata, directory, *, model_dir=None, dimensions=384, **options):
    """An embedder for ``model`` built from the cached files of ``source``, with ``metadata`` as the files next to them; closed on exit.

    The fetch is replaced by the real files of the cached model whose directory is the one holding ``metadata``, so the profile
    reads exactly those files and nothing is downloaded.
    """
    cached = tensorrt_model.fetch_model(source, model_dir or settings.EMBEDDING_MODEL_DIR, "EMBEDDING_MODEL")
    folder = model_files(directory, metadata)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(embedder_module, "fetch_model", lambda *_args, **_kwargs: dataclasses.replace(cached, directory=folder))
        adapter = TensorRTEmbeddingsAdapter(model=model, dimensions=dimensions, **options)
    try:
        yield adapter
    finally:
        adapter.close()


class Messages(logging.Handler):
    """The messages the embedder logs while it starts."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


@pytest.fixture(scope="module")
def e5_start(tmp_path_factory):
    """The e5 embedder as the server starts it, with what it logged while it started."""
    messages = Messages()
    logger = logging.getLogger(LOGGER)
    level = logger.level
    logger.addHandler(messages)
    logger.setLevel(logging.INFO)
    try:
        with running(E5, E5, E5_FILES, tmp_path_factory.mktemp("e5-files")) as adapter:
            yield adapter, messages.lines
    finally:
        logger.removeHandler(messages)
        logger.setLevel(level)


@pytest.fixture(scope="module")
def e5(e5_start):
    return e5_start[0]


@pytest.fixture(scope="module")
def distil(tmp_path_factory):
    with running(
        DISTIL_MIRROR, DISTIL_MIRROR, DISTIL_FILES, tmp_path_factory.mktemp("distil-files"), dimensions=768,
    ) as adapter:
        yield adapter


def old_cls_vectors(adapter, texts):
    """The vectors the embedder made before profiles existed: the engine's ``[CLS]`` state in float64, scaled to length 1."""
    encodings = adapter._tokenizer.encode_batch(texts)
    hidden = adapter._engine.infer(pad_batch(encodings, adapter._pad_id, MIN_SEQUENCE))
    cls = hidden[:, 0, :].astype(np.float64)
    return cls / np.linalg.norm(cls, axis=1, keepdims=True)


# --------------------------------------------------------------------------
# bge: today's vectors, bit for bit
# --------------------------------------------------------------------------
def test_the_bge_vectors_are_the_ones_the_code_before_profiles_made_to_the_last_bit(tensorrt_embedder):
    texts = BEFORE_PROFILES["texts"]

    assert tensorrt_embedder.embed(texts) == BEFORE_PROFILES["vectors"]
    assert [tensorrt_embedder.embed([text])[0] for text in texts] == BEFORE_PROFILES["single"]


async def test_the_two_sides_of_bge_are_the_same_vector_because_it_has_no_prefix(tensorrt_embedder):
    texts = BEFORE_PROFILES["texts"][:4]

    documents = await tensorrt_embedder.generate_embeddings(texts)
    queries = [await tensorrt_embedder.embed_query(text) for text in texts]
    stored = [await tensorrt_embedder.generate_embedding(text) for text in texts]

    assert documents == tensorrt_embedder.embed(texts)
    assert queries == stored == [tensorrt_embedder.embed([text])[0] for text in texts]


def test_the_cls_vector_is_the_old_formula_applied_to_the_engine_output(tensorrt_embedder):
    texts = BEFORE_PROFILES["texts"][:8]

    assert np.array_equal(np.array(tensorrt_embedder.embed(texts)), old_cls_vectors(tensorrt_embedder, texts))


def test_the_bge_embedder_has_the_profile_of_a_bge_model_completed_by_its_engine(tensorrt_embedder):
    profile = tensorrt_embedder.profile

    assert profile == dataclasses.replace(
        supported_models.SUPPORTED_MODELS[BGE],
        window=512,
        native_dims=384,
        input_names=tuple(tensorrt_embedder._engine.input_names),
    )
    assert sorted(profile.input_names) == sorted(DEFAULT_INPUT_NAMES)
    assert (profile.pooling, profile.normalize, profile.query_prefix, profile.document_prefix) == ("cls", True, "", "")


def test_a_text_is_cut_at_the_512_tokens_of_the_window_and_not_one_before(tensorrt_embedder):
    # one token per word, and two special tokens: 510 words fill the window
    full = tensorrt_embedder.embed(["word " * 510])[0]

    assert tensorrt_embedder.embed(["word " * 700])[0] == full
    assert tensorrt_embedder.embed(["word " * 509])[0] != full


def test_the_size_limit_members_of_the_embedder_still_count_without_the_special_tokens(tensorrt_embedder):
    assert tensorrt_embedder.text_special_tokens == 2
    assert tensorrt_embedder.count_tokens(["hello world", "word " * 700]) == [2, 700]


# --------------------------------------------------------------------------
# e5: mean pooling and two prefixes
# --------------------------------------------------------------------------
async def test_the_stored_texts_of_e5_match_the_cpu_reference_with_passage_before_them(e5):
    vectors = np.array(await e5.generate_embeddings(TEXTS))

    assert vectors[:, :6] == pytest.approx(np.array(E5_PASSAGE), abs=TOLERANCE)
    assert cosines(vectors) == pytest.approx(np.array(E5_PASSAGE_COSINES), abs=1e-4)
    assert np.linalg.norm(vectors, axis=1) == pytest.approx(1.0, abs=1e-9)
    assert [await e5.generate_embedding(TEXTS[0])] == pytest.approx(vectors[:1], abs=TOLERANCE)


async def test_the_queries_of_e5_match_the_cpu_reference_with_query_before_them(e5):
    vectors = np.array([await e5.embed_query(text) for text in TEXTS])

    assert vectors[:, :6] == pytest.approx(np.array(E5_QUERY), abs=TOLERANCE)
    assert np.linalg.norm(vectors, axis=1) == pytest.approx(1.0, abs=1e-9)


def test_a_text_embedded_with_no_prefix_matches_the_reference_without_one(e5):
    assert np.array(e5.embed(TEXTS))[:, :6] == pytest.approx(np.array(E5_RAW), abs=TOLERANCE)


async def test_the_query_and_the_document_vector_of_the_same_text_are_different_vectors(e5):
    queries = np.array([await e5.embed_query(text) for text in TEXTS])
    documents = np.array(await e5.generate_embeddings(TEXTS))

    assert np.sum(queries * documents, axis=1) == pytest.approx(np.array(E5_QUERY_TO_PASSAGE), abs=1e-4)
    assert np.all(np.sum(queries * documents, axis=1) < 0.96)


async def test_a_search_finds_the_passage_that_answers_it_with_the_prefixes_on(e5):
    passages = ["Paris is the capital of France.", "Bananas are rich in potassium.", "The Rhone flows into the Mediterranean sea."]
    stored = np.array(await e5.generate_embeddings(passages))

    questions = ["What is the capital of France?", "Which fruit has a lot of potassium?", "Where does the Rhone end?"]
    for index, question in enumerate(questions):
        asked = np.array(await e5.embed_query(question))
        assert int(np.argmax(stored @ asked)) == index


def test_the_mean_is_over_the_real_tokens_of_each_text_and_never_over_its_padding(e5):
    short, long = "short", "a much longer sentence about databases and caches and indexes " * 4
    hidden, mask = e5._encode([long, short])
    length = int(mask[1].sum())
    expected = hidden[1, :length].astype(np.float64).mean(axis=0)
    unmasked = hidden[1].astype(np.float64).mean(axis=0)

    vectors = e5.embed([long, short])

    assert vectors[1] == pytest.approx(expected / np.linalg.norm(expected), abs=1e-12)
    assert np.abs(unmasked / np.linalg.norm(unmasked) - vectors[1]).max() > 1e-3  # the padding would have changed it
    assert vectors[1] == pytest.approx(e5.embed([short])[0], abs=TOLERANCE)  # and the batch it sits in does not matter


async def test_a_text_longer_than_the_window_is_cut_after_its_prefix(e5):
    # ``passage: `` is two tokens, [CLS] and [SEP] two more: 508 words fill the window of 512
    full = await e5.generate_embeddings(["word " * 508])

    assert await e5.generate_embeddings(["word " * 700]) == full
    assert await e5.generate_embeddings(["word " * 507]) != full


async def test_an_empty_text_is_refused_whatever_the_prefix_before_it_would_make_of_it(e5):
    with pytest.raises(ValueError, match=r"^cannot embed empty text \(text 1 of 2 is empty or only whitespace\)$"):
        await e5.generate_embeddings(["fine", ""])
    with pytest.raises(ValueError, match=r"^cannot embed empty text \(text 0 of 1 is empty or only whitespace\)$"):
        await e5.embed_query("  \n")
    with pytest.raises(TypeError, match=r"^cannot embed int \(text 1 of 2 is not a string\)$"):
        await e5.generate_embeddings(["fine", 5])
    assert await e5.generate_embeddings([]) == []


@pytest.mark.parametrize("value", [np.nan, 0.0], ids=["not-a-number", "zero-vector"])
def test_a_mean_of_states_that_are_not_a_vector_is_refused_and_numpy_says_nothing(e5, monkeypatch, value):
    def hidden_state(arrays):
        batch, length = arrays["input_ids"].shape
        return np.full((batch, length, 384), value, dtype=np.float32)

    monkeypatch.setattr(e5._engine, "infer", hidden_state)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(TensorRTError) as refused:
            e5.embed(["text"])

    assert str(refused.value) == "the TensorRT embedder produced non-finite embeddings"


def test_the_size_limit_members_of_the_embedder_count_the_text_and_not_the_prefix(e5):
    assert e5.text_special_tokens == 2
    assert e5.count_tokens(["hello", "passage: hello"]) == [1, 3]


def test_the_e5_profile_is_read_from_the_files_with_the_prefixes_from_the_table_and_the_rest_from_the_engine(e5):
    assert e5.profile == dataclasses.replace(
        supported_models.SUPPORTED_MODELS[E5],
        window=512,
        native_dims=384,
        input_names=tuple(e5._engine.input_names),
    )
    assert (e5.profile.pooling, e5.profile.query_prefix, e5.profile.document_prefix) == ("mean", "query: ", "passage: ")


def test_the_start_logs_one_line_with_the_whole_profile_and_where_each_field_came_from(e5_start):
    adapter, lines = e5_start
    inputs = ", ".join(adapter.profile.input_names)

    assert [line for line in lines if line.startswith("embedder profile of ")] == [(
        f"embedder profile of {E5}: pooling mean, normalised, query prefix 'query: ', document prefix 'passage: ', "
        f"inputs {inputs}, window 512 tokens, native width 384, cut to none "
        "(pooling from 1_Pooling/config.json; normalize from modules.json; query prefix from supported-models table; "
        "document prefix from supported-models table; window from config.json; external data from the model files; "
        "inputs from the engine; native width from the engine); vectors of 384"
    )]
    assert any(line.startswith("TensorRT ") and " embedder ready in " in line for line in lines)  # beside the engine report


# ---- the settings ----
async def test_the_settings_take_the_pooling_and_the_prefixes_over_the_files_and_the_table(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_POOLING", "cls")
    monkeypatch.setattr(settings, "EMBEDDING_QUERY_PREFIX", "Q> ")
    monkeypatch.setattr(settings, "EMBEDDING_DOCUMENT_PREFIX", "D> ")

    with running(E5, E5, E5_FILES, tmp_path / "files") as adapter:
        assert (adapter.profile.pooling, adapter.profile.query_prefix, adapter.profile.document_prefix) == ("cls", "Q> ", "D> ")
        assert await adapter.embed_query("hello") == adapter.embed(["Q> hello"])[0]
        assert await adapter.generate_embeddings(["hello", "world"]) == adapter.embed(["D> hello", "D> world"])
        assert np.array_equal(np.array(adapter.embed(["D> hello"])), old_cls_vectors(adapter, ["D> hello"]))


# ---- what is refused ----
def test_a_model_that_nothing_describes_is_refused_before_any_engine_is_built(tmp_path, monkeypatch):
    def no_engine(**_kwargs):
        raise AssertionError("a model that is refused must not get an engine")

    monkeypatch.setattr(embedder_module, "open_engine", no_engine)
    held = process_gpu_bytes()

    with pytest.raises(TensorRTStartupError) as refused, running("owner/unknown", E5, {}, tmp_path / "bare"):
        pytest.fail("the embedder must not start")

    assert refused.value.cause == "model-unsupported"
    assert str(refused.value).startswith(
        f"the files of owner/unknown in {tmp_path / 'bare'} do not say its pooling, normalize, window, and it is not in the table",
    )
    assert process_gpu_bytes() == pytest.approx(held, abs=64 * 1024**2)


def test_a_reranker_named_as_the_embedding_model_is_refused_before_any_engine_is_built(tmp_path, monkeypatch):
    def no_engine(**_kwargs):
        raise AssertionError("a model that is refused must not get an engine")

    monkeypatch.setattr(embedder_module, "open_engine", no_engine)
    reranker = "Xenova/ms-marco-MiniLM-L-12-v2"

    with pytest.raises(TensorRTStartupError) as refused, running(
        reranker, reranker, BGE_FILES, tmp_path / "files", model_dir=settings.RERANKING_MODEL_DIR,
    ):
        pytest.fail("the embedder must not start")

    assert refused.value.cause == "model-unsupported"
    assert str(refused.value) == (
        f"{reranker} is a reranker in the table of supported models, not an embedder; "
        "name it in RERANKING_MODEL, or choose an embedding model for EMBEDDING_MODEL"
    )


def test_last_token_pooling_in_the_files_is_refused_even_for_a_model_of_the_table(tmp_path):
    decoder = {**E5_FILES, "1_Pooling/config.json": {"pooling_mode_cls_token": False, "pooling_mode_lasttoken": True}}

    with pytest.raises(TensorRTStartupError) as refused, running(E5, E5, decoder, tmp_path / "decoder"):
        pytest.fail("the embedder must not start")

    assert refused.value.cause == "model-unsupported"
    assert str(refused.value).startswith("the model asks for last-token pooling (a decoder model), which the embedder does not run")


def test_a_model_that_is_already_pooled_is_refused_and_its_engine_released(tmp_path, monkeypatch):
    """The default reranker's graph answers one number per text, not a hidden state per token: it cannot be pooled.

    The table lists it as a reranker, which would refuse it earlier; with no line, only its own files describe it.
    """
    held = process_gpu_bytes()
    reranker = "Xenova/ms-marco-MiniLM-L-12-v2"
    monkeypatch.delitem(supported_models.SUPPORTED_MODELS, reranker)

    with pytest.raises(TensorRTStartupError) as refused, running(
        reranker, reranker, BGE_FILES, tmp_path / "files", model_dir=settings.RERANKING_MODEL_DIR, cache_dir=str(tmp_path / "engines"),
    ):
        pytest.fail("the embedder must not start")

    assert refused.value.cause == "model-unsupported"
    assert str(refused.value) == (
        f"{reranker} outputs 2 dimensions, and the embedder pools a hidden state of three (batch, tokens, width); "
        "a model that is pooled already is no use"
    )
    assert process_gpu_bytes() == pytest.approx(held, abs=256 * 1024**2)  # the refused engine is not kept


@pytest.mark.parametrize("names", [("input_ids", "position_ids"), ("attention_mask",), (), ("input_ids", "attention_mask", "images")])
def test_an_engine_with_inputs_the_embedder_does_not_feed_is_refused_with_all_of_them(tensorrt_embedder, monkeypatch, names):
    monkeypatch.setattr(tensorrt_embedder, "_input_names", names)

    with pytest.raises(TensorRTStartupError) as refused:
        tensorrt_embedder._check_inputs()

    assert refused.value.cause == "model-unsupported"
    assert str(refused.value) == (
        f"{BGE} takes the inputs {', '.join(names) or 'none'}, and the embedder feeds "
        "input_ids, attention_mask, token_type_ids (token_type_ids only if the model has it)"
    )


@pytest.mark.parametrize("names", [("input_ids",), ("input_ids", "attention_mask"), ("token_type_ids", "input_ids"), DEFAULT_INPUT_NAMES])
def test_an_engine_that_takes_input_ids_and_any_of_the_other_two_is_accepted(tensorrt_embedder, monkeypatch, names):
    monkeypatch.setattr(tensorrt_embedder, "_input_names", names)

    assert tensorrt_embedder._check_inputs() is None


# ---- a model whose graph has no token_type_ids ----
def test_the_inputs_of_a_distilbert_model_are_the_ones_its_engine_takes(distil):
    assert sorted(distil.profile.input_names) == ["attention_mask", "input_ids"]
    assert distil.profile == ModelProfile(
        repository=DISTIL_MIRROR, pooling="mean", normalize=True, window=512, native_dims=768,
        input_names=tuple(distil._engine.input_names),
    )


async def test_a_model_with_no_token_type_ids_and_files_of_its_own_gives_the_cpu_reference_vectors(distil):
    vectors = np.array(await distil.generate_embeddings(TEXTS))

    assert vectors.shape == (5, 768)
    assert vectors[:, :6] == pytest.approx(np.array(DISTIL_VECTORS), abs=TOLERANCE)
    assert cosines(vectors) == pytest.approx(np.array(DISTIL_COSINES), abs=1e-4)
    assert await distil.embed_query(TEXTS[0]) == await distil.generate_embedding(TEXTS[0])  # it names no prefix at all


def test_the_special_tokens_and_the_pad_token_of_the_distilbert_tokenizer_are_the_embedders(distil):
    assert distil.text_special_tokens == 2
    assert distil.count_tokens(["hello world"]) == [2]


# --------------------------------------------------------------------------
# Matryoshka: a narrower vector
# --------------------------------------------------------------------------
def listed(monkeypatch, **fields):
    """The table line of the e5 mirror with ``fields`` changed, as a model whose card allows a narrower vector would have it."""
    line = dataclasses.replace(supported_models.SUPPORTED_MODELS[E5], **fields)
    monkeypatch.setitem(supported_models.SUPPORTED_MODELS, E5, line)
    return line


@pytest.mark.parametrize(("width", "layer_norm"), sorted(E5_CUT))
async def test_a_vector_is_cut_to_a_listed_width_after_the_layer_norm_if_the_model_asks_for_one(tmp_path, monkeypatch, width, layer_norm):
    listed(monkeypatch, matryoshka_dims=(128, 256, 384), truncation_layer_norm=layer_norm)

    with running(E5, E5, E5_FILES, tmp_path / "files", dimensions=width) as adapter:
        vectors = np.array(await adapter.generate_embeddings(TEXTS))

        assert adapter.dimensions == width
        assert adapter.profile.native_dims == 384
        assert vectors.shape == (5, width)
        assert vectors[:, :6] == pytest.approx(np.array(E5_CUT[width, layer_norm]), abs=TOLERANCE)
        assert np.linalg.norm(vectors, axis=1) == pytest.approx(1.0, abs=1e-9)  # scaled to length 1 again
        assert np.array_equal(np.array(adapter.embed([f"passage: {text}" for text in TEXTS])), vectors)


async def test_a_model_that_can_be_cut_gives_its_whole_vector_when_the_width_is_its_own(tmp_path, monkeypatch):
    listed(monkeypatch, matryoshka_dims=(128, 256, 384), truncation_layer_norm=True)

    with running(E5, E5, E5_FILES, tmp_path / "files", dimensions=384) as adapter:
        vectors = np.array(await adapter.generate_embeddings(TEXTS))

    assert vectors[:, :6] == pytest.approx(np.array(E5_PASSAGE), abs=TOLERANCE)  # no layer norm when nothing is cut


async def test_a_cut_vector_is_scaled_to_length_one_even_when_the_pipeline_of_the_model_has_no_normalisation(tmp_path, monkeypatch):
    listed(monkeypatch, matryoshka_dims=(128, 256, 384), truncation_layer_norm=True)
    files = {**E5_FILES, "modules.json": PIPELINE_WITHOUT_NORMALIZE}

    with running(E5, E5, files, tmp_path / "files", dimensions=256) as adapter:
        vectors = np.array(await adapter.generate_embeddings(TEXTS))

        assert adapter.profile.normalize is False
        assert vectors[:, :6] == pytest.approx(np.array(E5_CUT[256, True]), abs=TOLERANCE)
        assert np.linalg.norm(vectors, axis=1) == pytest.approx(1.0, abs=1e-9)


async def test_a_model_whose_pipeline_has_no_normalisation_gives_its_pooled_vector_as_it_is(tmp_path):
    files = {**E5_FILES, "modules.json": PIPELINE_WITHOUT_NORMALIZE}

    with running(E5, E5, files, tmp_path / "files") as adapter:
        texts = [f"passage: {text}" for text in TEXTS]
        vectors = np.array(await adapter.generate_embeddings(TEXTS))

        assert adapter.profile.normalize is False
        assert np.array_equal(vectors, adapter._pool(*adapter._encode(texts)))  # the mean of the token vectors, nothing more
        assert np.all(np.abs(np.linalg.norm(vectors, axis=1) - 1.0) > 0.05)
        assert unit(vectors)[:, :6] == pytest.approx(np.array(E5_PASSAGE), abs=TOLERANCE)  # the same direction as before


async def test_a_mean_pooled_vector_is_the_mean_of_the_token_states_of_its_own_text_whatever_the_padding_of_its_batch(tmp_path):
    """Without the scaling to length 1 only the mean itself is left: a sum, or a mean over the whole batch, would show."""
    files = {**E5_FILES, "modules.json": PIPELINE_WITHOUT_NORMALIZE}

    with running(E5, E5, files, tmp_path / "files") as adapter:
        texts = [f"passage: {text}" for text in TEXTS]
        vectors = np.array(await adapter.generate_embeddings(TEXTS))  # one batch of texts of different lengths, so padded
        alone = np.array([adapter._encode([text])[0][0].astype(np.float64).mean(axis=0) for text in texts])

        assert adapter.profile.normalize is False
        assert vectors.shape == alone.shape == (5, 384)
        assert vectors == pytest.approx(alone, rel=1e-4, abs=1e-4)
        assert vectors[0] != pytest.approx(vectors[1], abs=1e-3)  # the texts differ, so a mean of the whole batch would not


def test_a_width_that_the_model_cannot_be_cut_to_is_refused_naming_the_ones_it_can_and_the_engine_released(tmp_path, monkeypatch):
    listed(monkeypatch, matryoshka_dims=(128, 256, 384))
    held = process_gpu_bytes()

    with pytest.raises(TensorRTStartupError) as refused, running(E5, E5, E5_FILES, tmp_path / "files", dimensions=300):
        pytest.fail("the embedder must not start")

    assert refused.value.cause == "dimensions"
    assert str(refused.value) == (
        f"{E5} produces 384-dimensional embeddings and can be cut to 128, 256 only, but EMBEDDING_DIMENSIONS is 300. "
        "Set EMBEDDING_DIMENSIONS to 384 or one of those; memories already stored need `--re-embed` after a change "
        "(see docs/embedding_migration.md)."
    )
    assert process_gpu_bytes() == pytest.approx(held, abs=256 * 1024**2)


@pytest.mark.parametrize(("width", "cuts"), [(256, ()), (512, (128, 256, 384))], ids=["not listed", "wider than the model"])
def test_a_model_with_no_widths_listed_gives_only_its_own_and_a_wider_one_is_never_possible(tmp_path, monkeypatch, width, cuts):
    listed(monkeypatch, matryoshka_dims=cuts)  # a list of narrower widths does not make a wider vector

    with pytest.raises(TensorRTStartupError) as refused, running(E5, E5, E5_FILES, tmp_path / "files", dimensions=width):
        pytest.fail("the embedder must not start")

    assert refused.value.cause == "dimensions"
    assert str(refused.value) == (
        f"{E5} produces 384-dimensional embeddings but EMBEDDING_DIMENSIONS is {width}. Set EMBEDDING_DIMENSIONS=384, "
        f"or choose a model that produces {width}; memories already stored need `--re-embed` after a change "
        "(see docs/embedding_migration.md)."
    )


# --------------------------------------------------------------------------
# The window and the engine built for it
# --------------------------------------------------------------------------
async def test_the_cap_makes_the_window_smaller_and_the_engine_is_built_for_it(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "MODEL_WINDOW_CAP", 256)
    profiles = []
    real_open = embedder_module.open_engine

    def spy(**kwargs):
        profiles.append(kwargs["profile"])
        return real_open(**kwargs)

    monkeypatch.setattr(embedder_module, "open_engine", spy)

    with running(E5, E5, E5_FILES, tmp_path / "files", cache_dir=str(tmp_path / "engines")) as adapter:
        assert adapter.profile.window == 256
        assert profiles == [OptimizationProfile((1, 2), (8, 128), (8, 256))]
        assert profiles[0] != engine_profile(8, typical=TYPICAL_SHAPE)  # not the engine of a window of 512
        # [CLS] and [SEP] and 254 words fill 256 tokens: a longer text is read as far as that
        assert adapter.embed(["word " * 700]) == adapter.embed(["word " * 254])
        assert adapter.embed(["word " * 253]) != adapter.embed(["word " * 254])
