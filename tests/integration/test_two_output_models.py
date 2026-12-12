# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Models whose ONNX graph has more than one output, on the real GPU: the embedder reads the hidden state of each token and
leaves the rest.

``snowflake-arctic-embed-m-v1.5`` and ``bge-m3`` put out ``token_embeddings`` and ``sentence_embedding``. TensorRT refuses to
run an engine one of whose outputs has no address, so every output gets a buffer and the embedder asks for the one it pools
itself. A toy graph (``tests/toy_embedder_support.py``) puts the outputs in the order, and with the names, that a test needs;
the two real models are held to a CPU fp32 reference of the same ONNX files (ONNX Runtime on the CPU, the same tokenizer, the
``[CLS]`` state in float64, scaled to length 1), so the tolerances are small but not bit-exact.
"""
import logging

import numpy as np
import pytest
from tokenizers import Tokenizer

from app.config.settings import settings
from app.exceptions import TensorRTError, TensorRTStartupError
from app.repositories.embeddings import tensorrt_embedder as embedder_module
from app.repositories.embeddings import tensorrt_model
from app.repositories.embeddings.tensorrt_embedder import TensorRTEmbeddingsAdapter
from app.repositories.embeddings.tensorrt_runtime import process_gpu_bytes
from tests.profile_files import E5_FILES, model_files
from tests.toy_embedder_support import OFFSET, WEIGHTS, WIDTH, place_toy_embedder

pytestmark = pytest.mark.gpu

ARCTIC = "Snowflake/snowflake-arctic-embed-m-v1.5"
BGE_M3 = "BAAI/bge-m3"
TOY = "owner/toy-embedder"
TOLERANCE = 1e-5
INSTRUCTION = "Represent this sentence for searching relevant passages: "
TEXTS = [
    "The cat sat on the mat.",
    "A kitten rests on a rug.",
    "Quarterly revenue grew 12 percent.",
    "Use uv tool install for pinned global CLI tooling",
    "x",
]
# The first six components of the vector of each text, and the cosine of each to every other (CPU fp32 reference)
ARCTIC_VECTORS = [
    [-0.013837, -0.057414, 0.080187, 0.039792, 0.089898, 0.006469],
    [-0.00127, -0.06178, 0.091038, -0.007806, 0.138429, 0.041797],
    [0.028241, 0.027753, 0.123472, 0.01919, 0.061099, 0.089544],
    [0.053976, 0.009698, 0.097283, 0.025796, 0.096135, -0.016554],
    [0.042216, 0.019103, 0.098584, 0.004217, 0.125625, 0.047769],
]
ARCTIC_COSINES = [
    [1.0, 0.795693, 0.622437, 0.516442, 0.667397],
    [0.795693, 1.0, 0.590563, 0.497618, 0.671901],
    [0.622437, 0.590563, 1.0, 0.54336, 0.777861],
    [0.516442, 0.497618, 0.54336, 1.0, 0.672948],
    [0.667397, 0.671901, 0.777861, 0.672948, 1.0],
]
BGE_M3_VECTORS = [
    [-0.011208, 0.025607, -0.08434, -0.002314, -0.003422, -0.017678],
    [-0.027598, 0.028317, -0.050955, -0.008698, -0.039062, -0.024518],
    [-0.016494, 0.002338, -0.045949, 0.011657, -0.044214, -0.010729],
    [-0.066106, 0.002854, -0.063905, 0.038127, -0.013528, 0.008105],
    [-0.020596, 0.020171, -0.046224, -0.014342, -0.031768, 0.013124],
]
BGE_M3_COSINES = [
    [1.0, 0.681027, 0.350059, 0.277262, 0.351275],
    [0.681027, 1.0, 0.343662, 0.262815, 0.335596],
    [0.350059, 0.343662, 1.0, 0.303088, 0.396702],
    [0.277262, 0.262815, 0.303088, 1.0, 0.36682],
    [0.351275, 0.335596, 0.396702, 0.36682, 1.0],
]


def cosines(vectors):
    unit = np.asarray(vectors, dtype=np.float64)
    unit = unit / np.linalg.norm(unit, axis=1, keepdims=True)
    return unit @ unit.T


@pytest.fixture(scope="module")
def tokenizer_file():
    """The tokenizer of the cached bge-small, which the toy graph is given as its own."""
    return tensorrt_model.fetch_model(settings.EMBEDDING_MODEL, settings.EMBEDDING_MODEL_DIR, "EMBEDDING_MODEL").tokenizer


def toy_vectors(tokenizer_file, texts, sign=1.0):
    """What the toy graph's hidden states give after the mean over a text's tokens and the scaling to length 1."""
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    rows = []
    for text in texts:
        ids = np.array(tokenizer.encode(text).ids, dtype=np.float64)[:, np.newaxis]
        mean = (sign * (ids * np.array(WEIGHTS) + np.array(OFFSET))).mean(axis=0)
        rows.append(mean / np.linalg.norm(mean))
    return np.array(rows)


def start_toy(tmp_path, tokenizer_file, outputs, **options):
    """An embedder for the toy graph with ``outputs``, in a model directory of its own."""
    models = tmp_path / "models"
    model_files(place_toy_embedder(models, TOY, outputs, tokenizer_file), E5_FILES)
    return TensorRTEmbeddingsAdapter(
        model=TOY, dimensions=WIDTH, model_dir=str(models), cache_dir=str(tmp_path / "engines"), **options,
    )


# --------------------------------------------------------------------------
# A toy graph: the output that is read, and the ones that are not
# --------------------------------------------------------------------------
def test_the_token_output_is_read_by_name_even_when_a_pooled_one_comes_first(tmp_path, tokenizer_file):
    adapter = start_toy(tmp_path, tokenizer_file, (("sentence_embedding", "pooled"), ("token_embeddings", "tokens")))
    try:
        vectors = np.array(adapter.embed(TEXTS))

        assert adapter._engine.output_names == ["sentence_embedding", "token_embeddings"]  # the pooled one is the engine's first
        assert vectors == pytest.approx(toy_vectors(tokenizer_file, TEXTS), abs=1e-6)
        assert np.linalg.norm(vectors, axis=1) == pytest.approx(1.0, abs=1e-9)
        assert adapter.profile.native_dims == WIDTH
    finally:
        adapter.close()


def test_last_hidden_state_is_read_before_token_embeddings_when_a_model_has_both(tmp_path, tokenizer_file):
    adapter = start_toy(tmp_path, tokenizer_file, (("token_embeddings", "tokens"), ("last_hidden_state", "negated")))
    try:
        assert np.array(adapter.embed(TEXTS)) == pytest.approx(toy_vectors(tokenizer_file, TEXTS, sign=-1.0), abs=1e-6)
    finally:
        adapter.close()


def test_last_hidden_state_is_read_when_it_comes_first_in_the_engine_too(tmp_path, tokenizer_file):
    adapter = start_toy(tmp_path, tokenizer_file, (("last_hidden_state", "negated"), ("token_embeddings", "tokens")))
    try:
        assert np.array(adapter.embed(TEXTS[:2])) == pytest.approx(toy_vectors(tokenizer_file, TEXTS[:2], sign=-1.0), abs=1e-6)
    finally:
        adapter.close()


def test_a_model_with_one_output_is_read_whatever_the_output_is_called(tmp_path, tokenizer_file):
    adapter = start_toy(tmp_path, tokenizer_file, (("hidden", "tokens"),))
    try:
        assert adapter._engine.output_names == ["hidden"]
        assert np.array(adapter.embed(TEXTS)) == pytest.approx(toy_vectors(tokenizer_file, TEXTS), abs=1e-6)
    finally:
        adapter.close()


def test_a_model_with_several_outputs_and_none_of_the_names_is_refused_listing_them_and_releases_its_engine(
    tmp_path, tokenizer_file,
):
    held = process_gpu_bytes()

    with pytest.raises(TensorRTStartupError) as refused:
        start_toy(tmp_path, tokenizer_file, (("hidden", "tokens"), ("pooled", "pooled")))

    assert refused.value.cause == "model-unsupported"
    assert str(refused.value) == (
        f"{TOY} has the outputs hidden, pooled, and the embedder reads the hidden state of each token from the one "
        "called last_hidden_state or token_embeddings"
    )
    assert process_gpu_bytes() == pytest.approx(held, abs=256 * 1024**2)  # the refused engine is not kept


def test_every_output_of_the_engine_is_computed_and_the_one_asked_for_is_returned(tmp_path, tokenizer_file):
    adapter = start_toy(tmp_path, tokenizer_file, (("sentence_embedding", "pooled"), ("token_embeddings", "tokens")))
    engine = adapter._engine
    tokens = Tokenizer.from_file(str(tokenizer_file)).encode("The cat sat on the mat.")
    arrays = {
        "input_ids": np.array([tokens.ids], dtype=np.int64),
        "attention_mask": np.array([tokens.attention_mask], dtype=np.int64),
    }
    try:
        engine.use_output("token_embeddings")
        hidden = engine.infer(arrays)
        engine.use_output("sentence_embedding")
        pooled = engine.infer(arrays)

        assert hidden.shape == (1, len(tokens.ids), WIDTH)
        assert pooled.shape == (1, WIDTH)
        assert pooled == pytest.approx(hidden.sum(axis=1), rel=1e-5)
        with pytest.raises(TensorRTError) as refused:
            engine.use_output("missing")
        assert str(refused.value) == "the model has no output 'missing'; its outputs are sentence_embedding, token_embeddings"
        assert engine.infer(arrays).shape == (1, WIDTH)  # the refused name changed nothing
    finally:
        adapter.close()


def test_a_model_with_one_output_has_one_buffer_for_it_and_the_first_output_is_the_default(tmp_path, tokenizer_file):
    adapter = start_toy(tmp_path, tokenizer_file, (("hidden", "tokens"),))
    try:
        with adapter._engine._borrowed() as slot:
            assert (slot.outputs, slot.output) == (["hidden"], "hidden")
            assert list(slot.buffers) == ["input_ids", "attention_mask", "hidden"]
    finally:
        adapter.close()


def test_a_model_with_two_outputs_has_a_buffer_for_each(tmp_path, tokenizer_file):
    adapter = start_toy(tmp_path, tokenizer_file, (("token_embeddings", "tokens"), ("sentence_embedding", "pooled")))
    try:
        with adapter._engine._borrowed() as slot:
            assert (slot.outputs, slot.output) == (["token_embeddings", "sentence_embedding"], "token_embeddings")
            assert list(slot.buffers) == ["input_ids", "attention_mask", "token_embeddings", "sentence_embedding"]
    finally:
        adapter.close()


# --------------------------------------------------------------------------
# arctic-embed-m-v1.5 and bge-m3
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def arctic():
    adapter = TensorRTEmbeddingsAdapter(model=ARCTIC, dimensions=768)
    yield adapter
    adapter.close()


class Messages(logging.Handler):
    """The messages the embedder logs while it starts."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


@pytest.fixture(scope="module")
def bge_m3_start():
    """bge-m3 as the server starts it, with what it logged while it started."""
    messages = Messages()
    logger = embedder_module.logger
    level = logger.level
    logger.addHandler(messages)
    logger.setLevel(logging.INFO)
    try:
        adapter = TensorRTEmbeddingsAdapter(model=BGE_M3, dimensions=1024)
    finally:
        logger.removeHandler(messages)
        logger.setLevel(level)
    yield adapter, messages.lines
    adapter.close()


@pytest.fixture(scope="module")
def bge_m3(bge_m3_start):
    return bge_m3_start[0]


@pytest.mark.parametrize(("fixture", "vectors", "cos"), [
    ("arctic", ARCTIC_VECTORS, ARCTIC_COSINES), ("bge_m3", BGE_M3_VECTORS, BGE_M3_COSINES),
])
def test_a_model_with_a_pooled_output_beside_its_tokens_gives_the_cpu_reference_vectors(request, fixture, vectors, cos):
    adapter = request.getfixturevalue(fixture)

    result = np.array(adapter.embed(TEXTS))

    assert adapter._engine.output_names == ["token_embeddings", "sentence_embedding"]
    assert result[:, :6] == pytest.approx(np.array(vectors), abs=TOLERANCE)
    assert cosines(result) == pytest.approx(np.array(cos), abs=1e-4)
    assert np.linalg.norm(result, axis=1) == pytest.approx(1.0, abs=1e-9)


async def test_arctic_writes_its_instruction_before_a_query_and_nothing_before_a_document(arctic):
    query = np.array(await arctic.embed_query("cats"))
    document = np.array(await arctic.generate_embedding("cats"))

    assert arctic.profile.query_prefix == INSTRUCTION
    assert arctic.profile.document_prefix == ""
    assert document.tolist() == arctic.embed(["cats"])[0]
    assert query.tolist() == arctic.embed([f"{INSTRUCTION}cats"])[0]
    assert float(query @ document) < 0.95


def test_the_profile_of_arctic_says_what_the_table_and_the_engine_say(arctic):
    profile = arctic.profile

    assert (profile.pooling, profile.normalize, profile.window, profile.native_dims) == ("cls", True, 512, 768)
    assert (profile.matryoshka_dims, profile.external_data) == ((768, 256), False)
    assert profile.input_names == ("input_ids", "attention_mask")


def test_the_profile_of_bge_m3_says_that_its_weights_are_in_a_second_file_and_that_the_cap_cut_its_window(bge_m3_start):
    adapter, lines = bge_m3_start
    profile = adapter.profile

    assert (profile.pooling, profile.normalize, profile.native_dims) == ("cls", True, 1024)
    assert profile.external_data is True
    assert profile.window == min(8192, settings.MODEL_WINDOW_CAP)
    assert profile.input_names == ("input_ids", "attention_mask")
    assert any("external data from the model files" in line for line in lines if line.startswith("embedder profile of "))
