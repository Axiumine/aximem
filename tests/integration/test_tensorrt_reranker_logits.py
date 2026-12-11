# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Which logit of the model is the score of a pair: the layout of the output that the reranker reads at start.

A cross-encoder with one logit a pair (the two models the server ships and tests with) gives its score in it. One
with two, not relevant and relevant, gives it in the second: the first would rank the pairs the wrong way round,
silently. The reranker reads the shape of what its engine outputs for one pair when it starts, scores with the
column that shape names, and refuses a model whose output is neither (or one that ``SUPPORTED_MODELS`` declares
otherwise). The engines here are real TensorRT engines on the real GPU: the two shipped models, and small ONNX
models written for the test (see ``tests/reranker_logits_support.py``) whose output has the layout asked for.
"""
import logging

import numpy as np
import pytest
from tokenizers import Tokenizer

from app.config.settings import settings
from app.exceptions import TensorRTStartupError
from app.repositories.embeddings import tensorrt_reranker as reranker_module
from app.repositories.embeddings.model_profile import ModelProfile
from app.repositories.embeddings.supported_models import SUPPORTED_MODELS
from app.repositories.embeddings.tensorrt_model import fetch_model
from app.repositories.embeddings.tensorrt_reranker import (
    LOGIT_LAYOUTS,
    SCORE_COLUMNS,
    TensorRTRerankAdapter,
    logits_layout,
)
from app.repositories.embeddings.tensorrt_runtime import process_gpu_bytes
from tests.reranker_logits_support import LAYOUTS, place_toy_model

DEFAULT_MODEL = "Xenova/ms-marco-MiniLM-L-12-v2"
XLMR_MODEL = "BAAI/bge-reranker-base"
MAX_BATCH = 4
TOLERANCE = 1e-4

QUERY = "which animal is black and white?"
IRRELEVANT = "Paris is the capital of France."
RELEVANT = "The panda eats bamboo."
TWICE = "A panda is a bear, and a panda lives in China."
DOCUMENTS = [IRRELEVANT, RELEVANT, TWICE]
SCORES = [-4.0, 4.0, 12.0]  # the toy models: -4 with no hit of the word, 4 with one, 12 with two

# The scores of both shipped models before the layout was read (the first column of the output, as it always was)
PANDA = "what is panda?"
PAIRS = [
    ("how many people live in berlin",
     "Berlin had a population of 3,520,031 registered inhabitants in an area of 891.82 square kilometres."),
    ("how many people live in berlin", "Berlin is well known for its museums and its nightlife."),
    ("what is the capital of france", "Paris is the capital and most populous city of France."),
    ("what is the capital of france", "The Rhone flows from Switzerland through France to the Mediterranean."),
    ("python list comprehension", "Pythons are large non-venomous snakes found in Africa and Asia."),
    (PANDA, ("The giant panda (Ailuropoda melanoleuca), sometimes called a panda bear or simply panda, "
             "is a bear species endemic to China.")),
    (PANDA, "hi"),
]
PANDA_DOCUMENTS = [document for _, document in PAIRS]
DEFAULT_PAIR_SCORES = [9.259374618530273, -2.8715054988861084, 8.325237274169922, -9.5446138381958,
                       -4.5926513671875, 8.093721389770508, -10.677909851074219]
DEFAULT_BATCH_SCORES = [-11.168808937072754, -11.221091270446777, -11.125306129455566, -11.20427417755127,
                        -9.630698204040527, 8.093721389770508, -10.677909851074219]
XLMR_PAIR_SCORES = [6.819079399108887, -6.293228626251221, 8.377321243286133, -2.806967258453369,
                    -5.035042762756348, 6.182112216949463, -8.154386520385742]
XLMR_BATCH_SCORES = [-10.192898750305176, -10.196462631225586, -10.185792922973633, -10.192981719970703,
                     -6.058620452880859, 6.182112216949463, -8.154386520385742]


# --------------------------------------------------------------------------
# The two shipped models have one logit: their scores are what they were
# --------------------------------------------------------------------------
@pytest.mark.gpu  # the engine comes from a fixture named at run time, which the marking by fixture does not see
@pytest.mark.parametrize(
    ("reranker", "pair_scores", "batch_scores"),
    [("tensorrt_reranker", DEFAULT_PAIR_SCORES, DEFAULT_BATCH_SCORES),
     ("xlmr_reranker", XLMR_PAIR_SCORES, XLMR_BATCH_SCORES)],
    ids=["default", "xlmr"],
)
def test_the_models_with_one_logit_give_the_scores_they_always_gave(
    request, reranker, pair_scores, batch_scores,
):
    adapter = request.getfixturevalue(reranker)

    single = [adapter.score(query, [document])[0] for query, document in PAIRS]
    batched = adapter.score(PANDA, PANDA_DOCUMENTS)

    assert adapter.logits == "single"
    assert single == pytest.approx(pair_scores, abs=TOLERANCE)
    assert batched == pytest.approx(batch_scores, abs=TOLERANCE)


@pytest.mark.gpu
@pytest.mark.parametrize("reranker", ["tensorrt_reranker", "xlmr_reranker"], ids=["default", "xlmr"])
def test_the_engine_of_a_shipped_model_gives_one_logit_a_pair_and_the_score_is_that_logit(request, reranker):
    adapter = request.getfixturevalue(reranker)
    encodings = adapter._encode([(QUERY, document) for document in DOCUMENTS])

    raw = adapter._run(encodings)

    assert raw.shape == (3, 1)
    assert adapter.score(QUERY, DOCUMENTS) == pytest.approx(raw[:, 0].tolist(), abs=1e-6)


def test_a_one_logit_model_is_not_announced_at_start(tensorrt_reranker, monkeypatch, caplog):
    monkeypatch.setattr(reranker_module.logger, "disabled", False)
    caplog.set_level(logging.INFO, logger=reranker_module.logger.name)

    adapter = TensorRTRerankAdapter()
    try:
        assert adapter.logits == "single"
    finally:
        adapter.close()

    assert [record.getMessage() for record in caplog.records if "logits" in record.getMessage()] == []


# --------------------------------------------------------------------------
# The layout from the shape of the output of one pair
# --------------------------------------------------------------------------
def test_the_layouts_the_reranker_reads_are_the_ones_a_profile_can_declare():
    assert LOGIT_LAYOUTS == {(): "single", (1,): "single", (2,): "pair"}
    assert SCORE_COLUMNS == {"single": 0, "pair": 1}
    assert set(LOGIT_LAYOUTS.values()) == set(SCORE_COLUMNS)


@pytest.mark.parametrize(("shape", "layout"), [((1,), "single"), ((1, 1), "single"), ((1, 2), "pair")])
def test_an_output_of_one_or_two_logits_a_pair_has_a_layout(shape, layout):
    assert logits_layout("any/model", shape) == layout


@pytest.mark.parametrize("shape", [(1, 0), (1, 3), (1, 4), (1, 1, 1), (1, 2, 1), (1, 9), (1, 1, 2)])
def test_any_other_output_is_refused_naming_its_shape(shape):
    with pytest.raises(TensorRTStartupError) as refused:
        logits_layout("any/model", shape)

    assert refused.value.cause == "model-unavailable"
    assert str(refused.value) == (
        f"RERANKING_MODEL='any/model' gives an output of shape {shape} for one pair. A reranker reads one "
        "score (shape (1, 1)) or two logits, not relevant and relevant (shape (1, 2)); this model is not a "
        "cross-encoder with a classification head."
    )


@pytest.mark.parametrize(("declared", "shape", "actual"), [("pair", (1, 1), "single"), ("single", (1, 2), "pair")])
def test_a_layout_the_table_declares_otherwise_is_refused_with_both_named(monkeypatch, declared, shape, actual):
    monkeypatch.setitem(SUPPORTED_MODELS, "any/model", ModelProfile(repository="any/model", logits=declared))

    with pytest.raises(TensorRTStartupError) as refused:
        logits_layout("any/model", shape)

    assert refused.value.cause == "model-unavailable"
    assert str(refused.value) == (
        f"RERANKING_MODEL='any/model' is declared with the '{declared}' logits layout, but its engine gives an "
        f"output of shape {shape} for one pair, which is the '{actual}' layout. Correct the entry of the model in "
        "supported_models.py, or choose another model."
    )


@pytest.mark.parametrize(("declared", "shape"), [("single", (1, 1)), ("single", (1,)), ("pair", (1, 2))])
def test_a_layout_the_table_declares_and_the_engine_gives_is_accepted(monkeypatch, declared, shape):
    monkeypatch.setitem(SUPPORTED_MODELS, "any/model", ModelProfile(repository="any/model", logits=declared))

    assert logits_layout("any/model", shape) == declared


def test_a_model_the_table_does_not_list_is_read_from_its_engine_alone(monkeypatch):
    monkeypatch.delitem(SUPPORTED_MODELS, "any/model", raising=False)

    assert logits_layout("any/model", (1, 2)) == "pair"  # the default profile says "single": it is not asked


# --------------------------------------------------------------------------
# Small real models of each layout
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def default_tokenizer(tensorrt_reranker):
    """The tokenizer file of the default reranker (WordPiece, lower case) and the id of the word the toys look for."""
    tokenizer = fetch_model(DEFAULT_MODEL, settings.RERANKING_MODEL_DIR, "RERANKING_MODEL").tokenizer
    return tokenizer, Tokenizer.from_file(str(tokenizer)).token_to_id("panda")


@pytest.fixture(scope="module")
def toy_models(default_tokenizer, tmp_path_factory):
    """A model directory with a model of each layout, placed as a fetched model is, and a cache for its engines."""
    models = tmp_path_factory.mktemp("toy-models")
    for layout in LAYOUTS:
        place_toy_model(models, f"toy/{layout}", layout, *default_tokenizer)
    return models


def build(models, layout, **arguments):
    return TensorRTRerankAdapter(
        model=f"toy/{layout}", model_dir=str(models), cache_dir=str(models / "engines"),
        max_batch=MAX_BATCH, **arguments,
    )


@pytest.fixture(scope="module")
def toys(toy_models):
    built = {layout: build(toy_models, layout) for layout in ("single", "vector", "pair")}
    yield built
    for adapter in built.values():
        adapter.close()


@pytest.mark.parametrize("layout", ["single", "vector"])
def test_a_model_with_one_logit_scores_with_it_whether_the_engine_gives_a_column_or_a_vector(toys, layout):
    adapter = toys[layout]

    assert adapter.logits == "single"
    assert adapter.score(QUERY, DOCUMENTS) == pytest.approx(SCORES, abs=1e-6)


def test_the_shape_of_what_each_toy_engine_gives_is_the_one_its_layout_names(toys):
    shapes = {
        layout: adapter._run(adapter._encode([(QUERY, document) for document in DOCUMENTS])).shape
        for layout, adapter in toys.items()
    }

    assert shapes == {"single": (3, 1), "vector": (3,), "pair": (3, 2)}


def test_a_model_with_two_logits_is_scored_by_the_relevant_one(toys):
    adapter = toys["pair"]

    assert adapter.logits == "pair"
    assert adapter.score(QUERY, DOCUMENTS) == pytest.approx(SCORES, abs=1e-6)


async def test_the_relevant_passage_of_a_model_with_two_logits_ranks_above_the_irrelevant_one(toys):
    ranked = await toys["pair"].rerank(QUERY, DOCUMENTS)

    assert [index for index, _ in ranked] == [2, 1, 0]
    assert [score for _, score in ranked] == pytest.approx([12.0, 4.0, -4.0], abs=1e-6)
    assert all(isinstance(index, int) and isinstance(score, float) for index, score in ranked)


def test_the_first_logit_of_that_model_would_have_ranked_the_passages_the_wrong_way_round(toys):
    adapter = toys["pair"]

    raw = adapter._run(adapter._encode([(QUERY, document) for document in DOCUMENTS]))

    assert raw[:, 1].tolist() == pytest.approx(SCORES, abs=1e-6)  # relevant
    assert raw[:, 0].tolist() == pytest.approx([-score for score in SCORES], abs=1e-6)  # not relevant
    assert list(np.argsort(-raw[:, 0])) == [0, 1, 2]  # which ranks the irrelevant passage first
    assert list(np.argsort(-np.array(adapter.score(QUERY, DOCUMENTS)))) == [2, 1, 0]


def test_every_chunk_of_a_large_batch_is_scored_by_the_relevant_logit(toys):
    documents = [DOCUMENTS[index % 3] for index in range(3 * MAX_BATCH + 2)]  # four chunks, the last of two

    scores = toys["pair"].score(QUERY, documents)

    assert scores == pytest.approx([SCORES[index % 3] for index in range(len(documents))], abs=1e-6)


@pytest.fixture
def announced(monkeypatch, caplog):
    monkeypatch.setattr(reranker_module.logger, "disabled", False)
    caplog.set_level(logging.INFO, logger=reranker_module.logger.name)
    return lambda: [
        record.getMessage() for record in caplog.records
        if record.name == reranker_module.logger.name and "logits" in record.getMessage()
    ]


def test_two_logits_read_from_the_engine_are_logged_once_at_start(toy_models, toys, announced):
    adapter = build(toy_models, "pair")
    adapter.close()

    assert announced() == [
        ("toy/pair gives two logits a pair, not relevant and relevant (read from its engine): "
         "the score is the second one"),
    ]


def test_two_logits_that_the_table_declares_are_logged_as_declared(toy_models, toys, announced, monkeypatch):
    monkeypatch.setitem(SUPPORTED_MODELS, "toy/pair", ModelProfile(repository="toy/pair", logits="pair"))

    adapter = build(toy_models, "pair")
    try:
        assert adapter.logits == "pair"
    finally:
        adapter.close()

    assert announced() == [
        ("toy/pair gives two logits a pair, not relevant and relevant (declared by its profile): "
         "the score is the second one"),
    ]


@pytest.mark.parametrize("layout", ["single", "vector"])
def test_one_logit_read_from_the_engine_is_not_logged(toy_models, toys, announced, layout):
    build(toy_models, layout).close()

    assert announced() == []


def test_a_model_the_table_declares_with_the_layout_of_its_engine_starts(toy_models, toys, monkeypatch):
    monkeypatch.setitem(SUPPORTED_MODELS, "toy/single", ModelProfile(repository="toy/single", logits="single"))

    adapter = build(toy_models, "single")
    try:
        assert adapter.score(QUERY, DOCUMENTS) == pytest.approx(SCORES, abs=1e-6)
    finally:
        adapter.close()


# --------------------------------------------------------------------------
# A model the reranker cannot score with is refused at start, and its engine is released
# --------------------------------------------------------------------------
def refused_start(call):
    """The ``TensorRTStartupError`` that ``call`` raises, and the GPU memory it left held in excess of what the
    test held before (the traceback is cleared, so that it does not keep the half-built adapter alive)."""
    held = process_gpu_bytes()
    with pytest.raises(TensorRTStartupError) as raised:
        call()
    error = raised.value
    error.__traceback__ = None
    return error, process_gpu_bytes() - held


@pytest.mark.parametrize(("layout", "shape"), [("three", "(1, 3)"), ("tokens", None)])
def test_a_model_whose_output_is_neither_one_score_nor_two_logits_is_refused_and_released(
    toy_models, toys, layout, shape,
):
    if shape is None:
        tokenizer = Tokenizer.from_file(str(toy_models / "toy--tokens" / "tokenizer.json"))
        shape = f"(1, {len(tokenizer.encode('warm-up query', 'warm-up document').ids)})"

    error, grown = refused_start(lambda: build(toy_models, layout))

    assert error.cause == "model-unavailable"
    assert str(error) == (
        f"RERANKING_MODEL='toy/{layout}' gives an output of shape {shape} for one pair. A reranker reads one "
        "score (shape (1, 1)) or two logits, not relevant and relevant (shape (1, 2)); this model is not a "
        "cross-encoder with a classification head."
    )
    assert grown == pytest.approx(0, abs=256 * 1024**2)


@pytest.mark.parametrize(("layout", "declared", "actual"), [("pair", "single", "pair"), ("single", "pair", "single")])
def test_a_model_the_table_declares_with_another_layout_than_its_engine_is_refused_and_released(
    toy_models, toys, monkeypatch, layout, declared, actual,
):
    monkeypatch.setitem(SUPPORTED_MODELS, f"toy/{layout}", ModelProfile(repository=f"toy/{layout}", logits=declared))
    shape = {"pair": "(1, 2)", "single": "(1, 1)"}[actual]

    error, grown = refused_start(lambda: build(toy_models, layout))

    assert error.cause == "model-unavailable"
    assert str(error) == (
        f"RERANKING_MODEL='toy/{layout}' is declared with the '{declared}' logits layout, but its engine gives an "
        f"output of shape {shape} for one pair, which is the '{actual}' layout. Correct the entry of the model in "
        "supported_models.py, or choose another model."
    )
    assert grown == pytest.approx(0, abs=256 * 1024**2)


def test_a_shipped_model_that_the_table_declares_with_two_logits_is_refused_and_released(tensorrt_reranker, monkeypatch):
    monkeypatch.setitem(SUPPORTED_MODELS, DEFAULT_MODEL, ModelProfile(repository=DEFAULT_MODEL, logits="pair"))

    error, grown = refused_start(TensorRTRerankAdapter)

    assert error.cause == "model-unavailable"
    assert str(error) == (
        f"RERANKING_MODEL='{DEFAULT_MODEL}' is declared with the 'pair' logits layout, but its engine gives an "
        "output of shape (1, 1) for one pair, which is the 'single' layout. Correct the entry of the model in "
        "supported_models.py, or choose another model."
    )
    assert grown == pytest.approx(0, abs=256 * 1024**2)


def test_the_model_whose_layout_is_checked_is_the_one_the_adapter_was_given_not_the_setting(
    toy_models, toys, announced, monkeypatch,
):
    monkeypatch.setitem(SUPPORTED_MODELS, DEFAULT_MODEL, ModelProfile(repository=DEFAULT_MODEL, logits="single"))

    adapter = build(toy_models, "pair")  # the setting names the default model, which the table declares "single"
    try:
        assert adapter.logits == "pair"
    finally:
        adapter.close()

    assert announced() == [
        ("toy/pair gives two logits a pair, not relevant and relevant (read from its engine): "
         "the score is the second one"),
    ]


def test_a_refused_start_leaves_the_shared_reranker_working(tensorrt_reranker, toy_models, toys):
    before = tensorrt_reranker.score(QUERY, DOCUMENTS)

    with pytest.raises(TensorRTStartupError):
        build(toy_models, "three")

    assert tensorrt_reranker.score(QUERY, DOCUMENTS) == pytest.approx(before, abs=1e-6)


def test_the_pair_the_start_probes_with_is_read_by_the_tokenizer_of_the_model_as_it_is_written(xlmr_reranker, tmp_path):
    """The shape of a model that gives a score for each token is the number of tokens of the pair it was probed with,
    so the words of that pair count in a tokenizer that tells upper case from lower."""
    tokenizer = fetch_model(XLMR_MODEL, settings.RERANKING_MODEL_DIR, "RERANKING_MODEL").tokenizer
    cased = Tokenizer.from_file(str(tokenizer))
    place_toy_model(tmp_path / "models", "toy/tokens", "tokens", tokenizer, 5)
    tokens = len(cased.encode("warm-up query", "warm-up document").ids)
    assert len(cased.encode("WARM-UP QUERY", "warm-up document").ids) != tokens  # the premise of the test
    assert len(cased.encode("warm-up query", "WARM-UP DOCUMENT").ids) != tokens

    error, _ = refused_start(
        lambda: TensorRTRerankAdapter(
            model="toy/tokens", model_dir=str(tmp_path / "models"), cache_dir=str(tmp_path / "engines"),
            max_batch=MAX_BATCH,
        ),
    )

    assert error.cause == "model-unavailable"
    assert str(error).startswith(f"RERANKING_MODEL='toy/tokens' gives an output of shape (1, {tokens}) for one pair.")


def test_an_engine_is_built_from_the_data_file_beside_the_model_and_not_reused_for_another_one(
    default_tokenizer, tmp_path,
):
    """Two models with the same graph and the same name, whose weights differ in ``onnx/model.onnx_data``, share one
    engine cache: the second must not be given the engine of the first."""
    engines = tmp_path / "engines"
    scores = {}
    for step in (8.0, 20.0):
        models = tmp_path / f"models-{step}"
        place_toy_model(models, "toy/external", "pair", *default_tokenizer, step=step)
        adapter = TensorRTRerankAdapter(
            model="toy/external", model_dir=str(models), cache_dir=str(engines), max_batch=MAX_BATCH,
        )
        try:
            scores[step] = (adapter.score(QUERY, DOCUMENTS), adapter.startup.cache_hit, adapter.startup.engine_dir)
        finally:
            adapter.close()

    assert scores[8.0][0] == pytest.approx([-4.0, 4.0, 12.0], abs=1e-6)  # one hit: 1 * 8 - 4
    assert scores[20.0][0] == pytest.approx([-4.0, 16.0, 36.0], abs=1e-6)  # one hit: 1 * 20 - 4
    assert (scores[8.0][1], scores[20.0][1]) == (False, False)  # the second engine was built, not found
    assert scores[8.0][2] != scores[20.0][2]  # the fingerprint of an engine names the data file it was built from
