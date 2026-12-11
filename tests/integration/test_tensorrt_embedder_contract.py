# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The TensorRT embedder, call for call: its start-up report and line, the arguments that win over the settings, the
vectors it takes from the model output, what a refused text, width or model output says, and the one worker thread that
serves every call.

The engine is the real one on the real GPU. Where a test needs an output the model cannot be made to give (a vector of
NaN, a hidden state of zeros, a hidden state it knows), it replaces the ``infer`` of the engine of the embedder;
everything around it is the production code.
"""
import asyncio
import dataclasses
import json
import logging
import shutil
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

from app.config.settings import settings
from app.exceptions import TensorRTError, TensorRTStartupError, TensorRTUnavailableError
from app.repositories.embeddings import tensorrt_embedder as embedder_module
from app.repositories.embeddings import tensorrt_model
from app.repositories.embeddings.tensorrt_common import engine_profile
from app.repositories.embeddings.tensorrt_embedder import (
    TYPICAL_SHAPE,
    TensorRTEmbeddingsAdapter,
)

WIDTH = 384
MAX_BATCH = 8  # the largest batch of the session embedder
WAIT_SECONDS = 10
SLUG = "BAAI--bge-small-en-v1.5"


def no_network(*args, **kwargs):
    raise AssertionError("the model files are in place, so nothing may be downloaded")


def recorded_digest(model_root: Path) -> str:
    manifest = json.loads((model_root / tensorrt_model.MANIFEST_FILE).read_text())
    return manifest["sha256"][tensorrt_model.ONNX_FILE]


def expect_engine(monkeypatch, gpu, *, model_dir, cache_dir, tf32=False, max_batch=MAX_BATCH):
    """Wrap ``open_engine``: a start-up that hands it other arguments fails before an engine is built.

    The model has no data file (its weights are in the graph), so the cache is told of no digest for one.
    """
    real, model_root = embedder_module.open_engine, Path(model_dir) / SLUG
    expected = {
        "onnx_path": model_root / tensorrt_model.ONNX_FILE,
        "model_sha256": recorded_digest(model_root),
        "data_sha256": None,
        "group_name": SLUG,
        "cache_dir": Path(cache_dir),
        "gpu": gpu,
        "tf32": tf32,
        "profile": engine_profile(max_batch, typical=TYPICAL_SHAPE),
        "contexts": 1,
    }

    def checking(**kwargs):
        for name, value in expected.items():
            assert kwargs[name] == value, name
        return real(**kwargs)

    monkeypatch.setattr(embedder_module, "open_engine", checking)


def spied(monkeypatch, module, name):
    """Record the arguments of ``module.name``; the real function still answers."""
    real, calls = getattr(module, name), []

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, spy)
    return calls


def batch_sizes(adapter, monkeypatch) -> list[int]:
    """The sizes of the batches that reach the engine from now on."""
    sizes, infer = [], adapter._engine.infer

    def recording(arrays):
        sizes.append(arrays["input_ids"].shape[0])
        return infer(arrays)

    monkeypatch.setattr(adapter._engine, "infer", recording)
    return sizes


# --------------------------------------------------------------------------
# What the start-up reports
# --------------------------------------------------------------------------
def assert_the_profile_line(lines):
    """The one line that follows the engine report: the whole profile of the bge model, its sources and the width stored."""
    assert len(lines) == 1
    assert lines[0].startswith(
        f"embedder profile of {settings.EMBEDDING_MODEL}: pooling cls, normalised, query prefix '', document prefix '', inputs ",
    )
    assert f", window 512 tokens, native width {WIDTH}, cut to none (" in lines[0]
    assert lines[0].endswith(f"; inputs from the engine; native width from the engine); vectors of {WIDTH}")


def test_a_start_reports_what_it_did_and_logs_the_same_line(tensorrt_embedder, monkeypatch, caplog):
    monkeypatch.setattr(embedder_module.logger, "disabled", False)  # the logging set-up of an app that started earlier disables it
    caplog.set_level(logging.INFO, logger=embedder_module.logger.name)
    expect_engine(
        monkeypatch, tensorrt_embedder.startup.gpu,
        model_dir=settings.EMBEDDING_MODEL_DIR, cache_dir=settings.EMBEDDING_ENGINE_CACHE_DIR,
    )
    fetched = spied(monkeypatch, embedder_module, "fetch_model")
    slugged = spied(monkeypatch, embedder_module, "model_slug")
    before = time.perf_counter()
    adapter = TensorRTEmbeddingsAdapter()
    elapsed = time.perf_counter() - before
    try:
        report = adapter.startup

        assert (report.role, report.cache_hit, report.reason, report.tf32, report.workers, report.max_batch) == (
            "embedder", True, "cache hit", False, 1, MAX_BATCH,
        )
        assert 0 < report.seconds <= elapsed
        assert (report.engine_dir, report.gpu) == (tensorrt_embedder.startup.engine_dir, tensorrt_embedder.startup.gpu)
        assert fetched == [((settings.EMBEDDING_MODEL, settings.EMBEDDING_MODEL_DIR, "EMBEDDING_MODEL"), {})]
        assert slugged == [((settings.EMBEDDING_MODEL, "EMBEDDING_MODEL"), {})]
        assert (adapter.model, adapter.dimensions, adapter.tf32, adapter.workers, adapter.max_batch) == (
            settings.EMBEDDING_MODEL, WIDTH, False, 1, MAX_BATCH,
        )
        lines = [r.getMessage() for r in caplog.records if r.name == embedder_module.logger.name]
        assert lines[:1] == [report.summary()]
        assert_the_profile_line(lines[1:])
    finally:
        adapter.close()


def test_the_arguments_win_over_the_settings(tensorrt_embedder, tmp_path, monkeypatch):
    """The settings point at nothing usable, so only an adapter that takes its arguments can start."""
    models, model, report = settings.EMBEDDING_MODEL_DIR, settings.EMBEDDING_MODEL, tensorrt_embedder.startup
    seeded = tmp_path / "engines" / report.engine_dir.parent.name / report.engine_dir.name
    shutil.copytree(report.engine_dir, seeded)
    for name, value in {
        "EMBEDDING_MODEL": "not a repository",
        "EMBEDDING_DIMENSIONS": 999,
        "EMBEDDING_TF32": True,
        "EMBEDDING_MAX_BATCH": 3,
        "EMBEDDING_MODEL_DIR": str(tmp_path / "models-of-the-settings"),
        "EMBEDDING_ENGINE_CACHE_DIR": str(tmp_path / "engines-of-the-settings"),
    }.items():
        monkeypatch.setattr(settings, name, value)
    monkeypatch.setattr(tensorrt_model, "hf_hub_download", no_network)
    expect_engine(monkeypatch, report.gpu, model_dir=models, cache_dir=tmp_path / "engines", tf32=False)
    fetched = spied(monkeypatch, embedder_module, "fetch_model")
    slugged = spied(monkeypatch, embedder_module, "model_slug")

    adapter = TensorRTEmbeddingsAdapter(
        model=model, tf32=False, dimensions=WIDTH, model_dir=models, cache_dir=str(tmp_path / "engines"),
        max_batch=MAX_BATCH,
    )
    try:
        assert (adapter.model, adapter.dimensions, adapter.tf32, adapter.max_batch) == (model, WIDTH, False, MAX_BATCH)
        assert fetched == [((model, models, "EMBEDDING_MODEL"), {})]
        assert slugged == [((model, "EMBEDDING_MODEL"), {})]
        assert adapter.startup.engine_dir == seeded
        assert adapter.startup.cache_hit
        assert len(adapter.embed(["hello"])[0]) == WIDTH
    finally:
        adapter.close()


@pytest.mark.gpu
def test_the_digest_of_the_data_file_of_a_model_is_handed_to_the_engine_cache(monkeypatch):
    """A model whose weights are in a second file has an engine of its own: the cache key counts that file's digest."""
    digest = "ab" * 32
    real_fetch, real_open, handed = embedder_module.fetch_model, embedder_module.open_engine, []

    def with_a_data_file(*args, **kwargs):
        return dataclasses.replace(real_fetch(*args, **kwargs), onnx_data_sha256=digest)

    def recording(**kwargs):
        handed.append(kwargs["data_sha256"])
        return real_open(**{**kwargs, "data_sha256": None})  # the engine of the session's model is found, not built again

    monkeypatch.setattr(embedder_module, "fetch_model", with_a_data_file)
    monkeypatch.setattr(embedder_module, "open_engine", recording)

    TensorRTEmbeddingsAdapter().close()

    assert handed == [digest]


@pytest.mark.gpu
def test_the_start_up_warms_the_engine_up_with_one_text_on_the_whole_path(monkeypatch):
    real, texts = TensorRTEmbeddingsAdapter.embed, []

    def recording(self, batch):
        texts.append(batch)
        return real(self, batch)

    monkeypatch.setattr(TensorRTEmbeddingsAdapter, "embed", recording)

    TensorRTEmbeddingsAdapter().close()

    assert texts == [[embedder_module.WARM_UP_TEXT]] == [["warm-up"]]


@pytest.mark.gpu
def test_a_model_whose_warm_up_answer_is_not_a_vector_is_refused_at_the_start_and_the_engine_released(monkeypatch):
    real_open, opened = embedder_module.open_engine, []

    def not_a_number(arrays):
        batch, length = arrays["input_ids"].shape
        return np.full((batch, length, WIDTH), np.nan, dtype=np.float32)

    def answering_nan(**kwargs):
        opened.append(real_open(**kwargs))
        monkeypatch.setattr(opened[0].engine, "infer", not_a_number)
        return opened[0]

    monkeypatch.setattr(embedder_module, "open_engine", answering_nan)

    with pytest.raises(TensorRTError) as refused:
        TensorRTEmbeddingsAdapter()

    assert str(refused.value) == "the TensorRT embedder produced non-finite embeddings"
    assert len(opened) == 1
    assert opened[0].engine._closed  # the refused start closed the engine it had opened


# --------------------------------------------------------------------------
# What a refusal says
# --------------------------------------------------------------------------
@pytest.mark.gpu
def test_a_model_that_is_no_repository_id_is_refused_naming_the_setting(tmp_path):
    with pytest.raises(TensorRTStartupError) as refused:
        TensorRTEmbeddingsAdapter(model="not a repository", model_dir=str(tmp_path), cache_dir=str(tmp_path))

    assert refused.value.cause == "model-unavailable"
    assert str(refused.value) == (
        "EMBEDDING_MODEL='not a repository' is not a Hugging Face repository id such as 'owner/name', "
        "which the TensorRT models need in order to fetch onnx/model.onnx and tokenizer.json."
    )


def test_a_width_other_than_the_configured_one_is_refused_with_the_whole_instruction(tensorrt_embedder, monkeypatch):
    monkeypatch.setattr(tensorrt_embedder, "dimensions", 768)

    with pytest.raises(TensorRTStartupError) as refused:
        tensorrt_embedder._check_width(WIDTH)

    assert refused.value.cause == "dimensions"
    assert str(refused.value) == (
        "BAAI/bge-small-en-v1.5 produces 384-dimensional embeddings but EMBEDDING_DIMENSIONS is 768. "
        "Set EMBEDDING_DIMENSIONS=384, or choose a model that produces 768; memories already stored need `--re-embed` "
        "after a change (see docs/embedding_migration.md)."
    )


def test_a_vector_of_the_configured_width_is_accepted(tensorrt_embedder):
    assert tensorrt_embedder._check_width(WIDTH) is None


CUT_REFUSAL = (
    "BAAI/bge-small-en-v1.5 produces 768-dimensional embeddings and can be cut to 256, 512 only, but EMBEDDING_DIMENSIONS is {wanted}. "
    "Set EMBEDDING_DIMENSIONS to 768 or one of those; memories already stored need `--re-embed` after a change "
    "(see docs/embedding_migration.md)."
)
WHOLE_REFUSAL = (
    "BAAI/bge-small-en-v1.5 produces 768-dimensional embeddings but EMBEDDING_DIMENSIONS is {wanted}. "
    "Set EMBEDDING_DIMENSIONS=768, or choose a model that produces {wanted}; memories already stored need `--re-embed` "
    "after a change (see docs/embedding_migration.md)."
)


@pytest.mark.parametrize(("cuts", "wanted", "refusal"), [
    ((256, 512, 768), 768, None),  # its own width, though cuts are listed (a list may hold the width itself)
    ((256, 512), 768, None),
    ((256, 512, 768), 256, None),
    ((256, 512, 768), 512, None),
    ((256, 512), 300, CUT_REFUSAL),  # narrower than the model but not listed: the listed ones are named
    ((256, 512, 768), 100, CUT_REFUSAL),
    ((256, 512), 769, WHOLE_REFUSAL),  # a list of narrower widths does not make a wider vector
    ((256, 512, 768), 1024, WHOLE_REFUSAL),
    ((), 256, WHOLE_REFUSAL),  # nothing listed: only its own width
    ((), 768, None),
    ((900,), 900, WHOLE_REFUSAL),  # a listed width above the model's own is no cut of it
], ids=lambda value: str(value)[:20])
def test_a_width_is_accepted_when_it_is_the_models_own_or_a_listed_cut_of_it_and_refused_otherwise(
    tensorrt_embedder, monkeypatch, cuts, wanted, refusal,
):
    monkeypatch.setattr(tensorrt_embedder, "dimensions", wanted)
    monkeypatch.setattr(tensorrt_embedder, "profile", dataclasses.replace(tensorrt_embedder.profile, matryoshka_dims=cuts))

    if refusal is None:
        assert tensorrt_embedder._check_width(768) is None
        return
    with pytest.raises(TensorRTStartupError) as refused:
        tensorrt_embedder._check_width(768)

    assert refused.value.cause == "dimensions"
    assert str(refused.value) == refusal.format(wanted=wanted)


@pytest.mark.parametrize(("texts", "error", "message"), [
    (["fine", 5], TypeError, "cannot embed int (text 1 of 2 is not a string)"),
    ([None], TypeError, "cannot embed NoneType (text 0 of 1 is not a string)"),
    (["fine", "also fine", ""], ValueError, "cannot embed empty text (text 2 of 3 is empty or only whitespace)"),
    (["  \n\t"], ValueError, "cannot embed empty text (text 0 of 1 is empty or only whitespace)"),
], ids=["number", "none", "empty", "whitespace"])
def test_a_text_the_model_cannot_embed_is_refused_by_position_before_any_gpu_work(
    tensorrt_embedder, monkeypatch, texts, error, message,
):
    def no_gpu_work(arrays):
        raise AssertionError("the texts are refused before the engine runs")

    monkeypatch.setattr(tensorrt_embedder._engine, "infer", no_gpu_work)

    with pytest.raises(error) as refused:
        tensorrt_embedder.embed(texts)

    assert str(refused.value) == message


@pytest.mark.parametrize("value", [np.nan, 0.0], ids=["not-a-number", "zero-vector"])
def test_an_output_without_a_usable_vector_is_refused_and_numpy_says_nothing(tensorrt_embedder, monkeypatch, value):
    """A hidden state of zeros divides to NaN; the refusal is the only report, not a warning of the division."""
    def hidden_state(arrays):
        batch, length = arrays["input_ids"].shape
        return np.full((batch, length, WIDTH), value, dtype=np.float32)

    monkeypatch.setattr(tensorrt_embedder._engine, "infer", hidden_state)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(TensorRTError) as refused:
            tensorrt_embedder.embed(["text"])

    assert str(refused.value) == "the TensorRT embedder produced non-finite embeddings"


def test_an_engine_that_can_serve_no_more_says_why_in_one_line(tensorrt_embedder, monkeypatch):
    assert tensorrt_embedder.unusable_reason() == ""

    monkeypatch.setattr(tensorrt_embedder._engine, "_failure", "cudaErrorIllegalAddress")

    assert tensorrt_embedder.unusable_reason() == (
        "the embedder engine is unusable after an earlier failure (cudaErrorIllegalAddress); restart the server"
    )


# --------------------------------------------------------------------------
# The vectors taken from the model output
# --------------------------------------------------------------------------
def test_the_vector_of_a_text_is_the_first_token_of_the_hidden_state_scaled_to_length_one(
    tensorrt_embedder, monkeypatch,
):
    requested = []

    class Noting(np.ndarray):
        """A hidden state that notes the type it is asked to become."""

        def astype(self, dtype, *args, **kwargs):
            requested.append(dtype)
            return super().astype(dtype, *args, **kwargs)

    hidden = np.random.default_rng(7).normal(size=(3, 4, WIDTH)).astype(np.float32)
    monkeypatch.setattr(tensorrt_embedder._engine, "infer", lambda arrays: hidden.view(Noting))

    vectors = tensorrt_embedder.embed(["first", "second", "third"])

    first = hidden[:, 0, :].astype(np.float64)
    assert vectors == (first / np.linalg.norm(first, axis=1, keepdims=True)).tolist()
    assert requested[:1] == [np.float64]


def test_every_text_becomes_one_unit_vector_in_order(tensorrt_embedder):
    texts = [
        "The cat sat on the mat.",
        "Quantum chromodynamics describes the strong interaction.",
        "hello",
        "a much longer sentence about nothing in particular " * 8,
        "ünïcödé text ✓",
    ]

    vectors = np.array(tensorrt_embedder.embed(texts))

    assert vectors.shape == (len(texts), WIDTH)
    assert np.linalg.norm(vectors, axis=1) == pytest.approx(1.0, abs=1e-5)
    assert vectors == pytest.approx(np.array([tensorrt_embedder.embed([text])[0] for text in texts]), abs=1e-4)
    assert not np.allclose(vectors[0], vectors[1], atol=1e-2)


def test_no_texts_give_no_vectors_and_no_gpu_work(tensorrt_embedder, monkeypatch):
    sizes = batch_sizes(tensorrt_embedder, monkeypatch)

    assert tensorrt_embedder.embed([]) == []
    assert sizes == []


def test_more_texts_than_the_engine_takes_at_once_are_embedded_in_chunks_of_the_largest_batch_in_order(
    tensorrt_embedder, monkeypatch,
):
    texts = [f"sentence {index} about subject {index * 7}" for index in range(130)]
    sizes = batch_sizes(tensorrt_embedder, monkeypatch)

    vectors = tensorrt_embedder.embed(texts)

    assert sizes == [MAX_BATCH] * 16 + [2]
    assert len(vectors) == len(texts)
    for index in (0, 7, 8, 127, 128, 129):
        assert vectors[index] == pytest.approx(tensorrt_embedder.embed([texts[index]])[0], abs=1e-4)


async def test_the_async_calls_return_what_embed_returns(tensorrt_embedder):
    texts = ["first text", "a second and longer text"]

    many = await tensorrt_embedder.generate_embeddings(texts)
    one = await tensorrt_embedder.generate_embedding(texts[1])

    assert np.array(many).shape == (2, WIDTH)
    assert np.array(many) == pytest.approx(np.array(tensorrt_embedder.embed(texts)), abs=1e-6)
    assert np.array(one) == pytest.approx(np.array(tensorrt_embedder.embed([texts[1]])[0]), abs=1e-6)
    assert await tensorrt_embedder.generate_embeddings([]) == []


# --------------------------------------------------------------------------
# One worker thread serves every call, and a close waits for the job that is running
# --------------------------------------------------------------------------
async def test_every_call_is_served_one_at_a_time_by_the_one_worker_thread(tensorrt_embedder, monkeypatch):
    expect_engine(
        monkeypatch, tensorrt_embedder.startup.gpu,
        model_dir=settings.EMBEDDING_MODEL_DIR, cache_dir=settings.EMBEDDING_ENGINE_CACHE_DIR,
    )
    adapter = TensorRTEmbeddingsAdapter()
    entered, first_in, release = [], threading.Event(), threading.Event()
    embed = adapter.embed

    def gated(texts):
        entered.append(threading.current_thread().name)
        first_in.set()
        release.wait(WAIT_SECONDS)
        return embed(texts)

    adapter.embed = gated
    before = set(threading.enumerate())
    try:
        calls = [asyncio.create_task(adapter.generate_embeddings([f"text {index}"])) for index in range(4)]
        await asyncio.sleep(0)  # every call is handed to the pool now, and the first one holds its thread
        started = sorted(t.name for t in set(threading.enumerate()) - before if t.name.startswith("tensorrt-embed"))
        assert await asyncio.to_thread(first_in.wait, WAIT_SECONDS)
        release.set()
        results = await asyncio.gather(*calls)
    finally:
        release.set()
        adapter.close()

    assert started == ["tensorrt-embed_0"]
    assert entered == ["tensorrt-embed_0"] * 4
    assert [[len(vector) for vector in result] for result in results] == [[WIDTH]] * 4


def test_close_waits_for_the_running_job_before_it_releases_the_engine(tensorrt_embedder, monkeypatch):
    expect_engine(
        monkeypatch, tensorrt_embedder.startup.gpu,
        model_dir=settings.EMBEDDING_MODEL_DIR, cache_dir=settings.EMBEDDING_ENGINE_CACHE_DIR,
    )
    adapter = TensorRTEmbeddingsAdapter()
    running, release, closed = threading.Event(), threading.Event(), threading.Event()

    def job():
        running.set()
        release.wait(WAIT_SECONDS)

    future = adapter._executor.submit(job)
    assert running.wait(WAIT_SECONDS)
    closer = threading.Thread(target=lambda: (adapter.close(), closed.set()))
    closer.start()
    try:
        assert not closed.wait(0.3)  # the engine stays open while the job runs
        adapter._engine.verify()
    finally:
        release.set()
        closer.join(WAIT_SECONDS)

    assert closed.is_set()
    assert future.result() is None
    with pytest.raises(TensorRTUnavailableError, match="closed"):
        adapter._engine.verify()
