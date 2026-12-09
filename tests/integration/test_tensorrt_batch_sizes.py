# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The largest batch of an engine changes its GPU memory and its speed, never a result, and it keys the engine cache.

This module builds engines of other largest batches on the real GPU, one at a time and in a cache directory of its own
(so that the engines of the session in the shared cache stay where they are), embeds or scores the same inputs with
each, and compares them with the session engine of the default largest batch. The inputs are longer than every largest
batch, so each size splits them into chunks of its own. The tolerances are those of the golden tests of the two adapters.
The runs also show what the cache does with them: a changed largest batch builds another engine and an unchanged one is
loaded again.
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from app.repositories.embeddings.tensorrt_cache import FINGERPRINT_NAME
from app.repositories.embeddings.tensorrt_embedder import TensorRTEmbeddingsAdapter
from app.repositories.embeddings.tensorrt_reranker import TensorRTRerankAdapter
from tests.tensorrt_runtime_support import EMBEDDER_PROFILE, PROFILE

EMBEDDING_TOLERANCE = 1e-5  # the golden vectors of test_tensorrt_embedder
RERANKING_TOLERANCE = 2e-3  # the golden scores of test_tensorrt_reranker

EMBEDDER_BATCHES = (1, 16, 16)  # the second 16 is the same engine again, which the cache must hand out
RERANKER_BATCHES = (10, 32, 32)

TEXTS = [
    "The cat sat on the mat.",
    "Use uv tool install for pinned global CLI tooling",
    "x",
    *(f"memory {index}: " + "the database cache keeps session storage close to the service " * (index % 9 + 1)
      for index in range(32)),
]  # 35 texts: more than the largest batch of every engine below

QUERY = "which database is good for caching"
DOCUMENTS = [
    "Redis is an in-memory data store used for caching and session storage.",
    "PostgreSQL is a relational database with ACID transactions.",
    "Memcached is a distributed memory caching system.",
    "Bananas are rich in potassium.",
    "A cache stores copies of data so that later requests are served faster.",
]
PAIRS = [f"{DOCUMENTS[index % len(DOCUMENTS)]} Number {index}, " + "more detail " * (index % 7) for index in range(45)]


def run_each(adapter_type, batches, cache_dir, work):
    """For each largest batch in turn: open an adapter on the shared cache, do ``work`` with it, close it again.

    One engine is open at a time, so the memory of the largest one is all the test needs beside the session engines.
    """
    runs = []
    for max_batch in batches:
        adapter = adapter_type(max_batch=max_batch, cache_dir=str(cache_dir))
        try:
            fingerprint = json.loads((adapter.startup.engine_dir / FINGERPRINT_NAME).read_text(encoding="utf-8"))
            runs.append(SimpleNamespace(
                max_batch=max_batch, startup=adapter.startup, fingerprint=fingerprint, result=work(adapter),
            ))
        finally:
            adapter.close()
    return runs


@pytest.fixture(scope="module")
def embedder_runs(tmp_path_factory):
    return run_each(
        TensorRTEmbeddingsAdapter, EMBEDDER_BATCHES, tmp_path_factory.mktemp("embedder-engines"),
        lambda adapter: np.array(adapter.embed(TEXTS)),
    )


@pytest.fixture(scope="module")
def reranker_runs(tmp_path_factory):
    return run_each(
        TensorRTRerankAdapter, RERANKER_BATCHES, tmp_path_factory.mktemp("reranker-engines"),
        lambda adapter: np.array(adapter.score(QUERY, PAIRS)),
    )


def test_embeddings_are_equal_between_largest_batches(tensorrt_embedder, embedder_runs):
    expected = np.array(tensorrt_embedder.embed(TEXTS))

    assert expected.shape == (len(TEXTS), 384)
    for run in embedder_runs:
        assert run.startup.max_batch == run.max_batch
        assert run.result == pytest.approx(expected, abs=EMBEDDING_TOLERANCE), run.max_batch


def test_rerank_scores_are_equal_between_largest_batches(tensorrt_reranker, reranker_runs):
    expected = np.array(tensorrt_reranker.score(QUERY, PAIRS))

    assert expected.shape == (len(PAIRS),)
    assert np.ptp(expected) > 1  # the pairs do not all score alike, so the comparison says something
    for run in reranker_runs:
        assert run.startup.max_batch == run.max_batch
        assert run.result == pytest.approx(expected, abs=RERANKING_TOLERANCE), run.max_batch


def assert_the_cache_is_keyed_by_the_largest_batch(runs, batches):
    first, changed, repeated = runs

    assert (first.startup.cache_hit, first.startup.reason) == (False, "no cached engine")
    assert not changed.startup.cache_hit
    assert "profile" in changed.startup.reason  # the log line names what changed
    assert changed.startup.engine_dir != first.startup.engine_dir
    assert first.fingerprint["profile"]["max"] == [batches[0], 512]
    assert changed.fingerprint["profile"]["max"] == [batches[1], 512]
    assert repeated.startup.cache_hit
    assert repeated.startup.engine_dir == changed.startup.engine_dir
    assert repeated.fingerprint == changed.fingerprint


@pytest.mark.gpu
def test_a_changed_largest_embedding_batch_builds_a_new_engine_and_an_unchanged_one_is_loaded(embedder_runs):
    assert_the_cache_is_keyed_by_the_largest_batch(embedder_runs, EMBEDDER_BATCHES)


@pytest.mark.gpu
def test_a_changed_largest_reranking_batch_builds_a_new_engine_and_an_unchanged_one_is_loaded(reranker_runs):
    assert_the_cache_is_keyed_by_the_largest_batch(reranker_runs, RERANKER_BATCHES)


def test_the_profiles_of_the_session_engines_are_the_ones_the_runtime_tests_load(tensorrt_embedder, tensorrt_reranker):
    """The tests of the runtime load the plans of the session engines with the profiles of ``tests.tensorrt_runtime_support``."""
    for adapter, profile in ((tensorrt_embedder, EMBEDDER_PROFILE), (tensorrt_reranker, PROFILE)):
        stored = json.loads((adapter.startup.engine_dir / FINGERPRINT_NAME).read_text(encoding="utf-8"))

        assert stored["profile"] == profile.describe()
