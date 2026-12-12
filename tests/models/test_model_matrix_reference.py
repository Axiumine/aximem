# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The CPU reference that the fixtures are recorded with reproduces numbers that were recorded before the matrix existed.

``scripts/model_reference.py`` (ONNX Runtime, CPU, fp32) is the ground truth of the matrix, so it is held to values it did not
produce: the golden vectors and scores of ``tests/integration/test_tensorrt_embedder.py`` and ``test_tensorrt_reranker.py``, which
were generated once with another CPU reference of the same ONNX files (and agree with the engine on the GPU). If the reference
drifted (a pooling, a prefix, a pair cut on the wrong side), every fixture recorded with it would agree with a wrong engine.
"""
import pytest

from app.config.settings import settings
from app.repositories.embeddings.supported_models import profile_for
from app.repositories.embeddings.tensorrt_model import fetch_model
from scripts.model_reference import EmbedderReference, RerankerReference

# The first six components of the vector of a text (tests/integration/test_tensorrt_embedder.py, GOLDEN)
EARLIER_VECTORS = [
    ("x", [-0.028889, 0.008081, 0.121579, -0.022053, -0.019789, 0.031553]),
    ("The cat sat on the mat.", [0.031346, -0.010937, 0.003095, 0.066052, -0.036654, -0.004978]),
    ("Use uv tool install for pinned global CLI tooling", [-0.105918, -0.030197, 0.03746, -0.006437, 0.060776, -0.008705]),
]
# The same for a reranker: the query, the passage and the score (test_tensorrt_reranker.py, GOLDEN)
EARLIER_SCORES = [
    ("what is the capital of france", "Paris is the capital and most populous city of France.", 8.3252),
    ("what is the capital of france", "The Rhone flows from Switzerland through France to the Mediterranean.", -9.5446),
    ("redis", "Redis is an in-memory data store used for caching.", 9.0325),
    ("python list comprehension", "Pythons are large non-venomous snakes found in Africa and Asia.", -4.5927),
]


def test_the_reference_embedder_reproduces_the_vectors_recorded_earlier():
    repository = "BAAI/bge-small-en-v1.5"
    files = fetch_model(repository, settings.EMBEDDING_MODEL_DIR, "EMBEDDING_MODEL")
    reference = EmbedderReference(files.onnx, files.tokenizer, profile_for(repository))

    for text, first_six in EARLIER_VECTORS:
        assert reference.vector(text, "")[:6] == pytest.approx(first_six, abs=1e-5)


def test_the_reference_reranker_reproduces_the_scores_recorded_earlier():
    repository = "Xenova/ms-marco-MiniLM-L-12-v2"
    files = fetch_model(repository, settings.RERANKING_MODEL_DIR, "RERANKING_MODEL")
    reference = RerankerReference(files.onnx, files.tokenizer, profile_for(repository))

    for query, passage, score in EARLIER_SCORES:
        assert reference.score(query, passage) == pytest.approx(score, abs=2e-3)
