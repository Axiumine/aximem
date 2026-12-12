# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Marks every test that holds the GPU or a Qdrant node, so the others can run in parallel in their own pytest process.

A test needs the GPU when it asks for one of the session fixtures that build the TensorRT engines (``tensorrt_embedder``,
``tensorrt_reranker``, ``xlmr_reranker``), directly or through another fixture, and a Qdrant node when it asks for one of
the fixtures that start or use one. The fixture closure that pytest computes for each test (``item.fixturenames``) holds
both the direct and the indirect ones, so no test is marked by hand and a new test that uses a fixture is marked at once.
A test that holds the GPU or Docker without a fixture (it starts the server in a subprocess, say) carries
``@pytest.mark.gpu`` or ``@pytest.mark.qdrant`` itself.

The tests with neither marker run in a pytest process that cannot see the GPU or the Docker daemon (``scripts/quality``
sets ``CUDA_VISIBLE_DEVICES`` and ``DOCKER_HOST`` for it), so a test that was left unmarked by mistake fails there instead
of taking resources that its twelve neighbours also take.
"""
import pytest

GPU_MARKER = "gpu"
QDRANT_MARKER = "qdrant"
GPU_FIXTURES = frozenset({"tensorrt_embedder", "tensorrt_reranker", "xlmr_reranker"})
QDRANT_FIXTURES = frozenset({
    "qdrant_server", "qdrant_env", "isolated_qdrant", "qdrant_stack", "isolated_stack", "raw_qdrant",
    "cluster", "cluster_prefix",
})


def needs_hardware(item: pytest.Item) -> bool:
    """Whether a test holds the GPU or a Qdrant node, by marker (the fixtures are turned into markers by ``mark_hardware``)."""
    return item.get_closest_marker(GPU_MARKER) is not None or item.get_closest_marker(QDRANT_MARKER) is not None


def mark_hardware(items: list[pytest.Item]) -> None:
    """Add ``gpu`` and ``qdrant`` to the tests whose fixtures need them."""
    for item in items:
        names = set(getattr(item, "fixturenames", ()))
        if names & GPU_FIXTURES:
            item.add_marker(GPU_MARKER)
        if names & QDRANT_FIXTURES:
            item.add_marker(QDRANT_MARKER)
