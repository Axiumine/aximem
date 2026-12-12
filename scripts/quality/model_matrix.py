# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The model-matrix gate: each listed embedder and reranker is held to its CPU fp32 reference.

``tests/models`` builds the TensorRT engine of each model of ``tests/fixtures/models`` on the
real GPU and compares it with the reference recorded in its fixture (golden vectors and scores,
prefixes, retrieval and relevance order, pad and special tokens, size limit, start-up line, GPU
memory), and runs each embedder and reranker pair from a save to a reranked search on a real
Qdrant node. A model is on the list of supported models only when the gate runs it, so the gate
needs the GPU and Docker and never skips: a machine without either fails it
(``SKIP=model-matrix`` leaves it out on purpose).

It is slow (an engine is built for every model the first time, and again after a TensorRT or
model change), so a push runs it only when it touches what the models depend on
(``MATRIX_INPUTS``); ``ONLY=model-matrix`` or ``gate model-matrix`` runs it anyway. It writes no
coverage data: the coverage of ``app/`` comes from ``tests`` and ``e2e-qdrant``.
"""

from __future__ import annotations

import os

from . import testing
from .core import Ctx, MissingToolError, Skip, docker_ready, venv_tool

# What a push has to touch to run the matrix: the adapters and the table of supported models, the
# settings of the models (one file holds every setting), the arithmetic of the size limit, the
# matrix itself (tests, fixtures, recorder and this gate) and the lock, which pins TensorRT and
# the model libraries: a new TensorRT release can change the numbers of every engine.
MATRIX_INPUTS = (
    "app/repositories/embeddings/",
    "app/config/settings.py",
    "app/utils/token_window.py",
    "tests/models/",
    "tests/fixtures/models/",
    "tests/model_fixtures.py",
    "scripts/record_model_fixture.py",
    "scripts/model_reference.py",
    "scripts/model_matrix_texts.py",
    "scripts/quality/model_matrix.py",
    "pyproject.toml",
    "uv.lock",
)
# An engine is built for each model the first time and a large model takes minutes: the matrix
# gets what the other test gates get
MODEL_MATRIX_TIMEOUT_SECONDS = 10800


def gate_model_matrix(ctx: Ctx) -> tuple[bool, str]:
    """``tests/models`` on the real GPU and a real Qdrant node.

    In a push it runs only when the push touches ``MATRIX_INPUTS``; ``ONLY=model-matrix`` or
    ``gate model-matrix`` runs it anyway.
    """
    named = "model-matrix" in os.environ.get("ONLY", "").replace(" ", "").split(",")
    pushed = testing.pushed_files() if ctx.stage == "pre-push" and not named else None
    if pushed is not None and not any(f.startswith(MATRIX_INPUTS) for f in pushed):
        raise Skip(
            "the push touches no file of the models or of the matrix "
            f"({', '.join(MATRIX_INPUTS)}); ONLY=model-matrix runs it anyway",
        )
    if not docker_ready():
        raise MissingToolError(
            "no Docker daemon answers: the pairs of the matrix run on a real Qdrant node and are "
            "never skipped (start Docker, or leave the gate out on purpose with "
            "SKIP=model-matrix)",
        )
    return testing.check_tests(
        [*venv_tool("pytest"), "tests/models", *testing.PYTEST],
        env=testing.qdrant_environment(),
        timeout=MODEL_MATRIX_TIMEOUT_SECONDS,
    )
