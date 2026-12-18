# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The model-matrix gate: each listed embedder and reranker is held to its CPU fp32 reference.

``tests/models`` builds the TensorRT engine of each model of ``tests/fixtures/models`` on the
real GPU and compares it with the reference recorded in its fixture (golden vectors and scores,
prefixes, retrieval and relevance order, pad and special tokens, size limit, start-up line, GPU
memory), and runs each embedder and reranker pair from a save to a reranked search on a real
Qdrant node. A model is on the list of supported models only when the gate runs it, so the gate
needs the GPU and a Qdrant node (a server that already runs, or Docker to start one) and never
skips: a machine with neither fails it (``SKIP=model-matrix`` leaves it out on purpose).

It is slow (an engine is built for every model the first time, and again after a TensorRT or
model change), so it runs only when what the models depend on changed (``MATRIX_INPUTS``):

* a push (``pre-push``) compares its commits with the remote ``main``;
* the release (``gpu-model-matrix`` of ``release.yml``) sets ``MODEL_MATRIX_BASE`` to the commit of
  the release before the one being built and compares ``HEAD`` with it; without that variable (no
  earlier release) it runs;
* ``ONLY=model-matrix``, ``MODEL_MATRIX_FORCE=1`` (the input ``model_matrix`` of a run of the
  workflow by hand) and ``gate model-matrix`` with no base run it whatever changed.

It writes no coverage data: the coverage of ``app/`` comes from ``tests`` and ``e2e-qdrant``.
"""

from __future__ import annotations

import os

from . import testing
from .core import Ctx, MissingToolError, Skip, docker_ready, git_lines, venv_tool

# What a push or a release has to touch to run the matrix: the adapters and the table of supported models, the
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
# The commit of the release before the one being built (``scripts/release/previous-release.sh`` sets it in the job), and the
# switch that runs the matrix whatever changed (the input ``model_matrix`` of a run by hand sets it)
BASE_NAME = "MODEL_MATRIX_BASE"
FORCE_NAME = "MODEL_MATRIX_FORCE"
SHORT_COMMIT = 12


def changes_to_judge(ctx: Ctx) -> tuple[list[str], str] | None:
    """The files that decide whether the matrix runs and who changed them, or ``None`` when it runs whatever changed.

    A push names the files it adds to the upstream; a release names those that differ from ``MODEL_MATRIX_BASE`` (a failed
    ``git diff`` fails the gate: an empty answer would pass it). ``ONLY=model-matrix`` and ``MODEL_MATRIX_FORCE=1`` run it
    anyway, and so does a run with no base (a gate run by hand, or the first release).
    """
    named = "model-matrix" in os.environ.get("ONLY", "").replace(" ", "").split(",")
    if named or os.environ.get(FORCE_NAME) == "1":
        return None
    if ctx.stage == "pre-push":
        return testing.pushed_files(), "the push touches"
    base = os.environ.get(BASE_NAME, "").strip()
    if not base:
        return None
    return git_lines("diff", "--name-only", base, "HEAD", strict=True), f"the changes since {base[:SHORT_COMMIT]} touch"


def qdrant_node() -> dict[str, str]:
    """The Qdrant settings of the run: a node that already runs, else Docker has to answer (the suite starts a node through it)."""
    settings = testing.qdrant_environment()
    if not settings["AXIMEM_TEST_QDRANT_URL"] and not docker_ready():
        raise MissingToolError(
            "no Docker daemon answers: the pairs of the matrix run on a real Qdrant node and are "
            "never skipped (start Docker, or leave the gate out on purpose with "
            "SKIP=model-matrix)",
        )
    return settings


def gate_model_matrix(ctx: Ctx) -> tuple[bool, str]:
    """``tests/models`` on the real GPU and a real Qdrant node.

    In a push, and in a release that names a base (``MODEL_MATRIX_BASE``), it runs only when the change touches ``MATRIX_INPUTS``;
    ``ONLY=model-matrix``, ``MODEL_MATRIX_FORCE=1`` or ``gate model-matrix`` with no base run it anyway.
    """
    judged = changes_to_judge(ctx)
    if judged is not None and not any(f.startswith(MATRIX_INPUTS) for f in judged[0]):
        raise Skip(
            f"{judged[1]} no file of the models or of the matrix "
            f"({', '.join(MATRIX_INPUTS)}); ONLY=model-matrix or MODEL_MATRIX_FORCE=1 runs it anyway",
        )
    return testing.check_tests(
        [*venv_tool("pytest"), "tests/models", *testing.PYTEST],
        env=qdrant_node(),
        timeout=MODEL_MATRIX_TIMEOUT_SECONDS,
    )
