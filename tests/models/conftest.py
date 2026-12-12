# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The model matrix runs every listed model on the real GPU and a real Qdrant node; without either the run ends, it never skips.

The tests of this directory are run by the ``model-matrix`` gate (``scripts/quality/model_matrix.py``), in one pytest process,
and they build the engines of the models themselves: no session fixture of ``tests/conftest.py`` loads the default pair, so
the GPU holds one model (two for a pair) at a time.
"""
from pathlib import Path

import pytest

from tests.gpu_preflight import require_gpu
from tests.qdrant_support import require_docker

HERE = Path(__file__).parent


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """Mark every test of the matrix as one that holds the GPU, then end the run when there is no GPU or no Docker.

    The hook sees every test of the session, so a run of the whole ``tests`` directory leaves the others as they are.
    """
    del config
    matrix = [item for item in items if item.path.is_relative_to(HERE)]
    for item in matrix:
        item.add_marker("gpu")
    if matrix:
        require_gpu()
        require_docker()
