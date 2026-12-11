# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The model-matrix gate: what a push has to touch for it to run, what it runs, and that it never skips for want of Docker.

The matrix (``tests/models``) loads every listed model on the GPU and runs pairs on a real Qdrant node, which takes long, so a push
runs it only when it touches what the models depend on. Stand-ins record the runs; no GPU, no Docker daemon and no repository is
involved.
"""
import ast
from pathlib import Path

import pytest

from scripts.quality import cli, core, model_matrix, registry, testing

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def ran(monkeypatch):
    """The commands the gate hands to pytest, and the files the push changes (set by each test)."""
    monkeypatch.delenv("ONLY", raising=False)
    monkeypatch.setattr(model_matrix, "docker_ready", lambda: True)
    commands = []
    monkeypatch.setattr(
        testing, "check_tests", lambda argv, **kwargs: commands.append((argv, kwargs)) or (True, ""),
    )

    def push(files, stage="pre-push"):
        monkeypatch.setattr(testing, "pushed_files", lambda: files)
        try:
            return model_matrix.gate_model_matrix(core.Ctx(stage=stage, files=None))
        except core.Skip as why:
            return str(why)

    push.commands = commands
    return push


@pytest.mark.parametrize("touched", [
    "app/repositories/embeddings/tensorrt_embedder.py", "app/repositories/embeddings/supported_models.py",
    "app/repositories/embeddings/tensorrt_model.py", "app/config/settings.py", "app/utils/token_window.py",
    "tests/models/support.py", "tests/models/test_model_matrix_pairs.py", "tests/fixtures/models/BAAI--bge-small-en-v1.5.json",
    "tests/model_fixtures.py", "scripts/record_model_fixture.py", "scripts/model_reference.py", "scripts/model_matrix_texts.py",
    "scripts/quality/model_matrix.py", "pyproject.toml", "uv.lock",
])
def test_a_push_that_touches_the_models_or_the_matrix_runs_it(ran, touched):
    assert ran(["docs/a.md", touched, "README.md"]) == (True, "")

    [(argv, _)] = ran.commands
    assert argv[argv.index("tests/models"):] == ["tests/models", "-q", "-p", "no:cacheprovider"]


@pytest.mark.parametrize("files", [
    ["docs/a.md"], ["app/services/memory_service.py", "tests/integration/test_x.py"], ["tests/e2e/test_x.py", "README.md"],
    ["app/repositories/qdrant/memory_repository.py"], ["scripts/quality/testing.py"], ["tests/models_notes.md"], [],
])
def test_a_push_that_touches_none_of_them_leaves_it_out_and_says_why(ran, files):
    why = ran(files)

    assert isinstance(why, str)
    assert "the push touches no file of the models or of the matrix" in why
    assert "app/repositories/embeddings/" in why
    assert "ONLY=model-matrix" in why
    assert ran.commands == []


def test_naming_the_gate_runs_it_whatever_the_push_holds(ran, monkeypatch):
    monkeypatch.setenv("ONLY", "tests, model-matrix")

    assert ran(["docs/a.md"]) == (True, "")
    assert len(ran.commands) == 1


def test_a_gate_run_by_hand_runs_whatever_the_branch_holds(ran):
    assert ran(["docs/a.md"], stage="manual") == (True, "")
    assert len(ran.commands) == 1


def test_the_gate_gets_the_qdrant_settings_of_the_suites_and_the_time_of_the_other_test_gates(ran, monkeypatch):
    monkeypatch.setattr(testing, "qdrant_environment", lambda: {"AXIMEM_TEST_QDRANT_URL": "", "AXIMEM_TEST_QDRANT_API_KEY": ""})

    assert ran(["uv.lock"]) == (True, "")

    [(_, kwargs)] = ran.commands
    assert kwargs == {
        "env": {"AXIMEM_TEST_QDRANT_URL": "", "AXIMEM_TEST_QDRANT_API_KEY": ""},
        "timeout": model_matrix.MODEL_MATRIX_TIMEOUT_SECONDS,
    }
    assert model_matrix.MODEL_MATRIX_TIMEOUT_SECONDS == testing.TESTS_TIMEOUT_SECONDS


def test_without_a_docker_daemon_the_gate_fails_with_the_cause_instead_of_skipping(ran, monkeypatch):
    monkeypatch.setattr(model_matrix, "docker_ready", lambda: False)

    with pytest.raises(core.MissingToolError, match=r"no Docker daemon answers.*SKIP=model-matrix"):
        ran(["uv.lock"])
    assert ran.commands == []


def test_the_push_is_read_from_the_diff_against_the_upstream_and_only_in_a_push(ran, monkeypatch):
    monkeypatch.setattr(testing, "pushed_files", lambda: pytest.fail("a gate run by hand reads no push"))

    assert model_matrix.gate_model_matrix(core.Ctx(stage="manual", files=None)) == (True, "")


def test_the_gate_is_registered_in_the_pre_push_stage_alone_and_counts_one_process_on_the_gpu():
    pre_commit = {name for group in registry.STAGES["pre-commit"] for name in group}
    pre_push = [name for group in registry.STAGES["pre-push"] for name in group]

    assert registry.GATES["model-matrix"][0] is model_matrix.gate_model_matrix
    assert "model-matrix" not in pre_commit
    assert pre_push.count("model-matrix") == 1
    assert registry.GPU_PROCESSES["model-matrix"] == 1
    assert cli.gpu_gates(["ruff", "model-matrix"]) == ["model-matrix"]  # its group takes the machine-wide GPU lock


def test_the_suite_it_runs_ends_the_run_without_a_gpu_and_without_docker():
    tree = ast.parse((ROOT / "tests" / "models" / "conftest.py").read_text(encoding="utf-8"))
    (hook,) = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "pytest_collection_modifyitems"]
    called = {node.func.id for node in ast.walk(hook) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}

    assert {"require_gpu", "require_docker"} <= called
