# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""A push runs the cluster suite (Docker, three clusters, minutes) only when it touches what that suite sees.

The cluster suite covers no line of ``app/`` that ``tests`` do not cover (measured: ``tests`` and ``tests-light`` alone reach 100%),
so leaving it out of a push that touches none of its inputs lowers no coverage, and the gate says why it was left out.
Stand-ins record the runs; no Docker daemon and no repository is involved.
"""

import pytest

from scripts.quality import core, testing


@pytest.fixture
def ran(monkeypatch):
    """The commands the cluster gate hands to pytest, and the files the push changes (set by each test)."""
    monkeypatch.delenv("ONLY", raising=False)
    monkeypatch.setattr(testing, "docker_ready", lambda: True)
    monkeypatch.setattr(testing, "run", lambda *a, **k: (0, ""))
    commands = []
    monkeypatch.setattr(testing, "check_tests", lambda argv, **kwargs: commands.append(argv) or (True, ""))

    def push(files, stage="pre-push"):
        monkeypatch.setattr(testing, "pushed_files", lambda: files)
        try:
            return testing.gate_e2e_qdrant(core.Ctx(stage=stage, files=None))
        except core.Skip as why:
            return str(why)

    push.commands = commands
    return push


@pytest.mark.parametrize("touched", [
    "app/repositories/qdrant/memory_repository.py", "app/repositories/qdrant/schema.py", "tests/cluster/conftest.py",
    "tests/cluster/test_cluster_scans.py", "tests/qdrant_support.py", "tests/qdrant_guard.py", "pyproject.toml", "uv.lock",
    "scripts/quality/testing.py",
])
def test_a_push_that_touches_the_qdrant_layer_or_the_cluster_suite_runs_it(ran, touched):
    assert ran(["docs/a.md", touched, "README.md"]) == (True, "")
    assert [["tests/cluster" in command for command in ran.commands]] == [[True]]


@pytest.mark.parametrize("files", [
    ["docs/a.md"], ["app/services/memory_service.py", "tests/integration/test_x.py"], ["tests/e2e/test_x.py", "README.md"],
    ["app/repositories/embeddings/tensorrt_embedder.py"], ["tests/cluster_notes.md"], [],
])
def test_a_push_that_touches_none_of_them_leaves_it_out_and_says_why(ran, files):
    why = ran(files)

    assert isinstance(why, str)
    assert "the push touches no file of the Qdrant layer or of the cluster suite" in why
    assert "app/repositories/qdrant/" in why
    assert "ONLY=e2e-qdrant" in why
    assert ran.commands == []


def test_naming_the_gate_runs_it_whatever_the_push_holds(ran, monkeypatch):
    monkeypatch.setenv("ONLY", "tests, e2e-qdrant")

    assert ran(["docs/a.md"]) == (True, "")
    assert len(ran.commands) == 1


def test_a_gate_run_by_hand_runs_whatever_the_branch_holds(ran):
    assert ran(["docs/a.md"], stage="manual") == (True, "")
    assert len(ran.commands) == 1


def test_the_push_is_read_from_the_diff_against_the_upstream(monkeypatch):
    seen = []
    monkeypatch.setattr(testing, "base_ref", lambda: "axiumine/main")
    monkeypatch.setattr(testing, "git_lines", lambda *args, **kwargs: seen.append((args, kwargs)) or ["docs/a.md"])

    assert testing.pushed_files() == ["docs/a.md"]
    (args, kwargs), = seen
    assert "axiumine/main...HEAD" in args
    assert kwargs == {"strict": True}  # a failed diff fails the gate instead of reading as an empty push


def test_without_docker_a_push_that_needs_the_cluster_suite_still_fails(monkeypatch):
    monkeypatch.delenv("ONLY", raising=False)
    monkeypatch.setattr(testing, "docker_ready", lambda: False)
    monkeypatch.setattr(testing, "pushed_files", lambda: ["tests/cluster/conftest.py"])

    with pytest.raises(core.MissingToolError, match="no Docker daemon answers"):
        testing.gate_e2e_qdrant(core.Ctx(stage="pre-push", files=None))
