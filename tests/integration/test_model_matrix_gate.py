# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The model-matrix gate: what a push or a release has to touch for it to run, what it runs, and that it never skips for want of a node.

The matrix (``tests/models``) loads every listed model on the GPU and runs pairs on a real Qdrant node, which takes long, so a push
or a release runs it only when it touches what the models depend on. A stand-in records the pytest runs; no GPU and no Docker daemon
is involved. A push is read from a stand-in for ``pushed_files``; a release is read from the ``git diff`` of a real scratch repository
(``MODEL_MATRIX_BASE``), and Docker is a real ``PATH`` lookup of a directory that holds a fake ``docker`` (or none).
"""
import ast
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.quality import cli, core, model_matrix, registry, testing

ROOT = Path(__file__).resolve().parents[2]


pytestmark = pytest.mark.real_gate_settings  # the gate reads the settings of the server itself; each test sets what it finds

URL = "http://qdrant.example.test:6333"
KEY = "k3y-that-must-never-be-printed-0123456789abcdef"
SERVER = {"AXIMEM_TEST_QDRANT_URL": URL, "AXIMEM_TEST_QDRANT_API_KEY": KEY}
GIT = shutil.which("git") or "/usr/bin/git"


def settings(monkeypatch, **found):
    """What the environment and the git-ignored ``.env`` hold of the settings of the server: the names of ``found`` and nothing else."""
    monkeypatch.setattr(testing, "load_dotenv_values", lambda names: {n: v for n, v in found.items() if n in names})


@pytest.fixture
def commands(monkeypatch):
    """The pytest runs that the gate starts (argv and keyword arguments), with no variable of the gate and no setting of a server set."""
    for name in ("ONLY", model_matrix.BASE_NAME, model_matrix.FORCE_NAME):
        monkeypatch.delenv(name, raising=False)
    settings(monkeypatch)  # no .env of whoever runs the test
    started = []
    monkeypatch.setattr(testing, "check_tests", lambda argv, **kwargs: started.append((argv, kwargs)) or (True, ""))
    return started


def run_gate(stage="manual"):
    """The result of the gate, or the reason when it leaves itself out."""
    try:
        return model_matrix.gate_model_matrix(core.Ctx(stage=stage, files=None))
    except core.Skip as why:
        return str(why)


@pytest.fixture
def ran(commands, monkeypatch):
    """The gate as a push runs it (the files of the push are set by each test), with a Docker daemon that answers."""
    monkeypatch.setattr(model_matrix, "docker_ready", lambda: True)

    def push(files, stage="pre-push"):
        monkeypatch.setattr(testing, "pushed_files", lambda: files)
        return run_gate(stage)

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


def test_the_push_is_read_from_the_diff_against_the_upstream_and_only_in_a_push(ran, monkeypatch):
    monkeypatch.setattr(testing, "pushed_files", lambda: pytest.fail("a gate run by hand reads no push"))

    assert model_matrix.gate_model_matrix(core.Ctx(stage="manual", files=None)) == (True, "")


def test_the_gate_is_registered_outside_the_stages_and_counts_one_process_on_the_gpu():
    staged = {name for groups in registry.STAGES.values() for group in groups for name in group}

    assert registry.GATES["model-matrix"][0] is model_matrix.gate_model_matrix
    assert "model-matrix" not in staged
    assert registry.GPU_PROCESSES["model-matrix"] == 1
    assert cli.gpu_gates(["ruff", "model-matrix"]) == ["model-matrix"]  # its run takes the machine-wide GPU lock


def test_the_suite_it_runs_ends_the_run_without_a_gpu_and_without_docker():
    tree = ast.parse((ROOT / "tests" / "models" / "conftest.py").read_text(encoding="utf-8"))
    (hook,) = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "pytest_collection_modifyitems"]
    called = {node.func.id for node in ast.walk(hook) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}

    assert {"require_gpu", "require_docker"} <= called


# The release path: ``MODEL_MATRIX_BASE`` is the commit of the previous release, and the gate reads ``git diff base HEAD`` of a
# real repository.


def _git(work, *args):
    done = subprocess.run(  # noqa: S603 - git with the arguments of the test setup, no shell
        [GIT, "-c", "user.name=t", "-c", "user.email=t@example.org", "-C", str(work), *args],
        check=True, capture_output=True, text=True,
    )
    return done.stdout.strip()


def _commit(work, *names):
    """A commit that touches the files ``names`` (an empty commit for none), and its hash."""
    for name in names:
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        with (work / name).open("a", encoding="utf-8") as handle:
            handle.write("line\n")
    _git(work, "add", "-A")
    _git(work, "commit", "-q", "--allow-empty", "-m", ", ".join(names) or "empty")
    return _git(work, "rev-parse", "HEAD")


@pytest.fixture
def work(tmp_path, monkeypatch):
    """A scratch repository that ``core.ROOT`` points at, so the gate runs its real ``git diff`` in it; one commit, the release."""
    for name in [key for key in os.environ if key.startswith("GIT_")]:
        monkeypatch.delenv(name)  # a hook exports GIT_DIR and the like: they would send the gate's git to the real repository
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)  # nor the configuration of whoever runs the test: gpgsign would sign these
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    path = tmp_path / "work"
    path.mkdir()
    _git(path, "init", "-q", "-b", "main")
    _commit(path, "README.md", "app/repositories/embeddings/tensorrt_embedder.py", "uv.lock")
    monkeypatch.setattr(core, "ROOT", path)
    return path


@pytest.fixture
def release(work, commands, monkeypatch):
    """The gate as the job ``gpu-model-matrix`` runs it: the previous release as its base, and the node of the job as its server.

    ``base`` is the commit of the release, ``commit(*names)`` adds a commit that touches files, ``commands`` are the pytest runs.
    """
    settings(monkeypatch, **SERVER)  # the runner has no Docker: the step before the gate wrote these two variables
    base = _git(work, "rev-parse", "HEAD")
    monkeypatch.setenv(model_matrix.BASE_NAME, base)
    return SimpleNamespace(base=base, commands=commands, work=work, commit=lambda *names: _commit(work, *names))


@pytest.mark.parametrize("touched", [
    "app/repositories/embeddings/supported_models.py", "app/config/settings.py", "tests/fixtures/models/BAAI--bge-m3.json",
    "tests/models/support.py", "scripts/quality/model_matrix.py", "pyproject.toml", "uv.lock",
])
def test_a_release_whose_commits_touch_the_models_runs_the_matrix(release, touched):
    release.commit("docs/a.md")
    release.commit(touched, "README.md")
    release.commit("docs/b.md")

    assert run_gate() == (True, "")

    [(argv, _)] = release.commands
    assert argv[argv.index("tests/models"):] == ["tests/models", "-q", "-p", "no:cacheprovider"]


@pytest.mark.parametrize("names", [
    [], ["docs/a.md"], ["app/services/memory_service.py", "tests/integration/test_x.py"], ["scripts/quality/testing.py"],
    ["tests/models_notes.md"],
])
def test_a_release_whose_commits_touch_nothing_of_the_models_leaves_the_matrix_out_and_says_why(release, names):
    release.commit(*names)
    release.commit("docs/b.md")

    why = run_gate()

    assert isinstance(why, str)
    assert f"the changes since {release.base[:12]} touch no file of the models or of the matrix" in why
    assert "app/repositories/embeddings/" in why
    assert "ONLY=model-matrix or MODEL_MATRIX_FORCE=1 runs it anyway" in why
    assert release.commands == []


def test_what_changed_before_the_previous_release_does_not_count(work, commands, monkeypatch):
    monkeypatch.setattr(model_matrix, "docker_ready", lambda: True)
    _commit(work, "pyproject.toml")  # before the release
    monkeypatch.setenv(model_matrix.BASE_NAME, _commit(work, "docs/a.md"))
    _commit(work, "docs/b.md")

    assert "touch no file of the models" in run_gate()
    assert commands == []


def test_a_file_of_the_models_that_the_release_changed_and_changed_back_is_no_change(release):
    path = release.work / "uv.lock"
    before = path.read_bytes()
    release.commit("uv.lock")
    path.write_bytes(before)
    _git(release.work, "commit", "-q", "-am", "back")

    assert "touch no file of the models" in run_gate()  # the diff of the two trees, not the list of the commits
    assert release.commands == []


@pytest.mark.parametrize("base", ["", "   "])
def test_a_release_with_no_earlier_release_has_no_base_and_runs_the_matrix(work, commands, monkeypatch, base):
    """The first release: ``previous-release.sh`` sets nothing, and a release that cannot say what changed runs everything."""
    monkeypatch.setattr(model_matrix, "docker_ready", lambda: True)
    monkeypatch.setenv(model_matrix.BASE_NAME, base)
    _commit(work, "docs/a.md")

    assert run_gate() == (True, "")
    assert len(commands) == 1


def test_the_force_switch_runs_the_matrix_whatever_the_release_changed(release, monkeypatch):
    monkeypatch.setenv(model_matrix.FORCE_NAME, "1")
    release.commit("docs/a.md")

    assert run_gate() == (True, "")
    assert len(release.commands) == 1


@pytest.mark.parametrize("force", ["0", "", "true", "yes", "11", " 1"])
def test_only_the_value_one_forces_it_and_a_tag_push_sets_zero(release, monkeypatch, force):
    monkeypatch.setenv(model_matrix.FORCE_NAME, force)
    release.commit("docs/a.md")

    assert "touch no file of the models" in run_gate()
    assert release.commands == []


def test_naming_the_gate_runs_it_whatever_the_release_changed(release, monkeypatch):
    monkeypatch.setenv("ONLY", "tests, model-matrix")
    release.commit("docs/a.md")

    assert run_gate() == (True, "")
    assert len(release.commands) == 1


def test_a_base_that_is_no_commit_fails_the_gate_with_the_cause_and_not_with_an_empty_answer(release, monkeypatch):
    monkeypatch.setenv(model_matrix.BASE_NAME, "0" * 40)

    with pytest.raises(core.MissingToolError, match=r"git diff --name-only 0{40} HEAD failed"):
        run_gate()
    assert release.commands == []


def test_in_a_push_the_push_is_what_counts_and_the_release_base_is_not_read(release, monkeypatch):
    release.commit("uv.lock")  # a release since its base would run the matrix
    monkeypatch.setattr(testing, "pushed_files", lambda: ["docs/a.md"])

    assert "the push touches no file of the models" in run_gate(stage="pre-push")
    assert release.commands == []


# Where the Qdrant node comes from. ``PATH`` holds git and, as the case may be, a ``docker`` that answers, one that fails, or none.


@pytest.fixture
def path_with(tmp_path, monkeypatch):
    """Set ``PATH`` to one directory that holds git, and a fake ``docker`` that exits with the code given (``None``: no docker)."""
    def install(docker_exit):
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir(exist_ok=True)
        if not (bin_dir / "git").exists():
            (bin_dir / "git").symlink_to(GIT)
        if docker_exit is not None:
            fake = bin_dir / "docker"
            fake.write_text(f"#!/bin/sh\nexit {docker_exit}\n", encoding="utf-8")
            fake.chmod(0o755)
        monkeypatch.setenv("PATH", str(bin_dir))
        assert (shutil.which("docker") is not None) == (docker_exit is not None)

    return install


@pytest.mark.parametrize("docker_exit", [None, 1])
def test_with_no_server_and_no_docker_that_answers_the_gate_fails_with_the_cause_instead_of_skipping(
    release, path_with, monkeypatch, docker_exit,
):
    path_with(docker_exit)
    settings(monkeypatch)
    release.commit("uv.lock")

    with pytest.raises(core.MissingToolError, match=r"no Docker daemon answers.*never skipped.*SKIP=model-matrix"):
        run_gate()
    assert release.commands == []


def test_with_a_docker_that_answers_and_no_server_the_suite_starts_its_own_node(release, path_with, monkeypatch):
    path_with(0)
    settings(monkeypatch)
    release.commit("uv.lock")

    assert run_gate() == (True, "")

    [(_, kwargs)] = release.commands
    assert kwargs["env"] == {"AXIMEM_TEST_QDRANT_URL": "", "AXIMEM_TEST_QDRANT_API_KEY": ""}


@pytest.mark.parametrize("docker_exit", [None, 1, 0])
def test_a_server_that_already_runs_needs_no_docker_and_is_handed_to_pytest(release, path_with, monkeypatch, docker_exit):
    """The runner has no Docker: its job starts a node of its own and the gate learns of it by these two variables."""
    path_with(docker_exit)
    settings(monkeypatch, **SERVER)
    release.commit("uv.lock")

    assert run_gate() == (True, "")

    [(_, kwargs)] = release.commands
    assert kwargs["env"] == SERVER


def test_a_server_without_its_key_fails_with_the_missing_setting_and_not_with_docker(release, path_with, monkeypatch):
    path_with(None)
    settings(monkeypatch, AXIMEM_TEST_QDRANT_URL=URL)
    release.commit("uv.lock")

    with pytest.raises(core.MissingToolError, match="AXIMEM_TEST_QDRANT_API_KEY is not set") as raised:
        run_gate()
    assert "Docker daemon" not in str(raised.value)
    assert release.commands == []


def test_a_gate_that_leaves_itself_out_asks_nothing_of_docker_or_of_the_server(release, path_with, monkeypatch):
    path_with(None)
    monkeypatch.setattr(testing, "qdrant_environment", lambda: pytest.fail("a gate that does not run starts no node"))
    release.commit("docs/a.md")

    assert "touch no file of the models" in run_gate()
    assert release.commands == []
