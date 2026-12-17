# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The pre-push pipeline is the one place that runs the GPU, Docker and Qdrant gates, and it never passes by skipping.

Stage order, a failing gate refusing the push, a missing tool or daemon failing its gate instead of skipping it, and
the suites that the test gates run: all with stand-in gates or stand-in tools, so nothing here starts a server.
``test_pre_push_hook.py`` proves the Git side, and ``test_gpu_preflight.py`` and ``test_qdrant_preflight.py`` prove that
each suite ends its run without a GPU or without Docker.
"""

import ast
import os
import subprocess
import time
from pathlib import Path

import pytest

from scripts.quality import changes, cli, core, registry, security, static, testing
from tests import gpu_preflight

ROOT = Path(__file__).resolve().parents[2]
STATIC_GATES = [
    "ruff", "imports", "bandit", "semgrep", "vulture", "radon-cc", "radon-mi", "code-caps", "shellcheck", "actionlint", "reuse",
]
HOSTED_GATES = [*STATIC_GATES, "trivy", "malware", "vex", "mypy", "pylint", "architecture", "package", "wheel"]
DOCUMENTED_CARD_BYTES = 24 * 1024**3  # docs/gpu-models.md: an RTX PRO 4000 Blackwell
NEEDS_GPU_OR_DOCKER = {
    "snapshots", "tests-fast", "tests", "e2e-qdrant", "coverage", "memray", "model-matrix", "qodana", "mutation",
}


def _pre_push_order():
    return [name for group in registry.STAGES["pre-push"] for name in group]


def test_the_pre_push_pipeline_runs_the_cheap_gates_first():
    order = _pre_push_order()

    for cheap in HOSTED_GATES:
        assert order.index(cheap) < order.index("tests"), f"{cheap} should fail the push before the long suites start"
    assert registry.STAGES["pre-push"][0] == [*STATIC_GATES, "trivy", "malware", "vex"]
    assert len(order) == len(set(order))


def test_the_pre_push_pipeline_runs_each_gate_after_the_data_it_reads_and_mutation_last():
    groups = registry.STAGES["pre-push"]
    group_of = {name: number for number, group in enumerate(groups) for name in group}

    assert group_of["tests"] < group_of["coverage"] > group_of["e2e-qdrant"]  # coverage reads both data files
    assert group_of["coverage"] < group_of["mutation"]
    assert group_of["memray"] < group_of["mutation"]
    assert group_of["model-matrix"] < group_of["mutation"]
    assert group_of["qodana"] < group_of["mutation"]
    assert groups[-1] == ["mutation"]  # the one gate that runs for hours starts only when every other gate passed


def test_the_long_gates_that_need_no_gpu_run_beside_the_suites_instead_of_after_them():
    groups = registry.STAGES["pre-push"]

    (long_group,) = [group for group in groups if "tests" in group]
    assert {"tests", "e2e-qdrant", "qodana"} <= set(long_group)  # qodana is Docker and CPU, e2e-qdrant has its own nodes
    assert "coverage" not in long_group  # it reads what the two suites write, so it follows them


@pytest.mark.parametrize(("stage", "group"), [(stage, group) for stage, groups in registry.STAGES.items() for group in groups])
def test_the_gates_of_a_group_hold_no_more_engines_than_the_card_the_project_documents_has_room_for(stage, group):
    """A group runs its gates at the same time: every pytest process of it holds the embedder and the reranker on the GPU."""
    processes = sum(registry.GPU_PROCESSES.get(name, 0) for name in group)

    assert gpu_preflight.worker_budget_problem(DOCUMENTED_CARD_BYTES, max(processes, 1)) is None, (stage, group)


def test_every_gate_that_runs_pytest_on_the_models_is_counted_in_gpu_processes():
    runs_models = {"snapshots", "tests-fast", "tests", "e2e-qdrant", "memray", "model-matrix", "mutation"}

    assert set(registry.GPU_PROCESSES) == runs_models
    assert registry.GPU_PROCESSES["mutation"] == testing.MUTATION_WORKERS


def test_the_ci_stage_holds_the_gates_that_need_neither_a_gpu_nor_docker():
    ci = [name for group in registry.STAGES["ci"] for name in group]

    assert sorted(ci) == sorted(HOSTED_GATES)
    assert not set(ci) & NEEDS_GPU_OR_DOCKER
    assert registry.STAGES["ci"] == registry.STAGES["pre-push"][:2]


def test_the_pre_commit_stage_runs_the_cheap_local_gates_and_leaves_out_what_needs_the_network():
    pre_commit = [name for group in registry.STAGES["pre-commit"] for name in group]

    assert {*STATIC_GATES, "mypy", "pylint", "architecture", "package", "malware", "vex", "snapshots", "tests-fast"} == set(
        pre_commit,
    )
    assert registry.STAGES["pre-commit"][0] == STATIC_GATES
    assert not {"wheel", "trivy"} & set(pre_commit)  # these fetch from PyPI, NVIDIA's index and trivy's database
    # malware asks api.osv.dev as well, but its gate runs only when uv.lock or pyproject.toml is staged (see test_quality_malware_gate.py)


def test_every_gate_of_the_registry_is_in_a_stage_a_hook_runs():
    staged = {name for stage in ("pre-commit", "pre-push") for group in registry.STAGES[stage] for name in group}

    assert staged == set(registry.GATES)


@pytest.fixture(autouse=True)
def _a_push_of_code(monkeypatch):
    """The pipeline under test is the full one, whatever the branch that runs these tests changes."""
    monkeypatch.setattr(changes, "pushed_documents", list)


@pytest.mark.parametrize("failing", _pre_push_order())
def test_a_failing_gate_refuses_the_push_and_stops_the_gates_after_it(monkeypatch, failing):
    ran = []

    def gate(name):
        def run(_ctx):
            ran.append(name)
            return name != failing, f"{name} output"
        return run

    monkeypatch.setattr(registry, "GATES", {name: (gate(name), "") for name in _pre_push_order()})
    monkeypatch.delenv("SKIP", raising=False)
    monkeypatch.delenv("ONLY", raising=False)
    expected = []
    for group in registry.STAGES["pre-push"]:
        expected += group
        if failing in group:
            break

    assert cli.run_stage("pre-push") == 1
    assert sorted(ran) == sorted(expected)


def test_a_pipeline_whose_gates_all_pass_lets_the_push_through(monkeypatch):
    monkeypatch.setattr(registry, "GATES", {name: (lambda _ctx: (True, ""), "") for name in _pre_push_order()})
    monkeypatch.delenv("SKIP", raising=False)
    monkeypatch.delenv("ONLY", raising=False)

    assert cli.run_stage("pre-push") == 0


def _pre_push_with_the_real_mutation_gate(monkeypatch, tmp_path, changed, text="def now():\n    return 1\n"):
    """Every gate of the stage a stand-in that passes, except mutation: the real gate over a repository holding ``changed``."""
    gates = {name: (lambda _ctx: (True, ""), "") for name in _pre_push_order()}
    gates["mutation"] = (testing.gate_mutation, "")
    monkeypatch.setattr(registry, "GATES", gates)
    for variable in ("SKIP", "ONLY", "MUTATION_TARGETS", "MUTATION_SCOPE", "MUTATION_BASE", "MUTATION_MAX_SURVIVORS", "MUTATION_TIMEOUT_S"):
        monkeypatch.delenv(variable, raising=False)
    # nor the configuration of whoever runs the test: a global commit.gpgsign=true would sign these commits
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.delenv("QUALITY_PUSH_REMOTE", raising=False)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", "-C", str(tmp_path)]
    for argv in (["init", "-q", "-b", "work"], ["commit", "-q", "--allow-empty", "-m", "first"]):
        subprocess.run([*git, *argv], check=True, capture_output=True)  # noqa: S603 - a program of the test setup, run without a shell
    subprocess.run([*git, "remote", "add", "axiumine", "/nonexistent/axiumine.git"], check=True)  # noqa: S603 - a program of the test setup, run without a shell
    subprocess.run([*git, "update-ref", "refs/remotes/axiumine/main", "HEAD"], check=True)  # noqa: S603 - a program of the test setup, run without a shell
    subprocess.run([*git, "config", "branch.work.remote", "axiumine"], check=True)  # noqa: S603 - a program of the test setup, run without a shell
    subprocess.run([*git, "config", "branch.work.merge", "refs/heads/main"], check=True)  # noqa: S603 - a program of the test setup, run without a shell
    for name in changed:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    subprocess.run([*git, "add", "."], check=True)  # noqa: S603 - a program of the test setup, run without a shell
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "change"], check=True, capture_output=True)  # noqa: S603 - a program of the test setup, run without a shell
    monkeypatch.setattr(core, "ROOT", tmp_path)


def test_a_plain_pre_push_runs_mutation_on_the_app_functions_the_push_changes(monkeypatch, tmp_path, capsys):
    _pre_push_with_the_real_mutation_gate(monkeypatch, tmp_path, ["app/utils/clock.py", "docs/page.md"])
    mutmut = []

    def fake_run(argv, **_kwargs):
        if "run" in argv:
            mutmut.append(argv[argv.index("run"):])
            return 0, ""
        return 0, "app.utils.clock.x_now__mutmut_1: killed\n"  # `mutmut results --all true`

    monkeypatch.setattr(testing, "run", fake_run)

    assert cli.run_stage("pre-push") == 0

    assert mutmut == [["run", "--max-children", str(testing.MUTATION_WORKERS), "app.utils.clock.x_now__mutmut_*"]]  # the GPU holds a few
    out = capsys.readouterr().out
    assert "PASS  mutation" in out
    assert "opt-in" not in out
    assert "left out" not in out


def test_a_plain_pre_push_says_skip_for_mutation_when_a_changed_module_changes_no_function(monkeypatch, tmp_path, capsys):
    _pre_push_with_the_real_mutation_gate(monkeypatch, tmp_path, ["app/utils/clock.py"], text="LIMIT = 1\n")
    monkeypatch.setattr(testing, "run", lambda *a, **k: pytest.fail("mutmut must not start"))

    assert cli.run_stage("pre-push") == 0

    line = next(line for line in capsys.readouterr().out.splitlines() if "mutation" in line)
    assert line.lstrip().startswith("SKIP")
    assert "1 changed app/ modules, but no change touches a function" in line
    assert "MUTATION_SCOPE=modules" in line


def test_a_plain_pre_push_says_skip_for_mutation_only_when_no_app_module_changed(monkeypatch, tmp_path, capsys):
    _pre_push_with_the_real_mutation_gate(monkeypatch, tmp_path, ["docs/page.md", "tests/test_x.py"])
    monkeypatch.setattr(testing, "run", lambda *a, **k: pytest.fail("mutmut must not start"))

    assert cli.run_stage("pre-push") == 0

    line = next(line for line in capsys.readouterr().out.splitlines() if "mutation" in line)
    assert line.lstrip().startswith("SKIP")
    assert "no changed app/ modules" in line
    assert "MUTATION_TARGETS" in line


def test_a_missing_tool_fails_the_gate_instead_of_skipping_it(monkeypatch, capsys):
    def gate(_ctx):
        raise core.MissingToolError("docker is missing")

    monkeypatch.setattr(registry, "GATES", {"x": (gate, "")})
    monkeypatch.setattr(registry, "STAGES", {"pre-push": [["x"]]})
    monkeypatch.delenv("SKIP", raising=False)
    monkeypatch.delenv("ONLY", raising=False)

    result = cli.run_gate("x", core.Ctx(stage="pre-push", files=None))
    assert (result.status, result.output) == ("FAIL", "docker is missing")
    assert cli.run_stage("pre-push") == 1
    assert "docker is missing" in capsys.readouterr().out


@pytest.fixture
def cluster_inputs_pushed(monkeypatch):
    """The cluster gate runs in a push only when the push touches its inputs; these tests are about the gate, not the branch."""
    monkeypatch.setattr(testing, "pushed_files", lambda: ["tests/cluster/conftest.py"])


@pytest.mark.usefixtures("cluster_inputs_pushed")
def test_the_cluster_gate_fails_without_docker_instead_of_skipping(monkeypatch):
    monkeypatch.setattr(testing, "docker_ready", lambda: False)
    monkeypatch.setattr(testing, "check_tests", lambda *a, **k: pytest.fail("the cluster suite must not start"))

    result = cli.run_gate("e2e-qdrant", core.Ctx(stage="pre-push", files=None))

    assert result.status == "FAIL"
    assert "no Docker daemon answers" in result.output
    assert "SKIP=e2e-qdrant" in result.output


def test_trivy_fails_without_a_binary_and_without_docker_instead_of_skipping(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("TRIVY_BIN", raising=False)
    monkeypatch.setattr(security.shutil, "which", lambda _name: None)
    monkeypatch.setattr(security, "docker_ready", lambda: False)

    result = cli.run_gate("trivy", core.Ctx(stage="pre-push", files=None))

    assert result.status == "FAIL"
    assert "trivy is not installed" in result.output


def test_qodana_fails_without_its_cli_instead_of_skipping(monkeypatch):
    monkeypatch.setattr(security.shutil, "which", lambda _name: None)

    result = cli.run_gate("qodana", core.Ctx(stage="pre-push", files=None))

    assert result.status == "FAIL"
    assert "the qodana CLI is not installed" in result.output


def test_semgrep_fails_when_nothing_can_run_it_instead_of_skipping(monkeypatch):
    monkeypatch.setattr(static.shutil, "which", lambda _name: None)
    monkeypatch.setattr(static, "docker_ready", lambda: False)

    result = cli.run_gate("semgrep", core.Ctx(stage="pre-push", files=None))

    assert result.status == "FAIL"
    assert "semgrep is not installed" in result.output


def test_a_gate_with_nothing_to_look_at_still_skips(monkeypatch):
    result = cli.run_gate("architecture", core.Ctx(stage="pre-commit", files=["README.md"]))

    assert result.status == "SKIP"
    assert "no staged file that an architecture rule reads" in result.note


def _suites_of(gate, monkeypatch):
    """The paths that a test gate hands to pytest."""
    seen = []
    monkeypatch.setattr(testing, "docker_ready", lambda: True)
    monkeypatch.setattr(testing, "run", lambda *a, **k: (0, ""))
    for name in ("check", "check_tests"):
        monkeypatch.setattr(testing, name, lambda argv, **k: seen.append(argv) or (True, ""))
    monkeypatch.setattr(testing, "run_half", lambda argv, env, timeout, *, allow_empty: seen.append(argv) or (True, ""))
    gate(core.Ctx(stage="pre-push", files=None))
    return [word for word in seen[0] if word.startswith("tests/")]


def _conftest_calls(suite):
    """The names called by ``pytest_collection_modifyitems`` in the conftest of a suite."""
    tree = ast.parse((ROOT / suite / "conftest.py").read_text(encoding="utf-8"))
    (hook,) = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "pytest_collection_modifyitems"]
    return {node.func.id for node in ast.walk(hook) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}


@pytest.mark.usefixtures("cluster_inputs_pushed")
def test_the_gates_that_run_tests_run_only_suites_that_end_the_run_without_a_gpu_and_without_docker(monkeypatch):
    run_by = {
        "tests": _suites_of(testing.gate_tests, monkeypatch),
        "e2e-qdrant": _suites_of(testing.gate_e2e_qdrant, monkeypatch),
        "memray": _suites_of(testing.gate_memray, monkeypatch),
    }

    assert run_by == {
        "tests": ["tests/architecture", "tests/integration", "tests/e2e"],
        "e2e-qdrant": ["tests/cluster"],
        "memray": ["tests/e2e"],
    }
    for suite in ("tests/integration", "tests/e2e", "tests/cluster"):
        assert {"require_gpu", "require_docker"} <= _conftest_calls(suite), suite


def _data_file(monkeypatch, tmp_path, gate, mtime=None):
    """A coverage data file of ``gate`` under a stand-in root, as a finished pytest run leaves it."""
    monkeypatch.setattr(core, "ROOT", tmp_path)
    path = testing.coverage_file(gate)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("data", encoding="utf-8")
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def test_the_coverage_gate_combines_what_the_suites_wrote_and_demands_every_line_and_branch(monkeypatch, tmp_path):
    ran, seen = [], []
    monkeypatch.setattr(testing, "run", lambda argv, **k: ran.append((argv, k)) or (0, ""))
    monkeypatch.setattr(testing, "check", lambda argv, **k: seen.append((argv, k)) or (True, ""))
    tests_file = _data_file(monkeypatch, tmp_path, "tests")
    cluster_file = _data_file(monkeypatch, tmp_path, "e2e-qdrant")

    assert testing.gate_coverage(core.Ctx(stage="pre-push", files=None, started=time.time() - 3600)) == (True, "")

    (combine, combine_kwargs), = ran
    assert combine[combine.index("combine"):] == ["combine", "--keep", str(tests_file), str(cluster_file)]
    combined = str(tmp_path / ".coverage-data" / ".coverage")
    assert combine_kwargs["env"] == {"COVERAGE_FILE": combined}
    (report, report_kwargs), = seen
    assert report[report.index("report"):] == ["report", "--fail-under=100"]
    assert report_kwargs["env"] == {"COVERAGE_FILE": combined}


def test_the_coverage_gate_fails_when_a_combine_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(testing, "run", lambda *a, **k: (1, "Couldn't combine"))
    monkeypatch.setattr(testing, "check", lambda *a, **k: pytest.fail("nothing to report"))
    _data_file(monkeypatch, tmp_path, "tests")

    ok, out = testing.gate_coverage(core.Ctx(stage="pre-push", files=None))

    assert not ok
    assert "coverage combine failed (exit 1)" in out
    assert "Couldn't combine" in out


def test_the_coverage_gate_ignores_the_data_an_earlier_run_left_for_a_gate_that_did_not_run(monkeypatch, tmp_path):
    """SKIP=e2e-qdrant must not let last week's cluster run cover the code of today's tree."""
    ran = []
    monkeypatch.setattr(testing, "run", lambda argv, **k: ran.append(argv) or (0, ""))
    monkeypatch.setattr(testing, "check", lambda *a, **k: (True, ""))
    started = time.time() - 60
    tests_file = _data_file(monkeypatch, tmp_path, "tests", mtime=started + 30)
    _data_file(monkeypatch, tmp_path, "e2e-qdrant", mtime=started - 86400)

    assert testing.gate_coverage(core.Ctx(stage="pre-push", files=None, started=started)) == (True, "")

    assert ran[0][ran[0].index("combine"):] == ["combine", "--keep", str(tests_file)]


def test_the_coverage_gate_fails_with_nothing_from_this_run_and_says_what_was_old(monkeypatch, tmp_path):
    monkeypatch.setattr(testing, "run", lambda *a, **k: pytest.fail("nothing to combine"))
    monkeypatch.setattr(testing, "check", lambda *a, **k: pytest.fail("nothing to report"))
    started = time.time() - 60
    _data_file(monkeypatch, tmp_path, "tests", mtime=started - 5)

    ok, out = testing.gate_coverage(core.Ctx(stage="pre-push", files=None, started=started))

    assert not ok
    assert "no coverage data from this run" in out
    assert "the data of tests is from an earlier run" in out


def test_a_coverage_gate_run_by_hand_takes_the_data_there_is(monkeypatch, tmp_path):
    ran = []
    monkeypatch.setattr(testing, "run", lambda argv, **k: ran.append(argv) or (0, ""))
    monkeypatch.setattr(testing, "check", lambda *a, **k: (True, ""))
    tests_file = _data_file(monkeypatch, tmp_path, "tests", mtime=1)

    assert testing.gate_coverage(core.Ctx(stage="manual", files=None)) == (True, "")

    assert ran[0][ran[0].index("combine"):] == ["combine", "--keep", str(tests_file)]


def test_the_coverage_gate_fails_with_no_data_at_all(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "ROOT", tmp_path)

    ok, out = testing.gate_coverage(core.Ctx(stage="manual", files=None))

    assert not ok
    assert "no coverage data from this run" in out
    assert "`tests` and `e2e-qdrant` write it" in out


@pytest.mark.usefixtures("cluster_inputs_pushed")
def test_the_gates_that_run_side_by_side_write_their_coverage_to_files_of_their_own(monkeypatch):
    """Two pytest runs that appended to one data file would race; each process erases and fills a file that only it writes."""
    erased, collected = [], {}

    def fake_run(argv, **kwargs):
        if "erase" in argv:
            erased.append(kwargs["env"]["COVERAGE_FILE"])
            return 0, ""
        collected[tuple(argv)] = kwargs["env"]["COVERAGE_FILE"]
        return 0, ""

    monkeypatch.setattr(testing, "docker_ready", lambda: True)
    monkeypatch.setattr(testing, "run", fake_run)

    def fake_check(argv, **kwargs):
        collected[tuple(argv)] = kwargs["env"]["COVERAGE_FILE"]
        return True, ""

    monkeypatch.setattr(testing, "check_tests", fake_check)

    gates = {"tests": testing.gate_tests, "e2e-qdrant": testing.gate_e2e_qdrant}
    written = {}
    for name, gate in gates.items():
        erased.clear()
        collected.clear()
        gate(core.Ctx(stage="pre-push", files=None))
        assert all("--cov-append" not in argv for argv in collected)
        assert sorted(erased) == sorted(set(collected.values()))  # each erased what it then wrote, and nothing else
        written[name] = set(collected.values())
        assert all(Path(path).parent.parent.name == ".coverage-data" for path in written[name])
    assert not written["tests"] & written["e2e-qdrant"]
    assert len(written["tests"]) == 2  # the process on the GPU and the process of the xdist workers
    assert {Path(path).parent.name for path in written["tests"] | written["e2e-qdrant"]} == set(testing.COVERAGE_GATES)
    assert testing.coverage_file().parent == testing.coverage_file("tests").parent.parent  # [tool.coverage.run] data_file
