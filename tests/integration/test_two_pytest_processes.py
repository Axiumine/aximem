# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""``tests`` and ``tests-fast`` run two pytest processes that select every test once; the parallel one never holds the GPU.

The tests that ask for the TensorRT engines or a Qdrant node are marked when pytest collects them; the gates run the marked
tests in one process on the real hardware and the others on xdist workers that cannot see it. Stand-ins for pytest record
the commands, so nothing here starts a suite.
"""

import itertools
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from _pytest.mark.expression import Expression

from scripts.quality import core, testing
from tests import hardware_markers
from tests.gpu_preflight import environment_outside_mutmut

ROOT = Path(__file__).resolve().parents[2]


class FakeItem:
    """What ``mark_hardware`` reads and writes of a collected test."""

    def __init__(self, *fixtures: str, marked: tuple[str, ...] = ()) -> None:
        self.fixturenames = list(fixtures)
        self.markers = list(marked)

    def add_marker(self, name: str) -> None:
        self.markers.append(name)

    def get_closest_marker(self, name: str):
        return SimpleNamespace(name=name) if name in self.markers else None


@pytest.mark.parametrize("fixture", sorted(hardware_markers.GPU_FIXTURES))
def test_a_test_that_asks_for_an_engine_is_marked_gpu(fixture):
    item = FakeItem("tmp_path", fixture)

    hardware_markers.mark_hardware([item])

    assert item.markers == ["gpu"]
    assert hardware_markers.needs_hardware(item)


@pytest.mark.parametrize("fixture", sorted(hardware_markers.QDRANT_FIXTURES))
def test_a_test_that_asks_for_a_qdrant_node_is_marked_qdrant(fixture):
    item = FakeItem("tmp_path", fixture)

    hardware_markers.mark_hardware([item])

    assert item.markers == ["qdrant"]
    assert hardware_markers.needs_hardware(item)


def test_a_test_that_asks_for_both_is_marked_with_both_and_one_that_asks_for_neither_with_none():
    both, neither = FakeItem("qdrant_stack", "tensorrt_embedder"), FakeItem("tmp_path", "monkeypatch")

    hardware_markers.mark_hardware([both, neither])

    assert sorted(both.markers) == ["gpu", "qdrant"]
    assert neither.markers == []
    assert not hardware_markers.needs_hardware(neither)


def test_a_test_marked_by_hand_needs_hardware_whatever_its_fixtures_say():
    item = FakeItem("tmp_path", marked=("gpu",))

    hardware_markers.mark_hardware([item])

    assert item.markers == ["gpu"]
    assert hardware_markers.needs_hardware(item)


def test_the_fixtures_that_start_the_engines_and_qdrant_are_the_ones_the_marker_module_names():
    """A fixture added to ``tests/conftest.py`` that builds the engines or starts Qdrant must be named in the marker module."""
    import ast

    tree = ast.parse((ROOT / "tests/conftest.py").read_text(encoding="utf-8"))
    session_fixtures = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for decorator in node.decorator_list:
                if "fixture" in ast.unparse(decorator) and "session" in ast.unparse(decorator):
                    session_fixtures.add(node.name)

    heavy = {name for name in session_fixtures if name.startswith(("tensorrt_", "xlmr_", "qdrant_"))}
    assert heavy <= hardware_markers.GPU_FIXTURES | hardware_markers.QDRANT_FIXTURES, heavy


@pytest.mark.parametrize("markers", [c for r in range(4) for c in itertools.combinations(("gpu", "qdrant", "cluster"), r)])
def test_every_test_is_in_exactly_one_of_the_two_selections_and_the_cluster_tests_in_none(markers):
    """The two ``-m`` expressions are each other's negation, apart from the cluster tests that the gates never run here."""
    heavy = Expression.compile(testing.HARDWARE_TESTS).evaluate(lambda name: name in markers)
    light = Expression.compile(testing.LIGHT_TESTS).evaluate(lambda name: name in markers)

    assert (heavy, light) == ((False, False) if "cluster" in markers else (bool(set(markers) - {"cluster"}), not markers))


def run_both(monkeypatch, *, coverage, allow_empty=False, codes=(0, 0), targets=("tests/integration",), extra=("-x",)):
    """``run_in_two_processes`` with stand-ins for the two pytest runs; returns the commands, their environments and the verdict."""
    calls = []

    def fake(argv, env, timeout, *, allow_empty):
        calls.append((argv, env, timeout, allow_empty))
        return (codes[0] if "-n" not in argv else codes[1]) == 0, f"output of {'light' if '-n' in argv else 'heavy'}"

    monkeypatch.setattr(testing, "run_half", fake)
    verdict = testing.run_in_two_processes(list(targets), list(extra), coverage=coverage, timeout=7, allow_empty=allow_empty)
    heavy = next(call for call in calls if "-n" not in call[0])
    light = next(call for call in calls if "-n" in call[0])
    return heavy, light, verdict


def test_the_tests_that_hold_the_hardware_run_in_order_on_the_real_gpu(monkeypatch):
    (argv, env, timeout, _), _, _ = run_both(monkeypatch, coverage=False)

    assert argv[argv.index("-m") + 1] == testing.HARDWARE_TESTS
    assert "-n" not in argv
    assert "-x" in argv
    assert "CUDA_VISIBLE_DEVICES" not in env
    assert timeout == 7


def test_the_other_tests_run_on_xdist_workers_that_cannot_see_the_gpu_or_docker(monkeypatch):
    _, (argv, env, _, _), _ = run_both(monkeypatch, coverage=False)

    assert argv[argv.index("-m") + 1] == testing.LIGHT_TESTS
    assert argv[argv.index("-n") + 1] == str(testing.light_workers())
    assert argv[argv.index("--dist") + 1] == "worksteal"
    assert "-x" in argv
    assert env["CUDA_VISIBLE_DEVICES"] == "-1"
    assert env["DOCKER_HOST"].startswith("unix:///nonexistent")


def test_both_processes_take_the_same_targets_and_options(monkeypatch):
    (heavy, _, _, _), (light, _, _, _), _ = run_both(monkeypatch, coverage=False, targets=("tests/integration", "tests/e2e"))

    for argv in (heavy, light):
        assert argv[argv.index("tests/integration"):argv.index("tests/e2e") + 1] == ["tests/integration", "tests/e2e"]
        assert "-p" in argv
        assert "no:cacheprovider" in argv


def test_without_coverage_no_process_measures_and_no_data_file_is_named(monkeypatch):
    (heavy, heavy_env, _, _), (light, light_env, _, _), _ = run_both(monkeypatch, coverage=False)

    assert "--cov" not in heavy + light
    assert "COVERAGE_FILE" not in heavy_env | light_env


def test_with_coverage_each_process_measures_into_a_data_file_of_its_own(monkeypatch):
    (heavy, heavy_env, _, _), (light, light_env, _, _), _ = run_both(monkeypatch, coverage=True)

    for argv in (heavy, light):
        assert "--cov" in argv
        assert "--cov-branch" in argv
        assert "--cov-append" not in argv
    assert heavy_env["COVERAGE_FILE"] == str(testing.coverage_file("tests"))
    assert light_env["COVERAGE_FILE"] == str(testing.coverage_file("tests-light"))
    assert heavy_env["COVERAGE_FILE"] != light_env["COVERAGE_FILE"]


def test_the_gate_passes_when_both_pass_and_says_nothing(monkeypatch):
    *_, verdict = run_both(monkeypatch, coverage=False)

    assert verdict == (True, "")


@pytest.mark.parametrize(("codes", "named", "silent"), [((1, 0), "GPU and Qdrant", "xdist"), ((0, 1), "xdist", "GPU and Qdrant")])
def test_a_failing_process_fails_the_gate_with_its_own_output_only(monkeypatch, codes, named, silent):
    *_, (ok, out) = run_both(monkeypatch, coverage=False, codes=codes)

    assert not ok
    assert named in out
    assert silent not in out


def test_both_processes_failing_report_both(monkeypatch):
    *_, (ok, out) = run_both(monkeypatch, coverage=False, codes=(1, 1))

    assert not ok
    assert "GPU and Qdrant" in out
    assert "xdist" in out


def test_the_gate_waits_for_the_other_process_when_one_fails(monkeypatch):
    """Both results are read before the verdict: a failure in one does not leave the other running behind the gate."""
    finished = []

    def fake(argv, env, timeout, *, allow_empty):
        finished.append("light" if "-n" in argv else "heavy")
        return "-n" not in argv, ""

    monkeypatch.setattr(testing, "run_half", fake)

    assert testing.run_in_two_processes(["tests/integration"], [], coverage=False, timeout=1)[0] is False
    assert sorted(finished) == ["heavy", "light"]


@pytest.mark.parametrize(("code", "allow_empty", "passes"), [
    (0, False, True), (1, False, False), (5, False, False), (5, True, True), (1, True, False), (2, True, False),
])
def test_a_selection_that_holds_no_test_passes_only_when_the_caller_allows_it(monkeypatch, code, allow_empty, passes):
    monkeypatch.setattr(testing, "run", lambda *a, **k: (code, "out"))

    assert testing.run_half(["pytest"], {}, 1, allow_empty=allow_empty) == (passes, "out")


def test_a_half_runs_without_the_git_hook_environment_and_with_its_own_variables(monkeypatch):
    seen = {}
    monkeypatch.setattr(testing, "run", lambda argv, **kwargs: seen.update(kwargs) or (0, ""))

    testing.run_half(["pytest"], {"COVERAGE_FILE": "x"}, 5, allow_empty=False)

    assert seen == {"env": {"COVERAGE_FILE": "x"}, "timeout": 5, "scrub_git": True}


def test_the_number_of_workers_is_the_number_of_cores_up_to_eight(monkeypatch):
    for cores, workers in [(None, 1), (1, 1), (4, 4), (8, 8), (32, 8)]:
        monkeypatch.setattr(os, "cpu_count", lambda cores=cores: cores)
        assert testing.light_workers() == workers


def test_the_tests_gate_erases_the_data_of_both_of_its_processes_first(monkeypatch):
    erased = []
    monkeypatch.setattr(testing, "run", lambda argv, **kwargs: erased.append(kwargs["env"]["COVERAGE_FILE"]) or (0, ""))
    monkeypatch.setattr(testing, "run_half", lambda *a, **k: (True, ""))

    assert testing.gate_tests(core.Ctx(stage="pre-push", files=None)) == (True, "")

    assert erased == [str(testing.coverage_file("tests")), str(testing.coverage_file("tests-light"))]


def test_the_fast_tests_gate_does_not_measure_coverage(monkeypatch):
    calls = []
    monkeypatch.setattr(testing, "run_half", lambda argv, env, timeout, *, allow_empty: calls.append((argv, env)) or (True, ""))

    assert testing.gate_tests_fast(core.Ctx(stage="pre-push", files=None)) == (True, "")

    assert len(calls) == 2
    assert all("--cov" not in argv and "COVERAGE_FILE" not in env for argv, env in calls)


def collect(tmp_path: Path, expression: str, *files: str, hide_gpu: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - a program of the test setup, run without a shell
        [sys.executable, "-m", "pytest", *files, "--collect-only", "-q", "-m", expression, "-p", "no:cacheprovider"],
        cwd=ROOT,
        env={**environment_outside_mutmut(), **({"CUDA_VISIBLE_DEVICES": "-1"} if hide_gpu else {})},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def test_a_run_of_the_unmarked_tests_is_not_stopped_for_a_gpu_it_does_not_use(tmp_path):
    """The preflight of the suite runs when a selected test holds the GPU or Qdrant, not otherwise."""
    selected = collect(tmp_path, testing.LIGHT_TESTS, "tests/integration/test_gpu_preflight.py", hide_gpu=True)

    assert selected.returncode == 0, selected.stdout + selected.stderr
    assert "test_one_worker_fits_on_this_card" not in selected.stdout  # it asks for the real card: marked gpu
    assert "test_a_machine_with_a_gpu_passes_the_preflight" not in selected.stdout
    assert "test_gpu_preflight.py::" in selected.stdout  # the file's tests that do not hold the card are still selected


def test_a_run_that_selects_a_marked_test_is_stopped_when_no_gpu_is_visible(tmp_path):
    selected = collect(tmp_path, "gpu", "tests/integration/test_gpu_preflight.py", hide_gpu=True)

    assert selected.returncode == 2, selected.stdout + selected.stderr
    assert "GPU preflight failed (no-gpu)" in selected.stdout + selected.stderr
