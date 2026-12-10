# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""A mutant that mutmut books "suspicious": rerun alone, then checked with pytest itself, and never tolerated otherwise."""

import json

import pytest

from scripts.quality import core, testing


def _gate_with(monkeypatch, tmp_path, listings, pytest_exit=None, stats=None):
    """Run the gate over fake ``mutmut`` and ``pytest`` commands: the listings come one after the other, the other commands are logged."""
    monkeypatch.setenv("MUTATION_TARGETS", "app.utils.*")
    monkeypatch.delenv("MUTATION_MAX_SURVIVORS", raising=False)
    monkeypatch.setattr(core, "ROOT", tmp_path)
    if stats is not None:
        (tmp_path / "mutants").mkdir()
        (tmp_path / "mutants" / "mutmut-stats.json").write_text(json.dumps({"tests_by_mangled_function_name": stats}), encoding="utf-8")
    answers = iter(listings)
    commands = []

    def fake_run(argv, **kwargs):
        if "results" in argv:
            return 0, next(answers)
        commands.append((argv, kwargs))
        return (pytest_exit if "pytest" in argv[0] else 0), ""

    monkeypatch.setattr(testing, "run", fake_run)
    return testing.gate_mutation(core.Ctx(stage="manual", files=None)), commands


SUSPICIOUS = "x:\n    app.utils.a.x_f__mutmut_1: suspicious\n    app.utils.a.x_g__mutmut_2: killed\n"
KILLED = "x:\n    app.utils.a.x_f__mutmut_1: killed\n    app.utils.a.x_g__mutmut_2: killed\n"
MAPPED = {"app.utils.a.x_f": ["tests/integration/test_a.py::test_f", "tests/integration/test_a.py::test_g[1]"]}


def test_a_mutant_whose_worker_failed_is_run_once_more_alone_and_counts_as_killed_when_it_is_then(monkeypatch, tmp_path):
    result, commands = _gate_with(monkeypatch, tmp_path, [SUSPICIOUS, KILLED, KILLED])

    assert result == (True, "")
    mutmut_runs = [argv[argv.index("run") + 1:] for argv, _ in commands if "run" in argv]
    assert mutmut_runs[0][:2] == ["--max-children", str(testing.MUTATION_WORKERS)]
    assert mutmut_runs[1] == ["--max-children", "1", "app.utils.a.x_f__mutmut_1"]
    assert [kwargs["timeout"] for argv, kwargs in commands if "run" in argv][1] == testing.SUSPICIOUS_RERUN_SECONDS


def test_a_mutant_that_breaks_the_collection_of_the_tests_counts_as_seen_when_pytest_fails_on_it(monkeypatch, tmp_path):
    result, commands = _gate_with(monkeypatch, tmp_path, [SUSPICIOUS, SUSPICIOUS, SUSPICIOUS, SUSPICIOUS], pytest_exit=2, stats=MAPPED)

    assert result == (True, "")
    checks = [(argv, kwargs) for argv, kwargs in commands if "pytest" in argv[0]]
    assert len(checks) == 1
    argv, kwargs = checks[0]
    assert argv[1:] == ["tests/integration/test_a.py", "-x", "-q", "-p", "no:cacheprovider"]  # the file, not the id of the test
    assert kwargs["env"]["MUTANT_UNDER_TEST"] == "app.utils.a.x_f__mutmut_1"
    assert kwargs["cwd"] == tmp_path / "mutants"


@pytest.mark.parametrize(
    "exit_code", [0, 3, 4, 5, 124], ids=["the tests pass", "internal error", "usage error", "none collected", "timed out"],
)
def test_a_suspicious_mutant_stays_a_failure_unless_pytest_sees_it(monkeypatch, tmp_path, exit_code):
    result, _ = _gate_with(monkeypatch, tmp_path, [SUSPICIOUS, SUSPICIOUS, SUSPICIOUS, SUSPICIOUS], pytest_exit=exit_code, stats=MAPPED)

    assert result[0] is False
    assert "x_f__mutmut_1: suspicious" in result[1]


def test_a_suspicious_mutant_with_no_mapped_tests_or_no_statistics_stays_a_failure_and_no_pytest_is_started(monkeypatch, tmp_path):
    no_stats, commands = _gate_with(monkeypatch, tmp_path, [SUSPICIOUS, SUSPICIOUS, SUSPICIOUS, SUSPICIOUS], pytest_exit=1)

    assert no_stats[0] is False
    assert not [argv for argv, _ in commands if "pytest" in argv[0]]


def test_a_mutant_that_is_still_suspicious_and_one_that_survives_fail_the_gate(monkeypatch, tmp_path):
    both = "x:\n    app.utils.a.x_f__mutmut_1: suspicious\n    app.utils.a.x_g__mutmut_2: survived\n"

    stats = {**MAPPED, "app.utils.a.x_g": ["t::g"]}

    result, _ = _gate_with(monkeypatch, tmp_path, [both, both, both, both], pytest_exit=2, stats=stats)

    assert result[0] is False
    assert "1 mutants not killed" in result[1]
    assert "x_g__mutmut_2: survived" in result[1]


def test_no_mutant_is_run_again_when_none_is_suspicious_or_the_run_itself_failed(monkeypatch):
    monkeypatch.setenv("MUTATION_TARGETS", "app.utils.*")
    runs = []

    def fake_run(argv, **_):
        if "run" in argv:
            runs.append(argv)
            return 1, "failed to collect stats. runner returned 1"
        raise AssertionError("the results are not asked for when the run failed")

    monkeypatch.setattr(testing, "run", fake_run)
    ok, _ = testing.gate_mutation(core.Ctx(stage="manual", files=None))

    assert not ok
    assert len(runs) == 1
