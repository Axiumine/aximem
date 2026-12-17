# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The code-caps gate holds a baseline that only goes down: new and grown violations fail, an update refuses growth.

The cases run the real ``scripts/check_code_caps.py`` (as a module, as a command and as the gate of ``scripts.quality``) on
scratch Git repositories whose files they write. Nothing of the checker is replaced.
"""

import json
import subprocess
import sys

import pytest

from scripts import check_code_caps
from scripts.quality import cli, core, registry, static
from tests.code_caps_support import (
    BASELINE,
    SCRIPT,
    baseline_of,
    function,
    put,
    run,
    scratch_repository,
    values,
)


@pytest.fixture(autouse=True)
def repo(tmp_path, monkeypatch):
    return scratch_repository(tmp_path, monkeypatch)


# --- what is measured --------------------------------------------------------------------------


def test_only_tracked_python_files_are_measured_and_the_generated_version_file_is_not(repo):
    put(repo, "a.py", "x = 1\n" * 501)
    put(repo, "app/_version.py", "x = 1\n" * 501)
    put(repo, "notes.md", "x = 1\n" * 501)
    put(repo, "untracked.py", "x = 1\n" * 501, track=False)

    assert values(repo) == {"a.py::file::<module>": 501}


def test_a_tracked_file_that_is_gone_from_the_tree_is_left_out(repo):
    put(repo, "gone.py", "x = 1\n" * 501).unlink()

    assert values(repo) == {}


def test_a_file_that_does_not_parse_fails_the_run_and_is_named(repo):
    put(repo, "broken.py", "def f(:\n")

    code, out = run(repo)

    assert code == 1
    assert "broken.py cannot be parsed" in out


def test_the_git_variables_of_a_hook_do_not_send_git_to_another_repository(repo, monkeypatch):
    put(repo, "a.py", "x = 1\n" * 501)
    monkeypatch.setenv("GIT_DIR", str(repo / "elsewhere"))
    monkeypatch.setenv("GIT_INDEX_FILE", str(repo / "elsewhere-index"))

    assert values(repo) == {"a.py::file::<module>": 501}


def test_a_directory_that_is_no_repository_fails_the_run_with_the_cause(tmp_path_factory):
    code, out = run(tmp_path_factory.mktemp("not-a-repository"))

    assert code == 1
    assert "git ls-files failed" in out


def test_a_machine_without_git_fails_the_run_with_the_cause(repo, monkeypatch):
    monkeypatch.setenv("PATH", str(repo / "no-such-directory"))

    code, out = run(repo)

    assert code == 1
    assert "git cannot be run" in out


# --- the ratchet -------------------------------------------------------------------------------


def test_a_tree_that_holds_its_baseline_passes_without_a_hint(repo):
    put(repo, "a.py", function(51))
    baseline_of(repo, {"a.py::function::f": 51})

    assert run(repo) == (0, "code-caps: ok, 1 violations, none new or grown\n")


def test_a_tree_with_no_violation_and_an_empty_baseline_passes(repo):
    put(repo, "a.py", function(10))
    baseline_of(repo, {})

    assert run(repo) == (0, "code-caps: ok, 0 violations, none new or grown\n")


def test_a_new_violation_fails_and_the_line_names_it(repo):
    put(repo, "old.py", function(51))
    put(repo, "new.py", "\n" + function(52, "g"))
    baseline_of(repo, {"old.py::function::f": 51})

    code, out = run(repo)

    assert code == 1
    assert out == "new.py:2: function g 52 > 50 (baseline none)\ncode-caps: FAILED, 1 offences (1 new, 0 grown)\n"


def test_a_violation_that_grew_fails_and_the_line_shows_the_baseline(repo):
    put(repo, "a.py", function(53))
    baseline_of(repo, {"a.py::function::f": 51})

    code, out = run(repo)

    assert code == 1
    assert out == "a.py:1: function f 53 > 50 (baseline 51)\ncode-caps: FAILED, 1 offences (0 new, 1 grown)\n"


def test_the_offences_are_listed_by_path_then_line_whatever_the_order_of_the_files(repo):
    put(repo, "z.py", function(51))
    put(repo, "b.py", "\n" * 5 + function(51, "late") + function(51, "later"))
    put(repo, "a.py", function(51))
    baseline_of(repo, {})

    out = run(repo)[1]

    assert [line.split(" ")[0] for line in out.splitlines()[:-1]] == ["a.py:1:", "b.py:6:", "b.py:57:", "z.py:1:"]


def test_a_violation_that_shrank_passes_and_the_run_says_the_baseline_can_be_tightened(repo):
    put(repo, "a.py", function(52))
    baseline_of(repo, {"a.py::function::f": 60})

    assert run(repo) == (0, "code-caps: ok, 1 violations, none new or grown\nbaseline can be tightened: run --update-baseline\n")


def test_a_violation_that_is_gone_passes_and_the_run_says_the_baseline_can_be_tightened(repo):
    put(repo, "a.py", function(10))
    baseline_of(repo, {"a.py::function::f": 60, "deleted.py::file::<module>": 800})

    code, out = run(repo)

    assert code == 0
    assert out.endswith("baseline can be tightened: run --update-baseline\n")


def test_a_missing_baseline_fails_and_says_how_to_make_it(repo):
    put(repo, "a.py", function(10))

    code, out = run(repo)

    assert code == 1
    assert out == f"code-caps: {BASELINE} is missing: run --update-baseline --allow-growth\n"


@pytest.mark.parametrize("text", ["not json", "[1, 2]", '{"a.py::file::<module>": "501"}', '{"a.py::file::<module>": true}'])
def test_a_baseline_that_is_not_an_object_of_integers_fails(repo, text):
    put(repo, "a.py", function(10))
    (repo / BASELINE).write_text(text, encoding="utf-8")

    code, out = run(repo)

    assert code == 1
    assert BASELINE in out


# --- the baseline only goes down ---------------------------------------------------------------


def test_the_first_baseline_needs_allow_growth_and_is_sorted_with_two_space_indent_and_a_final_newline(repo):
    put(repo, "b.py", function(51))
    put(repo, "a.py", "x = 1\n" * 501)

    code, out = run(repo, "--update-baseline")
    assert (code, (repo / BASELINE).exists()) == (1, False)
    assert "baseline not written, 2 entries would be added or grow (--allow-growth allows it)" in out

    assert run(repo, "--update-baseline", "--allow-growth") == (0, f"code-caps: wrote {BASELINE} with 2 entries\n")
    expected = {"a.py::file::<module>": 501, "b.py::function::f": 51}
    assert (repo / BASELINE).read_text(encoding="utf-8") == json.dumps(expected, indent=2, sort_keys=True) + "\n"
    assert run(repo)[0] == 0


def test_an_update_refuses_to_add_or_grow_an_entry_and_leaves_the_baseline_as_it_was(repo):
    put(repo, "a.py", function(55))
    put(repo, "new.py", function(51))
    baseline_of(repo, {"a.py::function::f": 52})
    before = (repo / BASELINE).read_bytes()

    code, out = run(repo, "--update-baseline")

    assert code == 1
    assert "a.py:1: function f 55 > 50 (baseline 52)" in out
    assert "new.py:1: function f 51 > 50 (baseline none)" in out
    assert (repo / BASELINE).read_bytes() == before


def test_an_update_with_allow_growth_adds_and_grows_entries(repo):
    put(repo, "a.py", function(55))
    put(repo, "new.py", function(51))
    baseline_of(repo, {"a.py::function::f": 52})

    assert run(repo, "--update-baseline", "--allow-growth")[0] == 0
    assert json.loads((repo / BASELINE).read_text(encoding="utf-8")) == {"a.py::function::f": 55, "new.py::function::f": 51}


def test_an_update_lowers_a_shrunk_entry_and_drops_a_fixed_one_without_allow_growth(repo):
    put(repo, "a.py", function(52))
    put(repo, "fixed.py", function(10))
    baseline_of(repo, {"a.py::function::f": 60, "fixed.py::function::f": 70})

    assert run(repo, "--update-baseline")[0] == 0
    assert json.loads((repo / BASELINE).read_text(encoding="utf-8")) == {"a.py::function::f": 52}
    assert run(repo) == (0, "code-caps: ok, 1 violations, none new or grown\n")  # nothing left to tighten


def test_a_baseline_that_is_not_a_valid_one_is_not_overwritten_by_an_update(repo):
    put(repo, "a.py", function(51))
    (repo / BASELINE).write_text("garbage", encoding="utf-8")

    assert run(repo, "--update-baseline", "--allow-growth")[0] == 1
    assert (repo / BASELINE).read_text(encoding="utf-8") == "garbage"


# --- the command line and the gate -------------------------------------------------------------


def test_the_script_runs_from_the_command_line_with_its_exit_code_and_output(repo):
    put(repo, "a.py", function(51))
    command = [sys.executable, str(SCRIPT), "--root", str(repo)]

    first = subprocess.run([*command, "--update-baseline", "--allow-growth"], capture_output=True, text=True, check=False)  # noqa: S603
    second = subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603
    put(repo, "a.py", function(52))
    third = subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603

    assert (first.returncode, second.returncode, third.returncode) == (0, 0, 1)
    assert "a.py:1: function f 52 > 50 (baseline 51)" in third.stdout


def test_main_prints_the_text_of_the_run_and_returns_its_exit_code(repo, capsys):
    put(repo, "a.py", function(51))
    baseline_of(repo, {})

    assert check_code_caps.main(["--root", str(repo)]) == 1
    assert "a.py:1: function f 51 > 50 (baseline none)" in capsys.readouterr().out


def test_allow_growth_alone_is_a_usage_error(repo, capsys):
    with pytest.raises(SystemExit) as stop:
        check_code_caps.main(["--root", str(repo), "--allow-growth"])

    assert stop.value.code == 2
    assert "--allow-growth goes with --update-baseline" in capsys.readouterr().err


def test_the_gate_passes_and_fails_with_the_text_of_the_run(repo, monkeypatch):
    monkeypatch.setattr(static, "ROOT", repo)
    monkeypatch.setattr(core, "ROOT", repo)
    put(repo, "a.py", function(51))
    baseline_of(repo, {"a.py::function::f": 51})

    assert cli.run_gate("code-caps", core.Ctx(stage="pre-push", files=None)).status == "PASS"

    put(repo, "a.py", function(52))
    failed = cli.run_gate("code-caps", core.Ctx(stage="pre-commit", files=["a.py"]))

    assert failed.status == "FAIL"
    assert "a.py:1: function f 52 > 50 (baseline 51)" in failed.output


def test_the_gate_is_a_static_gate_of_every_stage_and_a_markdown_only_change_cannot_fail_it():
    assert "code-caps" in registry.GATES
    assert registry.GATES["code-caps"][1].startswith("AST caps: file 500, function 50, class 300, params 4, nesting 4")
    for stage in ("pre-commit", "pre-push", "ci"):
        assert "code-caps" in registry.STAGES[stage][0], stage
    assert "code-caps" not in registry.DOCS_GATES
