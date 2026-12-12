# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The mutation gate mutates the functions that a push changes: which, in real repositories, and what the gate says."""

import os
import subprocess

import pytest

from scripts.quality import changed_functions, core, testing

SEP = "\u01c1"  # the letter that mutmut puts around the class of a method

# Line numbers matter below: 3 is the constant, 6 to 8 `top` (7 is its docstring), 11 to 13 `decorated` (11 is its decorator),
# 16 to 20 `outer` (17 to 18 is the function inside it), 23 to 35 `Box` (26 to 27 `put`, 29 to 31 `make`, 33 to 35 `Inner`),
# 38 to 39 `fetch`
MODULE = '''import functools

LIMIT = 10


def top(a):
    """Say what it does."""
    return a + 1


@functools.cache
def decorated(a):
    return a


def outer(a):
    def inner(b):
        return b

    return inner(a)


class Box:
    size = 1

    def put(self, a):
        return a

    @staticmethod
    def make(a):
        return a

    class Inner:
        def deep(self):
            return 1


async def fetch(a):
    return a
'''


def _git(repo, *args):
    return subprocess.run(  # noqa: S603 - a program of the test setup, run without a shell
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", "-C", str(repo), *args],  # noqa: S607
        check=True, capture_output=True, text=True,
    ).stdout.strip()


@pytest.fixture(autouse=True)
def _a_gate_that_knows_nothing_of_the_environment_it_runs_in(monkeypatch):
    """Nothing of a Git hook, of the configuration of whoever runs the tests, or of a scope set by hand."""
    for name in [key for key in os.environ if key.startswith(("GIT_", "MUTATION_"))]:
        monkeypatch.delenv(name)
    monkeypatch.delenv("QUALITY_PUSH_REMOTE", raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A repository on ``work`` that holds ``app/mod.py`` and tracks ``axiumine/main``, which is the first commit."""
    _git(tmp_path, "init", "-q", "-b", "work")
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "mod.py").write_text(MODULE, encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "first")
    _git(tmp_path, "remote", "add", "axiumine", "/nonexistent/axiumine.git")
    _git(tmp_path, "update-ref", "refs/remotes/axiumine/main", "HEAD")
    _git(tmp_path, "config", "branch.work.remote", "axiumine")
    _git(tmp_path, "config", "branch.work.merge", "refs/heads/main")
    monkeypatch.setattr(core, "ROOT", tmp_path)
    return tmp_path


def _write(repo, path, text):
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(text, encoding="utf-8")


def _commit(repo):
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "change")


def _edit(repo, old, new, path="app/mod.py"):
    """Replace ``old`` (which the file holds once) and commit."""
    text = (repo / path).read_text(encoding="utf-8")
    assert text.count(old) == 1, old
    _write(repo, path, text.replace(old, new))
    _commit(repo)


def _targets(files=None):
    return testing.mutation_targets(core.Ctx(stage="pre-push", files=files))


def _pattern(name, module="app.mod"):
    return f"{module}.{name}__mutmut_*"


def test_a_line_edited_in_a_function_selects_that_function_and_no_other(repo):
    _edit(repo, "return a + 1", "return a + 2")

    assert _targets() == [_pattern("x_top")]


def test_a_line_added_in_the_docstring_of_a_function_selects_it(repo):
    _edit(repo, '"""Say what it does."""', '"""Say what it does.\n\n    And how.\n    """')

    assert _targets() == [_pattern("x_top")]


def test_a_line_edited_in_a_method_selects_the_method_under_the_name_that_mutmut_gives_it(repo):
    _edit(repo, "def put(self, a):\n        return a", "def put(self, a):\n        return a + 1")

    assert _targets() == [_pattern(f"x{SEP}Box{SEP}put")]


def test_a_line_edited_in_a_function_inside_a_function_selects_the_outer_one_that_mutmut_names(repo):
    _edit(repo, "return b", "return b + 1")

    assert _targets() == [_pattern("x_outer")]


def test_a_line_edited_in_an_async_function_selects_it(repo):
    _edit(repo, "async def fetch(a):\n    return a", "async def fetch(a):\n    return a + 1")

    assert _targets() == [_pattern("x_fetch")]


def test_a_decorator_edited_selects_the_function_it_decorates(repo):
    _edit(repo, "@functools.cache", "@functools.lru_cache")

    assert _targets() == [_pattern("x_decorated")]


def test_the_decorator_of_a_method_belongs_to_the_method(repo):
    _edit(repo, "@staticmethod", "@staticmethod  # kept")

    assert _targets() == [_pattern(f"x{SEP}Box{SEP}make")]


@pytest.mark.parametrize(("old", "new"), [
    ("LIMIT = 10", "LIMIT = 11"),
    ("import functools", "import functools\nimport os"),
    ("size = 1", "size = 2"),
    ("def deep(self):\n            return 1", "def deep(self):\n            return 2"),
])
def test_a_change_outside_the_functions_that_mutmut_mutates_selects_none_and_the_gate_skips_saying_why(repo, old, new):
    """A constant, an import, an attribute of a class, and a method of a class inside a class: mutmut mutates none of them."""
    _edit(repo, old, new)

    with pytest.raises(core.Skip, match=r"1 changed app/ modules, but no change touches a function"):
        _targets()


def test_a_skip_for_no_function_names_the_ways_to_mutate_more(repo):
    _edit(repo, "LIMIT = 10", "LIMIT = 11")

    with pytest.raises(core.Skip) as skip:
        _targets()

    assert "MUTATION_SCOPE=modules" in str(skip.value)
    assert "MUTATION_TARGETS" in str(skip.value)


def test_a_push_that_changes_no_app_module_still_skips_with_the_old_message(repo):
    _write(repo, "docs/page.md", "x\n")
    _commit(repo)

    with pytest.raises(core.Skip, match="no changed app/ modules"):
        _targets()


def test_a_function_that_is_deleted_selects_nothing_and_the_ones_around_it_are_left_alone(repo):
    _edit(repo, "@functools.cache\ndef decorated(a):\n    return a\n\n\n", "")

    with pytest.raises(core.Skip, match="no change touches a function"):
        _targets()


def test_lines_removed_from_inside_a_function_select_it(repo):
    _edit(repo, "    def inner(b):\n        return b\n\n", "")

    assert _targets() == [_pattern("x_outer")]


def test_a_new_file_selects_all_its_functions_in_the_order_of_the_file(repo):
    new = "def first():\n    return 1\n\n\nclass A:\n    def method(self):\n        return 2\n\n\ndef last():\n    pass\n"
    _write(repo, "app/new.py", new)
    _commit(repo)

    assert _targets() == [
        _pattern("x_first", "app.new"), _pattern(f"x{SEP}A{SEP}method", "app.new"), _pattern("x_last", "app.new"),
    ]


def test_the_functions_of_an_init_module_are_named_after_the_package(repo):
    _write(repo, "app/pkg/__init__.py", "def helper():\n    return 1\n")
    _commit(repo)

    assert _targets() == [_pattern("x_helper", "app.pkg")]


def test_several_hunks_of_one_function_select_it_once_and_hunks_of_two_files_both_count(repo):
    _write(repo, "app/other.py", "def only():\n    return 1\n")
    _commit(repo)
    _git(repo, "update-ref", "refs/remotes/axiumine/main", "HEAD")
    _edit(repo, "return a + 1", "return a + 2")
    _edit(repo, '"""Say what it does."""', '"""Say it."""')
    _edit(repo, "return 1", "return 2", path="app/other.py")

    assert _targets() == [_pattern("x_top"), _pattern("x_only", "app.other")]


def test_a_renamed_file_without_an_edit_selects_nothing(repo):
    _git(repo, "mv", "app/mod.py", "app/moved.py")
    _commit(repo)

    with pytest.raises(core.Skip, match="1 changed app/ modules, but no change touches a function"):
        _targets()


def test_a_renamed_file_selects_only_the_functions_that_its_edits_touch_under_its_new_name(repo):
    _git(repo, "mv", "app/mod.py", "app/moved.py")
    _edit(repo, "return a + 1", "return a + 2", path="app/moved.py")

    assert _targets() == [_pattern("x_top", "app.moved")]


def test_an_added_line_that_reads_like_a_header_does_not_move_the_hunks_after_it_to_another_file(repo):
    """The diff holds the line ``+++ app/other.py`` for an added line that reads ``++ app/other.py``."""
    _edit(repo, '"""Say what it does."""', '"""Say what it does.\n++ app/other.py\n-- x\n"""')
    _edit(repo, "return b", "return b + 1")

    assert _targets() == [_pattern("x_top"), _pattern("x_outer")]


def test_a_file_that_lost_its_last_newline_is_read_through_the_marker_that_git_adds(repo):
    _write(repo, "app/mod.py", MODULE.rstrip("\n"))
    _commit(repo)
    _git(repo, "update-ref", "refs/remotes/axiumine/main", "HEAD")
    _edit(repo, "async def fetch(a):\n    return a", "async def fetch(a):\n    return a + 1")

    assert _targets() == [_pattern("x_fetch")]


def test_a_line_added_just_before_a_function_or_just_after_it_does_not_touch_it(repo):
    _edit(repo, "\n\ndef top(a):", "\n# before\ndef top(a):")  # line 5, and the function starts at 6
    assert _targets_or_none() is None
    _edit(repo, "return a + 1\n", "return a + 1\n# after\n")  # the function ends at 8, the line is 9
    assert _targets_or_none() is None


def _targets_or_none():
    try:
        return _targets()
    except core.Skip:
        return None


@pytest.mark.parametrize(("hunk", "touched"), [
    ((5, 5), False),  # lines 5 to 9 end one line before the function that runs from 10 to 20 ...
    ((5, 6), True),  # ... 5 to 10 end on its first line
    ((20, 3), True),  # 20 to 22 start on its last line
    ((21, 3), False),  # 21 to 23 start one line after it
    ((12, 1), True),
    ((1, 99), True),
    ((10, 11), True),
    ((9, 0), False),  # lines removed between 9 and 10: before the function
    ((10, 0), True),  # between 10 and 11: inside
    ((19, 0), True),  # between 19 and 20: inside
    ((20, 0), False),  # after the last line
    ((0, 0), False),
])
def test_a_hunk_touches_a_function_by_its_first_and_last_line(hunk, touched):
    assert changed_functions.touches(10, 20, hunk) is touched


def test_a_function_of_one_line_is_touched_by_the_line_and_by_no_other():
    assert changed_functions.touches(7, 7, (7, 1))
    assert not changed_functions.touches(7, 7, (6, 1))
    assert not changed_functions.touches(7, 7, (8, 1))
    assert not changed_functions.touches(7, 7, (7, 0))  # lines removed after it


@pytest.mark.parametrize("broken", [
    pytest.param("def top(:\n", id="syntax"),
    pytest.param(b"x = '\xff'\n", id="not-utf-8"),
])
def test_a_changed_file_that_does_not_parse_fails_the_gate_and_is_named(repo, broken):
    (repo / "app" / "mod.py").write_bytes(broken if isinstance(broken, bytes) else broken.encode())
    _commit(repo)

    with pytest.raises(core.MissingToolError, match=r"app/mod\.py cannot be read as Python"):
        _targets()


def test_a_named_file_that_does_not_exist_fails_the_gate_and_is_named(repo):
    with pytest.raises(core.MissingToolError, match=r"app/gone\.py cannot be read as Python"):
        _targets(["app/gone.py"])


def test_git_that_cannot_make_the_diff_fails_the_gate_with_its_message_instead_of_reading_as_no_change(repo):
    _git(repo, "update-ref", "-d", "refs/remotes/axiumine/main")  # no upstream, no origin/main: the base is HEAD~1

    with pytest.raises(core.MissingToolError, match="git diff"):
        _targets()


def test_a_command_of_git_that_fails_raises_with_the_command_and_what_git_said(repo):
    with pytest.raises(core.MissingToolError, match="git rev-parse --verify nonexistent failed: fatal: Needed a single revision"):
        changed_functions.git_output("rev-parse", "--verify", "nonexistent")


def test_named_files_select_the_functions_they_changed_since_the_base_staged_or_not(repo):
    _edit(repo, "return a + 1", "return a + 2")
    _write(repo, "app/mod.py", (repo / "app" / "mod.py").read_text(encoding="utf-8").replace("return b", "return b + 1"))

    assert _targets(["app/mod.py"]) == [_pattern("x_top"), _pattern("x_outer")]


def test_a_named_file_that_has_no_change_selects_all_its_functions(repo):
    assert _targets(["app/mod.py"]) == [
        _pattern("x_top"), _pattern("x_decorated"), _pattern("x_outer"), _pattern(f"x{SEP}Box{SEP}put"),
        _pattern(f"x{SEP}Box{SEP}make"), _pattern("x_fetch"),
    ]


def test_named_files_that_are_not_app_modules_are_not_mutated(repo):
    _write(repo, "scripts/tool.py", "def tool():\n    return 1\n")
    _commit(repo)

    with pytest.raises(core.Skip, match="no changed app/ modules"):
        _targets(["scripts/tool.py", "tests/test_x.py"])


def test_the_scope_modules_selects_the_whole_module_whatever_the_change(repo, monkeypatch):
    _edit(repo, "LIMIT = 10", "LIMIT = 11")

    assert testing.mutation_scope() == "functions"

    monkeypatch.setenv("MUTATION_SCOPE", "modules")

    assert testing.mutation_scope() == "modules"
    assert _targets() == ["app.mod.*"]


def test_the_explicit_targets_win_over_both_scopes(repo, monkeypatch):
    _edit(repo, "return a + 1", "return a + 2")
    monkeypatch.setenv("MUTATION_TARGETS", "app.utils.* app.other.*")

    for scope in ("functions", "modules", "nonsense"):
        monkeypatch.setenv("MUTATION_SCOPE", scope)
        assert testing.mutation_scope() == "MUTATION_TARGETS"
        assert _targets() == ["app.utils.*", "app.other.*"]


def test_a_blank_scope_is_the_default_and_any_other_value_is_refused_naming_the_variable(repo, monkeypatch):
    monkeypatch.setenv("MUTATION_SCOPE", "")

    assert testing.mutation_scope() == "functions"

    monkeypatch.setenv("MUTATION_SCOPE", "module")

    with pytest.raises(ValueError, match="MUTATION_SCOPE='module'"):
        testing.mutation_scope()


def test_the_base_that_the_environment_names_replaces_the_one_of_the_branch(repo, monkeypatch):
    _edit(repo, "return a + 1", "return a + 2")
    _git(repo, "update-ref", "refs/remotes/axiumine/main", "HEAD")  # everything is pushed: nothing left to mutate
    first = _git(repo, "rev-list", "--max-parents=0", "HEAD")

    with pytest.raises(core.Skip, match="no changed app/ modules"):
        _targets()

    monkeypatch.setenv("MUTATION_BASE", first)

    assert testing.mutation_base() == first
    assert _targets() == [_pattern("x_top")]


def test_the_summary_of_a_scope_counts_its_patterns_in_the_words_of_the_scope():
    assert testing.scope_summary("functions", ["a", "b", "c"]) == "3 function patterns (scope: functions)"
    assert testing.scope_summary("modules", ["a"]) == "1 module patterns (scope: modules)"
    assert testing.scope_summary("MUTATION_TARGETS", ["a", "b"]) == "2 patterns (scope: MUTATION_TARGETS)"


def _gate(monkeypatch, listing, run_result=(0, "")):
    """The gate over a ``mutmut`` that answers ``run_result`` to a run and ``listing`` to the results; and the runs it started."""
    runs = []

    def fake_run(argv, **_kwargs):
        if "run" in argv:
            runs.append(argv[argv.index("run") + 3:])
            return run_result
        return 0, listing

    monkeypatch.setattr(testing, "run", fake_run)
    return testing.gate_mutation(core.Ctx(stage="pre-push", files=None)), runs


@pytest.fixture(autouse=True)
def _no_model_cache_of_the_user(tmp_path, monkeypatch):
    """A gate run mirrors the model cache of the data directory: these tests look at an empty one."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "user-data"))


def test_the_gate_gives_mutmut_one_pattern_per_changed_function_and_says_so(repo, monkeypatch, capsys):
    _edit(repo, "return a + 1", "return a + 2")

    (ok, out), runs = _gate(monkeypatch, "app.mod.x_top__mutmut_1: killed\n")

    assert (ok, out) == (True, "")
    assert runs == [[_pattern("x_top")]]
    assert "mutation: 1 function patterns (scope: functions)" in capsys.readouterr().out


def test_a_survivor_in_a_function_that_the_push_leaves_alone_no_longer_fails_it(repo, monkeypatch):
    _edit(repo, "return a + 1", "return a + 2")
    listing = (
        "app.mod.x_top__mutmut_1: killed\napp.mod.x_outer__mutmut_1: survived\n"
        f"app.mod.x{SEP}Box{SEP}put__mutmut_1: survived\n"
    )

    assert _gate(monkeypatch, listing)[0] == (True, "")


def test_a_survivor_in_a_changed_function_fails_the_gate_which_states_the_scope(repo, monkeypatch):
    _edit(repo, "return a + 1", "return a + 2")
    listing = "app.mod.x_top__mutmut_1: killed\napp.mod.x_top__mutmut_2: survived\napp.mod.x_outer__mutmut_1: survived\n"

    (ok, out), _ = _gate(monkeypatch, listing)

    assert not ok
    assert out.startswith("mutation: 1 function patterns (scope: functions)\n1 mutants not killed")
    assert "app.mod.x_top__mutmut_2: survived" in out
    assert "x_outer" not in out


def test_a_function_whose_name_starts_like_a_changed_one_is_not_targeted(repo, monkeypatch):
    _edit(repo, "return a + 1", "return a + 2")

    assert _gate(monkeypatch, "app.mod.x_top__mutmut_1: killed\napp.mod.x_top_more__mutmut_1: survived\n")[0] == (True, "")


def test_a_run_that_ran_out_of_time_says_how_many_functions_it_was_given(repo, monkeypatch):
    _edit(repo, "return a + 1", "return a + 2")

    (ok, out), _ = _gate(monkeypatch, "", run_result=(124, "timed out"))

    assert not ok
    assert "over 1 function patterns (scope: functions) and was stopped" in out


def test_a_run_that_could_not_start_says_the_scope_too(repo, monkeypatch):
    _edit(repo, "return a + 1", "return a + 2")

    (ok, out), _ = _gate(monkeypatch, "", run_result=(1, "failed to collect stats"))

    assert not ok
    assert "could not run the test suite over 1 function patterns (scope: functions) (exit 1)" in out


NOTHING_MATCHES = "AssertionError: Filtered for specific mutants, but nothing matches\n\nFilter: ('app.mod.x_decorated__mutmut_*',)"


def test_functions_that_mutmut_makes_no_mutant_of_skip_the_gate_instead_of_failing_it(repo, monkeypatch):
    _edit(repo, "@functools.cache", "@functools.lru_cache")

    with pytest.raises(core.Skip, match="makes no mutant of the 1 functions"):
        _gate(monkeypatch, "", run_result=(1, NOTHING_MATCHES))


def test_modules_and_named_patterns_that_match_no_mutant_still_fail_the_gate(repo, monkeypatch):
    _edit(repo, "@functools.cache", "@functools.lru_cache")
    monkeypatch.setenv("MUTATION_SCOPE", "modules")

    (ok, out), _ = _gate(monkeypatch, "", run_result=(1, NOTHING_MATCHES))

    assert not ok
    assert "could not run the test suite over 1 module patterns (scope: modules)" in out

    monkeypatch.setenv("MUTATION_TARGETS", "app.typo.*")

    (ok, out), _ = _gate(monkeypatch, "", run_result=(1, NOTHING_MATCHES))

    assert not ok
    assert "(scope: MUTATION_TARGETS)" in out


def test_an_unknown_scope_fails_the_gate_naming_the_variable_before_anything_runs(repo, monkeypatch):
    monkeypatch.setenv("MUTATION_SCOPE", "everything")
    monkeypatch.setattr(testing, "run", lambda *a, **k: pytest.fail("mutmut must not start"))

    ok, out = testing.gate_mutation(core.Ctx(stage="pre-push", files=None))

    assert not ok
    assert "MUTATION_SCOPE='everything'" in out
