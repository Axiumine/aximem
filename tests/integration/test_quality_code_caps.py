# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The code-caps gate measures each cap as documented: file, function, class, parameters and nesting.

Every case writes real Python files into a scratch Git repository (``git ls-files`` is what the checker reads) and reads what
the real ``scripts/check_code_caps.py`` measured. Nothing of the checker is replaced.
"""

import pytest

from scripts import check_code_caps
from tests.code_caps_support import (
    BLOCK_TEMPLATES,
    LINE,
    function,
    ifs,
    nested,
    put,
    scratch_repository,
    values,
)


@pytest.fixture(autouse=True)
def repo(tmp_path, monkeypatch):
    return scratch_repository(tmp_path, monkeypatch)


# --- the five caps -----------------------------------------------------------------------------


@pytest.mark.parametrize(("lines", "measured"), [(500, {}), (501, {"a.py::file::<module>": 501})])
def test_a_file_is_over_its_cap_at_501_lines_and_not_at_500(repo, lines, measured):
    put(repo, "a.py", "x = 1\n" * lines)

    assert values(repo) == measured


def test_a_file_without_a_final_newline_counts_its_last_line(repo):
    put(repo, "a.py", "x = 1\n" * 500 + "y = 2")

    assert values(repo) == {"a.py::file::<module>": 501}


def test_a_form_feed_inside_a_string_does_not_end_a_line(repo):
    put(repo, "a.py", 'x = "\\x0c"\n' + 'y = """\x0c\x0c\x0c"""\n' * 499)

    assert values(repo) == {}


@pytest.mark.parametrize(("length", "measured"), [(50, {}), (51, {"a.py::function::f": 51})])
def test_a_function_is_over_its_cap_at_51_lines_from_def_to_last_line(repo, length, measured):
    put(repo, "a.py", "@decorator\n@other\n" + function(length))

    assert values(repo) == measured  # a decorator line is not part of the function


def test_an_async_function_a_method_and_a_nested_function_are_each_measured_on_their_own(repo):
    run = "async def run():\n" + LINE * 51
    method = "class C:\n    def method(self):\n" + "        x = 1\n" * 51
    outer = "def outer():\n    def inner():\n" + "        x = 1\n" * 50
    put(repo, "a.py", run + method + outer)

    assert values(repo) == {
        "a.py::function::run": 52,
        "a.py::function::C.method": 52,
        "a.py::function::outer": 52,
        "a.py::function::outer.inner": 51,
    }


@pytest.mark.parametrize(("length", "measured"), [(300, {}), (301, {"a.py::class::C": 301})])
def test_a_class_is_over_its_cap_at_301_lines(repo, length, measured):
    put(repo, "a.py", "class C:\n" + LINE * (length - 1))

    assert values(repo) == measured


def test_a_nested_class_is_named_with_its_outer_class(repo):
    put(repo, "a.py", "class Outer:\n    class Inner:\n" + "        x = 1\n" * 300)

    assert values(repo) == {"a.py::class::Outer": 302, "a.py::class::Outer.Inner": 301}


@pytest.mark.parametrize(
    ("signature", "count"),
    [
        ("a, b, c, d", 0),
        ("a, b, c, d, e", 5),
        ("a, /, b, *args, c, **kw", 5),
        ("*, a, b, c, d, e", 5),
        ("a, b=1, *args, **kw", 0),
        ("a, b=1, *args, c=2, **kw", 5),
    ],
)
def test_every_parameter_counts_over_four_whatever_its_kind(repo, signature, count):
    put(repo, "a.py", f"def f({signature}):\n    pass\n")

    assert values(repo) == ({"a.py::params::f": count} if count else {})


@pytest.mark.parametrize(
    ("source", "count"),
    [
        ("class C:\n    def m(self, a, b, c, d):\n        pass\n", 0),
        ("class C:\n    def m(self, a, b, c, d, e):\n        pass\n", 5),
        ("class C:\n    @classmethod\n    def m(cls, a, b, c, d):\n        pass\n", 0),
        ("class C:\n    @classmethod\n    def m(cls, a, b, c, d, e):\n        pass\n", 5),
        ("def f(a, self, b, c, d):\n    pass\n", 5),
    ],
)
def test_a_leading_self_or_cls_is_not_counted_and_any_other_name_is(repo, source, count):
    put(repo, "a.py", source)

    assert sum(value for key, value in values(repo).items() if "::params::" in key) == count


@pytest.mark.parametrize("block", sorted(BLOCK_TEMPLATES))
def test_four_nested_blocks_are_allowed_and_five_are_not(repo, block):
    put(repo, "ok.py", nested(block, 4))
    put(repo, "bad.py", nested(block, 5))

    assert values(repo) == {"bad.py::nesting::f": 5}


def test_an_elif_chain_stays_on_the_level_of_its_if(repo):
    put(repo, "a.py", "def f(x):\n    if x == 0:\n        pass\n" + "    elif x == 1:\n        pass\n" * 9 + "    else:\n        pass\n")

    assert check_code_caps.nesting(check_code_caps.parse("a.py", (repo / "a.py").read_text(encoding="utf-8")).body[0]) == 1


def test_an_if_under_else_is_one_level_deeper_than_an_elif(repo):
    put(repo, "a.py", "def f(x):\n    if x:\n        pass\n    else:\n        if x:\n            pass\n")

    assert check_code_caps.nesting(check_code_caps.parse("a.py", (repo / "a.py").read_text(encoding="utf-8")).body[0]) == 2


def test_an_elif_chain_whose_branches_hold_blocks_is_measured_from_the_chain(repo):
    chain = "def f(x):\n    if x == 0:\n" + ifs(3, 2) + "    elif x == 1:\n" + ifs(3, 2) + "    else:\n" + ifs(4, 2)

    put(repo, "a.py", chain)

    assert values(repo) == {"a.py::nesting::f": 5}  # the else holds four ifs below the first level


def try_with(branch, depth):
    """A function whose try holds ``depth`` nested ifs in one of its branches and a ``pass`` in the others."""
    branches = dict.fromkeys(("body", "except", "else", "finally"), "        pass\n")
    branches[branch] = ifs(depth, 2)
    return (
        "def f(x):\n    try:\n" + branches["body"] + "    except E:\n" + branches["except"]
        + "    else:\n" + branches["else"] + "    finally:\n" + branches["finally"]
    )


@pytest.mark.parametrize("branch", ["body", "except", "else", "finally"])
def test_every_branch_of_a_try_is_one_level_below_the_try(repo, branch):
    put(repo, "ok.py", try_with(branch, 3))
    put(repo, "bad.py", try_with(branch, 4))

    assert values(repo) == {"bad.py::nesting::f": 5}


@pytest.mark.parametrize(
    ("inner", "measured"),
    [(4, {}), (5, {"a.py::nesting::outer.inner": 5}), (0, {})],
)
def test_a_nested_function_starts_its_own_count_and_adds_nothing_to_the_outer_one(repo, inner, measured):
    put(repo, "a.py", "def outer(x):\n" + ifs(4, 1, "def inner(y):\n" + ifs(inner, 6)))

    assert values(repo) == measured  # outer holds four ifs and a def


def test_a_class_in_a_function_starts_its_own_count_for_its_methods(repo):
    method = "class K:\n" + "    " * 6 + "def m(self):\n" + ifs(5, 7)
    put(repo, "a.py", "def outer(x):\n" + ifs(4, 1, method))

    assert values(repo) == {"a.py::nesting::outer.K.m": 5}


def test_a_definition_in_a_block_is_named_by_its_enclosing_definitions(repo):
    put(repo, "a.py", "if True:\n    class C:\n        def m(self):\n            def helper():\n" + "                x = 1\n" * 51)

    assert values(repo) == {"a.py::function::C.m.helper": 52, "a.py::function::C.m": 53}


@pytest.mark.parametrize(("first", "second"), [(60, 55), (55, 60), (55, 55)])
def test_two_definitions_of_one_name_keep_the_larger_value(repo, first, second):
    getter = "    @property\n    def p(self):\n" + "        x = 1\n" * first
    setter = "    @p.setter\n    def p(self, v):\n" + "        x = 1\n" * second
    put(repo, "a.py", "class C:\n" + getter + setter)

    assert values(repo) == {"a.py::function::C.p": max(first, second) + 1}
