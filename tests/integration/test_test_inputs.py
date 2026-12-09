# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""A commit of documents alone runs the integration tests that read them, and the scan that finds them cannot miss a reader.

``scripts/quality/test_inputs.py`` selects the test files of ``tests/integration`` that read one of ``TEST_INPUTS`` (the
documents, the settings example, the release inputs, the workflows), so that ``tests-fast`` need not run the thousands of
tests that cannot tell. These tests plant each kind of reader in a small tree and check that it is selected, and check on
the real tree that every input has readers.
"""

from pathlib import Path

import pytest

from scripts.quality import test_inputs
from scripts.quality.testing import TEST_INPUTS

ROOT = Path(__file__).resolve().parents[2]
RELEASE_INPUT = next(entry for entry in TEST_INPUTS if entry.startswith("release-"))  # the tests of the sandbox read no such path


def tree(tmp_path: Path, files: dict[str, str]) -> Path:
    """A repository of stand-in test files: ``{path: source}``."""
    for name, source in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    return tmp_path


def chosen(tmp_path: Path, files: dict[str, str], *entries: str) -> list[str]:
    return sorted(Path(p).name for p in test_inputs.readers(tree(tmp_path, files), entries or ["docs/"]))


@pytest.mark.parametrize(
    ("entry", "token"),
    [
        ("docs/", "docs"),
        ("README.md", "README"),
        ("CHANGELOG.md", "CHANGELOG"),
        (".env.example", ".env.example"),
        (RELEASE_INPUT, "release-superseded"),
        (".github/", ".github"),
    ],
)
def test_each_input_is_known_by_the_name_a_source_file_says_when_it_reads_it(entry, token):
    assert test_inputs.token_of(entry) == token


@pytest.mark.parametrize("entry", TEST_INPUTS)
def test_every_input_has_a_token_and_a_reader_in_the_real_tree(entry):
    assert test_inputs.token_of(entry)
    assert test_inputs.readers(ROOT, [entry]), f"no test of tests/integration reads {entry}: drop it from TEST_INPUTS"


def test_a_test_that_joins_the_name_of_a_directory_is_a_reader_of_that_directory(tmp_path):
    files = {
        "tests/integration/test_a.py": 'ROOT = Path(".")\ndef test_a():\n    (ROOT / "docs" / "x.md").read_text()\n',
        "tests/integration/test_b.py": "def test_b():\n    assert True\n",
    }

    assert chosen(tmp_path, files) == ["test_a.py"]


def test_a_test_that_builds_a_path_in_a_string_is_a_reader(tmp_path):
    files = {
        "tests/integration/test_a.py": 'def test_a(root, page):\n    open(f"{root}/docs/{page}")\n',
        "tests/integration/test_b.py": 'def test_b(root):\n    open(f"{root}/documentation/x")\n',
    }

    assert chosen(tmp_path, files) == ["test_a.py"]


def test_the_name_of_a_directory_inside_a_longer_word_is_not_a_reader(tmp_path):
    files = {"tests/integration/test_a.py": 'NAMES = ["documents", "docs_helper", "mydocs/x"]\n'}

    assert chosen(tmp_path, files) == []


@pytest.mark.parametrize("entry", TEST_INPUTS)
def test_a_test_that_names_an_input_is_a_reader_of_that_input_and_of_no_other(tmp_path, entry):
    files = {"tests/integration/test_a.py": f"def test_a(ROOT):\n    p = ROOT / {entry!r}\n"}

    assert chosen(tmp_path, files, entry) == ["test_a.py"]
    others = [other for other in TEST_INPUTS if other != entry]
    assert chosen(tmp_path, files, *others) == []


def test_a_test_that_imports_a_module_that_names_an_input_is_a_reader_to_any_depth(tmp_path):
    files = {
        "tests/__init__.py": "",
        "tests/support/__init__.py": "",
        "tests/support/world.py": 'CHANGELOG = "CHANGELOG.md"\n',
        "tests/support/middle.py": "from tests.support import world\n",
        "tests/integration/test_direct.py": "from tests.support import world\n",
        "tests/integration/test_deep.py": "from tests.support.middle import something\n",
        "tests/integration/test_module.py": "import tests.support.world\n",
        "tests/integration/test_none.py": "import os\n",
    }

    assert chosen(tmp_path, files, "CHANGELOG.md") == ["test_deep.py", "test_direct.py", "test_module.py"]


def test_a_test_that_imports_its_neighbour_by_a_relative_import_is_a_reader(tmp_path):
    files = {
        "tests/integration/__init__.py": "",
        "tests/integration/world_of_release.py": f"SUPERSEDED = {RELEASE_INPUT!r}\n",
        "tests/integration/test_a.py": "from .world_of_release import SUPERSEDED\n",
        "tests/integration/test_b.py": "from . import world_of_release\n",
        "tests/integration/test_c.py": "from . import test_none\n",
        "tests/integration/test_none.py": "x = 1\n",
    }

    assert chosen(tmp_path, files, RELEASE_INPUT) == ["test_a.py", "test_b.py"]


def test_a_conftest_that_names_an_input_makes_every_test_below_it_a_reader(tmp_path):
    files = {
        "tests/integration/conftest.py": 'README = "README.md"\n',
        "tests/integration/test_a.py": "x = 1\n",
        "tests/integration/sub/test_b.py": "x = 2\n",
    }

    assert chosen(tmp_path, files, "README.md") == ["test_a.py", "test_b.py"]


@pytest.mark.parametrize(
    "source",
    [
        "def test_a(tmp):\n    list(tmp.rglob('*'))\n",
        "import os\ndef test_a():\n    list(os.walk('.'))\n",
        "from tests.support import repo_files\ndef test_a():\n    repo_files()\n",
        "def test_a(run):\n    run(['git', 'ls-files'])\n",
        "def test_a(run):\n    run(['uv', 'build', '--wheel'])\n",
        "def test_a(run):\n    run(['git', 'archive', 'HEAD'])\n",
    ],
    ids=["rglob", "walk", "repo_files", "ls-files", "uv-build", "git-archive"],
)
def test_a_test_that_reads_a_whole_tree_is_a_reader_of_every_input(tmp_path, source):
    files = {"tests/integration/test_a.py": source, "tests/integration/test_b.py": "x = 1\n"}

    for entry in TEST_INPUTS:
        assert chosen(tmp_path, files, entry) == ["test_a.py"], entry


def test_a_command_word_alone_is_not_a_whole_tree_read(tmp_path):
    files = {"tests/integration/test_a.py": 'x = ["build", "archive"]\n'}

    assert chosen(tmp_path, files) == []


def test_only_the_integration_suite_is_scanned(tmp_path):
    files = {
        "tests/e2e/test_a.py": 'x = "docs"\n',
        "tests/architecture/test_b.py": 'x = "docs"\n',
        "tests/integration/test_c.py": 'x = "docs"\n',
        "tests/integration/helper.py": 'x = "docs"\n',
    }

    assert chosen(tmp_path, files) == ["test_c.py"]


def test_the_tests_that_read_the_documents_are_a_small_part_of_the_suite():
    """The point of the scan: a commit of documents runs a few dozen files, not the 300 of the suite."""
    suite = list((ROOT / "tests/integration").glob("test_*.py"))
    reading = test_inputs.readers(ROOT, TEST_INPUTS)

    assert 0 < len(reading) < len(suite) / 2
