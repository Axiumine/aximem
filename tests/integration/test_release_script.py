# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""``scripts/release.sh`` on a scratch repository: a local bare repository as the remote and a ``gh`` that only records.

``prepare`` stamps the changelog on a release branch and opens the pull request; ``tag`` runs the two gates that no job of
``release.yml`` can run (Qodana, then the cluster suite), and only then tags the merged ``main``. Both refuse, with nothing
pushed, a checkout that is not the clean tip of the remote ``main``. The gates are a stand-in that records its calls
(``RELEASE_LOCAL_GATES_CMD``), so nothing here starts Qodana or Docker.
"""

import os
import shutil
import subprocess  # nosec B404 - git and bash with fixed argument lists, over a scratch repository
from pathlib import Path

import pytest

from scripts.release import notes

ROOT = Path(__file__).resolve().parents[2]
COPIED = ("scripts/release.sh", "scripts/lib/project.sh", "scripts/__init__.py", "scripts/release/__init__.py",
          "scripts/release/notes.py")
CHANGELOG = "# Changelog\n\n## [Unreleased]\n\n### Added\n\n- A new tool.\n\n## [v1.0.0] - 2026-10-01\n\n- old\n"
STAMPED = CHANGELOG.replace("## [Unreleased]\n", "## [Unreleased]\n\n## [v1.2.3] - 2026-12-01\n")  # what main holds after the merge


class Releases:
    def __init__(self, tmp_path):
        self.work, self.remote, self.gh_log = tmp_path / "work", tmp_path / "remote.git", tmp_path / "gh.log"
        fake_bin = tmp_path / "bin"
        fake_bin.mkdir()
        (fake_bin / "gh").write_text('#!/bin/sh\nprintf "%s\\n" "$*" >>"$GH_LOG"\n', encoding="utf-8")
        (fake_bin / "gh").chmod(0o755)
        # Stands in for `uv run python -m scripts.quality gate`: records the gate and how many tags exist when it runs
        (fake_bin / "gate").write_text(
            '#!/bin/sh\nprintf "%s %s\\n" "$1" "$(git tag --list | wc -l)" >>"$GATE_LOG"\n[ "$1" != "$FAIL_GATE" ]\n', encoding="utf-8",
        )
        (fake_bin / "gate").chmod(0o755)
        self.gate_log = tmp_path / "gates.log"
        self.env = {
            "RELEASE_LOCAL_GATES_CMD": str(fake_bin / "gate"), "GATE_LOG": str(self.gate_log), "FAIL_GATE": "",
            "PATH": f"{fake_bin}:{os.environ['PATH']}", "GH_LOG": str(self.gh_log), "PYTHONDONTWRITEBYTECODE": "1",
            "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.org", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.org",
        }
        for name in COPIED:
            (self.work / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, self.work / name)
        self.git("init", "-q", "--bare", "-b", "main", str(self.remote))
        self.git("init", "-q", "-b", "main")
        self.git("remote", "add", "axiumine", str(self.remote))
        self.commit(CHANGELOG)

    def git(self, *args):
        done = subprocess.run(  # noqa: S603 - git with the arguments of the test
            ["git", *args], cwd=self.work, env=self.env, check=True, capture_output=True, text=True,  # noqa: S607
        )
        return done.stdout.strip()

    def commit(self, changelog):
        (self.work / "CHANGELOG.md").write_text(changelog, encoding="utf-8")
        self.git("add", ".")
        self.git("commit", "-q", "-m", "chore: change")
        self.git("push", "-q", "axiumine", "HEAD:main")

    def release(self, *args, **env):
        """Run the script; a variable given as ``None`` is removed from the environment."""
        merged = {**self.env, **env}
        return subprocess.run(  # noqa: S603 - the script under test
            ["bash", "scripts/release.sh", *args], cwd=self.work, env={k: v for k, v in merged.items() if v is not None},  # noqa: S607
            check=False, capture_output=True, text=True,
        )

    def gates(self):
        """The gates that ran, in order, each with the number of tags that existed when it started."""
        return self.gate_log.read_text(encoding="utf-8").splitlines() if self.gate_log.exists() else []

    def remote_refs(self):
        return self.git("ls-remote", str(self.remote))


@pytest.fixture
def releases(tmp_path):
    return Releases(tmp_path)


def test_prepare_pushes_the_stamped_changelog_on_a_release_branch_and_opens_the_pull_request(releases, tmp_path):
    main = releases.git("rev-parse", "HEAD")

    done = releases.release("prepare", "1.2.3")

    assert done.returncode == 0, done.stderr
    stamped = tmp_path / "stamped.md"
    stamped.write_text(releases.git("--git-dir", str(releases.remote), "show", "release/1.2.3:CHANGELOG.md"), encoding="utf-8")
    assert notes.section(stamped.read_text(encoding="utf-8"), "v1.2.3") == "### Added\n\n- A new tool.\n"
    assert "## [Unreleased]\n\n## [v1.2.3] - " in stamped.read_text(encoding="utf-8")
    assert f"{main}\trefs/heads/main" in releases.remote_refs()
    assert releases.gh_log.read_text(encoding="utf-8").startswith(
        f"pr create --repo {releases.remote} --base main --head release/1.2.3 --title chore(release): v1.2.3 ",
    )
    assert releases.gates() == []  # the local gates belong to the tag step


def test_tag_puts_an_annotated_tag_on_the_merged_main_and_pushes_nothing_else(releases):
    releases.commit(STAMPED)
    main = releases.git("rev-parse", "HEAD")
    before = releases.remote_refs().splitlines()

    done = releases.release("tag", "1.2.3")

    assert done.returncode == 0, done.stderr
    added = set(releases.remote_refs().splitlines()) - set(before)
    assert {line.split("\t")[1] for line in added} == {"refs/tags/v1.2.3", "refs/tags/v1.2.3^{}"}
    assert f"{main}\trefs/tags/v1.2.3^{{}}" in added  # the peeled line of an annotated tag


def test_tag_refuses_a_version_that_main_has_no_section_of(releases):
    before = releases.remote_refs()

    done = releases.release("tag", "1.2.3")

    assert done.returncode != 0
    assert "has no section headed '## [v1.2.3]'" in done.stderr
    assert releases.remote_refs() == before
    assert releases.git("tag") == ""
    assert releases.gates() == []  # the cheap check comes first: no hour of Qodana for a tag that has no notes


def test_tag_runs_qodana_then_the_cluster_suite_and_only_then_makes_the_tag(releases):
    releases.commit(STAMPED)

    done = releases.release("tag", "1.2.3")

    assert done.returncode == 0, done.stderr
    assert releases.gates() == ["qodana 0", "e2e-qdrant 0"]  # in this order, each with no tag yet
    assert releases.git("tag") == "v1.2.3"


@pytest.mark.parametrize(("failing", "ran"), [("qodana", ["qodana 0"]), ("e2e-qdrant", ["qodana 0", "e2e-qdrant 0"])])
def test_a_failing_local_gate_stops_the_script_before_any_tag_exists(releases, failing, ran):
    releases.commit(STAMPED)
    before = releases.remote_refs()

    done = releases.release("tag", "1.2.3", FAIL_GATE=failing)

    assert done.returncode != 0
    assert f"the gate {failing} failed: no tag was made" in done.stderr
    assert releases.gates() == ran  # the gate after the failed one never starts
    assert releases.git("tag") == ""
    assert releases.remote_refs() == before


def test_the_local_gates_are_the_real_ones_unless_a_test_replaces_the_command(releases, tmp_path):
    releases.commit(STAMPED)
    fake_uv = tmp_path / "uv-bin"
    fake_uv.mkdir()
    (fake_uv / "uv").write_text('#!/bin/sh\nprintf "%s\\n" "$*" >>"$UV_LOG"\n', encoding="utf-8")
    (fake_uv / "uv").chmod(0o755)

    done = releases.release(
        "tag", "1.2.3", RELEASE_LOCAL_GATES_CMD=None, UV_LOG=str(tmp_path / "uv.log"), PATH=f"{fake_uv}:{releases.env['PATH']}",
    )

    assert done.returncode == 0, done.stderr
    assert (tmp_path / "uv.log").read_text(encoding="utf-8").splitlines() == [
        "run python -m scripts.quality gate qodana",
        "run python -m scripts.quality gate e2e-qdrant",
    ]


def _dirty(releases):
    (releases.work / "stray.txt").write_text("x", encoding="utf-8")


def _ahead(releases):
    releases.git("commit", "-q", "--allow-empty", "-m", "chore: not on main")


def _nothing_unreleased(releases):
    releases.commit("# Changelog\n\n## [Unreleased]\n\n## [v1.0.0] - 2026-10-01\n\n- old\n")


@pytest.mark.parametrize(("args", "spoil", "message"), [
    (("prepare", "1.2.3"), _dirty, "the checkout is not clean"),
    (("tag", "1.2.3"), _ahead, "HEAD is not the tip of axiumine/main"),
    (("prepare", "1.2.3"), _nothing_unreleased, "holds no entry"),
    (("prepare", "v1.2.3"), None, "usage: release.sh"),
    (("publish", "1.2.3"), None, "usage: release.sh"),
])
def test_a_refused_step_pushes_nothing_and_opens_no_pull_request(releases, args, spoil, message):
    if spoil:
        spoil(releases)
    before = releases.remote_refs()

    done = releases.release(*args)

    assert done.returncode != 0
    assert message in done.stderr
    assert releases.remote_refs() == before
    assert releases.git("branch", "--show-current") == "main"
    assert not releases.gh_log.exists()
    assert releases.gates() == []  # a refused step starts no gate
