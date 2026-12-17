# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""``scripts/release.sh`` on a scratch repository: a local bare repository as the remote and a ``gh`` that only records.

``prepare`` stamps the changelog on a release branch and opens the pull request; ``tag`` tags the merged ``main``. Both
refuse, with nothing pushed, a checkout that is not the clean tip of the remote ``main``.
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


class Releases:
    def __init__(self, tmp_path):
        self.work, self.remote, self.gh_log = tmp_path / "work", tmp_path / "remote.git", tmp_path / "gh.log"
        fake_bin = tmp_path / "bin"
        fake_bin.mkdir()
        (fake_bin / "gh").write_text('#!/bin/sh\nprintf "%s\\n" "$*" >>"$GH_LOG"\n', encoding="utf-8")
        (fake_bin / "gh").chmod(0o755)
        self.env = {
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

    def release(self, *args):
        return subprocess.run(  # noqa: S603 - the script under test
            ["bash", "scripts/release.sh", *args], cwd=self.work, env=self.env, check=False,  # noqa: S607
            capture_output=True, text=True,
        )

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


def test_tag_puts_an_annotated_tag_on_the_merged_main_and_pushes_nothing_else(releases):
    releases.commit(CHANGELOG.replace("## [Unreleased]\n", "## [Unreleased]\n\n## [v1.2.3] - 2026-12-01\n"))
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
