# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The build backend is pinned to exact versions: the build of ``release.yml`` uses the backend that was tested.

A loosened pin (``>=``, ``~=``, a bare name) would take whatever version is newest on the day of the tag. The
dependencies of the two packages of the backend are not pinned.
"""

import re
import tomllib
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"
EXACT = re.compile(r"[A-Za-z][A-Za-z0-9._-]*==\d+(\.\d+)*")


def _requires():
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["build-system"]["requires"]


def test_every_requirement_of_the_build_system_is_an_exact_pin():
    requires = _requires()

    assert requires
    assert all(EXACT.fullmatch(entry) for entry in requires), requires


def test_the_backend_and_the_version_plugin_are_among_the_pins():
    names = {entry.partition("==")[0] for entry in _requires()}

    assert {"hatchling", "hatch-vcs"} <= names
