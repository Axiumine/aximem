# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""A ``.env`` that names Infisical does not reach the tests, nor the servers that they start."""
import os
import subprocess  # nosec B404 - the interpreter of the tests, with a fixed argument list
import sys
from pathlib import Path

import pytest

from app.config.settings import settings
from tests import INFISICAL_DEFAULTS

ROOT = Path(__file__).resolve().parents[2]
SHOW = "from app.config.settings import settings; print(repr(settings.INFISICAL_URL), repr(settings.INFISICAL_CLIENT_ID))"


def test_the_process_environment_of_a_test_run_holds_the_defaults_of_the_infisical_settings():
    for name, value in INFISICAL_DEFAULTS.items():
        assert os.environ[name] == value, name
    assert settings.INFISICAL_URL == ""
    assert settings.INFISICAL_CLIENT_SECRET.get_secret_value() == ""


@pytest.mark.parametrize("directory", ["", "child"], ids=["the run directory", "a directory of its own"])
def test_a_dotenv_file_that_names_infisical_is_outranked_by_the_environment_of_a_process_that_a_test_starts(tmp_path, directory):
    run_directory = tmp_path / directory if directory else tmp_path
    run_directory.mkdir(exist_ok=True)
    (run_directory / ".env").write_text(
        "INFISICAL_URL=https://infisical.example\nINFISICAL_CLIENT_ID=an-id\nINFISICAL_PROJECT_ID=a-project\n", encoding="utf-8",
    )

    shown = subprocess.run(  # noqa: S603 - the interpreter of the tests, a fixed command, no shell
        [sys.executable, "-c", SHOW],
        cwd=run_directory, env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True, timeout=120, check=True,
    )

    assert shown.stdout.strip() == "'' ''"
