# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The settings directory that a pytest process makes for itself is removed when the process ends."""
import subprocess  # nosec B404 - starts the python of this environment with a fixed script
import sys
from pathlib import Path

SCRIPT = "import os, tests; print(tests.CONFIG_HOME); print(os.environ['XDG_CONFIG_HOME'])"


def test_the_config_directory_of_a_test_process_is_gone_after_it_exits(tmp_path):
    finished = subprocess.run(  # nosec B603  # noqa: S603 - the python of this environment and a fixed script
        [sys.executable, "-c", SCRIPT], cwd=Path(__file__).resolve().parents[2], check=True, capture_output=True,
        text=True, env={"PATH": "/usr/bin:/bin", "TMPDIR": str(tmp_path)},
    )

    made, exported = finished.stdout.split()
    assert made == exported
    assert made.startswith(str(tmp_path / "aximem-config-"))
    assert not Path(made).exists()
    assert list(tmp_path.iterdir()) == []
