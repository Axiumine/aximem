# SPDX-FileCopyrightText: 2025 Scott Raisbeck
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only AND MIT

"""Aximem test suites and shared backend contracts."""

import atexit
import os
import shutil
import tempfile

# The commands read and write the settings file of the user (``aximem auth login`` saves AXIMEM_SERVER there) and
# ``app.config.settings`` reads it when it is imported, so a test run must neither see nor change the one in ~/.config/aximem.
# The package of the tests is imported before its conftest, hence before any ``app`` module. A mutant that ignores the
# ``--env-file`` of a test made a mutation run write AXIMEM_SERVER to the real file, and every CLI test after it then tried to
# reach a server that does not exist.
CONFIG_HOME = tempfile.mkdtemp(prefix="aximem-config-")
os.environ["XDG_CONFIG_HOME"] = CONFIG_HOME
# Every pytest process makes one, so every run would leave hundreds of them behind in the temporary directory
atexit.register(shutil.rmtree, CONFIG_HOME, ignore_errors=True)

# The connection to Infisical (the INFISICAL_* settings) belongs to a machine, not to a test: a ``.env`` that names it (the main tree of the
# maintainer's clone does, for the ``qodana`` gate) would make every test that starts the real server contact Infisical and fail the
# handshake. A value in the process environment outranks the ``.env`` of the settings, so each setting is given its default here, before
# any ``app`` module is imported, and the servers that the tests start inherit it. The tests of Infisical set what they need themselves.
INFISICAL_DEFAULTS = {
    "INFISICAL_URL": "", "INFISICAL_CLIENT_ID": "", "INFISICAL_CLIENT_SECRET": "", "INFISICAL_PROJECT_ID": "",
    "INFISICAL_ENVIRONMENT": "", "INFISICAL_SECRET_PATH": "/", "INFISICAL_TIMEOUT_SECONDS": "30",
}
os.environ.update(INFISICAL_DEFAULTS)

# A gate group that loads the GPU models waits for the machine-wide GPU lock (scripts/quality/gpu_lock.py). The tests that run such a
# group with a fake gate must not wait for the gate that runs them, or for another worktree's: the lock is taken for them already.
os.environ.setdefault("AXIMEM_GPU_LOCK_HELD", "1")

if "MUTANT_UNDER_TEST" in os.environ:
    # ``app.config.settings`` builds the settings when it is imported, and the conftest imports it before any test runs.
    # A mutant under which that import raises would end the pytest session with exit code 4, which mutmut books as a
    # timeout and the mutation gate as a survivor; exit code 1 books it as killed, which it is: no test can pass on it.
    try:
        import app.config.settings
    except Exception:  # noqa: BLE001 - any failure of the import kills the mutant
        import traceback

        traceback.print_exc()
        os._exit(1)  # the exit code is mutmut's verdict; sys.exit would only raise inside pytest's import
