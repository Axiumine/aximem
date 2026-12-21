# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The files that make the self-hosted CI runner safe: its sandbox, its pinned release. It has no network guard.

These are static checks of text, so pre-push and a release run them. What a job reaches on the machine itself is proved by
``scripts/runner/check-runner.sh``; the installer is run in a scratch root by ``tests/integration/test_runner_installer.py``.
"""

import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "scripts" / "runner"
UNITS = RUNNER / "units"
SCRIPTS = sorted(RUNNER.glob("*.sh"))
TEMPLATES = ["aximem-ci-runner.service.in", "aximem-ci-register.service.in", "aximem-ci-check.service.in"]


def _directives(path):
    """The ``Key=value`` lines of a unit file, as (key, value) pairs in order."""
    pairs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith(("#", "[")) and "=" in line:
            key, _, value = line.partition("=")
            pairs.append((key.strip(), value.strip()))
    return pairs


SANDBOX = _directives(UNITS / "sandbox.conf")


def _value(key):
    return [value for name, value in SANDBOX if name == key]


def test_the_runner_release_is_pinned_by_version_and_sha256_and_the_url_follows_the_version():
    text = (RUNNER / "install-runner.sh").read_text(encoding="utf-8")
    version = re.search(r'^RUNNER_VERSION="(\d+\.\d+\.\d+)"$', text, re.MULTILINE)
    digest = re.search(r'^RUNNER_SHA256="([0-9a-f]{64})"$', text, re.MULTILINE)

    assert version
    assert digest
    assert (
        'RUNNER_URL="https://github.com/actions/runner/releases/download/v${RUNNER_VERSION}/'
        'actions-runner-linux-x64-${RUNNER_VERSION}.tar.gz"'
    ) in text


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.name)
def test_every_script_is_a_strict_bash_script_that_can_be_executed(script):
    lines = script.read_text(encoding="utf-8").splitlines()

    assert lines[0] == "#!/usr/bin/env bash"
    assert "set -euo pipefail" in lines[:8]
    assert os.access(script, os.X_OK)


def test_the_sandbox_runs_as_an_unprivileged_user_with_no_group_no_capability_and_no_new_privilege():
    assert _value("User") == ["aximem-ci"]
    assert _value("Group") == ["aximem-ci"]
    assert _value("SupplementaryGroups") == [""]
    assert _value("NoNewPrivileges") == []  # set inside the job by setpriv: the AppArmor profile of pasta refuses it on the unit
    assert _value("CapabilityBoundingSet") == [""]
    assert _value("AmbientCapabilities") == [""]
    assert _value("RestrictSUIDSGID") == ["yes"]


def test_the_sandbox_sees_the_state_directory_and_nothing_of_the_maintainer():
    assert _value("ProtectSystem") == ["strict"]
    assert _value("ReadWritePaths") == ["@STATE@"]
    assert _value("ProtectHome") == ["yes"]
    assert _value("PrivateTmp") == ["yes"]
    assert _value("ProtectProc") == ["invisible"]
    hidden = _value("InaccessiblePaths")[0].split()
    for path in ("-/media", "-/mnt", "-/srv", "-/var/backups", "-/etc/aximem-ci"):
        assert path in hidden


def test_the_sandbox_gives_the_gpu_and_the_tun_device_and_closes_every_other_device():
    assert _value("DevicePolicy") == ["closed"]
    allowed = _value("DeviceAllow")
    assert "/dev/net/tun rw" in allowed
    assert {"/dev/nvidiactl rw", "/dev/nvidia-uvm rw"} <= set(allowed)
    assert not [device for device in allowed if not device.startswith(("/dev/nvidia", "/dev/net/tun", "@DEVICE_ALLOW@"))]


def test_no_unit_filters_the_network_of_a_job_or_needs_a_network_guard():
    """The owner's decision of 2026-12-21: no IP guard on the LAN. The installer only removes the one of older installs."""
    units = sorted(UNITS.iterdir())

    assert not (RUNNER / "guard.sh").exists()
    assert not (UNITS / "aximem-ci-guard.service").exists()
    for unit in units:
        directives = _directives(unit)
        assert not [key for key, _ in directives if key in ("IPAddressAllow", "IPAddressDeny", "ExecStartPre")], unit.name
        assert not [value for _, value in directives if "guard" in value], unit.name


def test_the_sandbox_reads_the_qdrant_key_from_the_root_owned_file_and_the_hooks_from_the_root_owned_directory():
    assert _value("EnvironmentFile") == ["-/etc/aximem-ci/runner.env"]
    assert _value("Environment").count("ACTIONS_RUNNER_HOOK_JOB_STARTED=/usr/local/libexec/aximem-ci/job-started.sh") == 1
    assert _value("Environment").count("ACTIONS_RUNNER_HOOK_JOB_COMPLETED=/usr/local/libexec/aximem-ci/job-completed.sh") == 1
    assert any(item.startswith("AXIMEM_CI_STATE=") for item in _value("Environment"))


def test_the_sandbox_bounds_what_a_job_can_take_from_the_workstation():
    assert _value("MemoryMax") == ["@MEMORY_MAX@"]
    assert int(_value("TasksMax")[0]) <= 8192
    assert _value("OOMScoreAdjust") == ["500"]
    assert _value("KillMode") == ["control-group"]
    assert _value("Nice") == ["10"]


@pytest.mark.parametrize("template", TEMPLATES)
def test_every_unit_that_runs_job_code_has_the_sandbox_once_and_starts_it_through_pasta_with_no_capability(template):
    text = (UNITS / template).read_text(encoding="utf-8")
    exec_start = next(line for line in text.splitlines() if line.startswith("ExecStart="))

    assert text.count("@SANDBOX@") == 1
    assert re.match(r"ExecStart=/usr/bin/pasta --quiet --config-net -4 --no-map-gw -t none -u none -T none -U none -- ", exec_start)
    assert "/usr/bin/setpriv --no-new-privs --bounding-set=-all --inh-caps=-all --ambient-caps=-all --" in exec_start
    assert "User=root" not in text


def test_the_runner_unit_restarts_but_not_when_it_is_not_registered_and_the_other_two_end():
    runner = (UNITS / "aximem-ci-runner.service.in").read_text(encoding="utf-8")

    assert "Restart=always" in runner
    assert "RestartPreventExitStatus=78" in runner
    assert "Type=oneshot" in (UNITS / "aximem-ci-register.service.in").read_text(encoding="utf-8")
    assert "Type=oneshot" in (UNITS / "aximem-ci-check.service.in").read_text(encoding="utf-8")


def test_the_registration_token_reaches_the_unit_through_a_root_only_file_in_run_and_never_the_command_line():
    unit = (UNITS / "aximem-ci-register.service.in").read_text(encoding="utf-8")
    register = (RUNNER / "register.sh").read_text(encoding="utf-8")
    installer = (RUNNER / "install-runner.sh").read_text(encoding="utf-8")

    assert "EnvironmentFile=/run/aximem-ci/registration.env" in unit
    assert "ACTIONS_RUNNER_INPUT_TOKEN" in register
    assert "--token" not in register  # config.sh reads ACTIONS_RUNNER_INPUT_TOKEN
    assert "--token " not in installer.replace("--token-file", "").replace("--token-stdin", "")
    assert "umask 077" in installer


def test_the_hooks_check_the_runner_files_before_a_job_and_clean_the_work_directory_after_it():
    started = (RUNNER / "job-started.sh").read_text(encoding="utf-8")
    completed = (RUNNER / "job-completed.sh").read_text(encoding="utf-8")

    assert "sha256sum --quiet --check" in started
    assert "exit 1" in started
    assert '"${entry:?}"' in completed  # every removal is guarded
    assert "_tool" not in completed or "_*) ;;" in completed  # the runner's own directories stay
    # /tmp is emptied only as the CI user (the unit's private /tmp), never the host's shared one
    assert '[ "$(id -un)" = "aximem-ci" ]' in completed
    assert "find /tmp" not in completed
    assert 'find "${tmp:?}"' in completed
