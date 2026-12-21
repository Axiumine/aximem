# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The files that make the self-hosted CI runner safe: its sandbox, its egress guard, its pinned release.

These are static checks of text (and one run of ``guard.sh render``, which needs only bash), so pre-push and a release run them. The
behaviour of the network rules is proved by ``scripts/runner/selftest-network.sh`` and, on the machine itself, by
``scripts/runner/check-runner.sh``; the installer is run in a scratch root by ``tests/integration/test_runner_installer.py``.
"""

import os
import re
import subprocess  # nosec B404 - bash with fixed argument lists, over files of this repository
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "scripts" / "runner"
UNITS = RUNNER / "units"
SCRIPTS = sorted(RUNNER.glob("*.sh"))
TEMPLATES = ["aximem-ci-runner.service.in", "aximem-ci-register.service.in", "aximem-ci-check.service.in"]
PRIVATE_RANGES = ["10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16", "100.64.0.0/10", "127.0.0.0/8", "224.0.0.0/3"]
BASH = "/usr/bin/bash"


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


def test_the_sandbox_denies_every_private_range_in_the_kernel_and_allows_only_the_qdrant_and_resolver_addresses():
    """The second layer of the network policy, independent of the nft table: it holds when the table has been flushed."""
    denied = " ".join(_value("IPAddressDeny"))
    allowed = _value("IPAddressAllow")

    for network in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16", "100.64.0.0/10", "fc00::/7", "fe80::/10"):
        assert network in denied
    assert allowed == ["localhost", "@QDRANT_IP@/32", "@DNS_IP@/32"]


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
    assert "ExecStartPre=+/usr/local/libexec/aximem-ci/guard.sh check" in text  # no guard table, no start
    assert "Requires=aximem-ci-guard.service" in text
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


def _render(tmp_path, **environment):
    configuration = tmp_path / "net.conf"
    configuration.write_text("RUNNER_USER=aximem-ci\nQDRANT_IP=192.168.77.212\nQDRANT_PORT=6333\nDNS_IP=192.168.77.230\n")
    env = {
        "PATH": os.environ["PATH"],
        "AXIMEM_CI_CONF": str(configuration),
        "AXIMEM_CI_UID": "993",
        "AXIMEM_CI_EXTRA_DENY": "192.168.77.0/24 172.17.0.0/16",
        **environment,
    }
    return subprocess.run(  # nosec B603  # noqa: S603
        [BASH, str(RUNNER / "guard.sh"), "render"], capture_output=True, text=True, check=False, env=env,
    )


def _rules(tmp_path, chain):
    """The rules of one chain of the rendered table, one string each."""
    result = _render(tmp_path)
    assert result.returncode == 0, result.stderr
    body = result.stdout.split(f"chain {chain} {{", 1)[1].split("\n\t}", 1)[0]
    return result.stdout, [line.strip() for line in body.splitlines() if line.strip()]


def test_the_guard_table_hooks_the_output_of_the_host_before_the_other_tables(tmp_path):
    text, rules = _rules(tmp_path, "output")

    assert "table inet aximem_ci_guard {" in text
    assert rules[0].startswith("type filter hook output priority -10; policy accept;")
    assert rules[1:] == ["meta skuid 993 jump runner"]  # only the runner's packets meet the policy


def test_the_guard_never_decides_by_a_uid_that_a_packet_of_the_kernel_does_not_have(tmp_path):
    """A packet without a socket of a user (IPv6 neighbour discovery) matches no comparison of ``skuid``, ``!=`` included."""
    result = _render(tmp_path)

    assert result.returncode == 0, result.stderr
    assert "skuid !=" not in result.stdout
    assert "jump runner" in result.stdout


def test_the_guard_ruleset_reads_in_the_order_of_the_policy(tmp_path):
    _, rules = _rules(tmp_path, "runner")
    order = [
        "ct state established,related accept",
        "ip daddr 192.168.77.212 tcp dport 6333 counter accept",
        "ip daddr 192.168.77.230 udp dport 53 counter accept",
        "ip daddr 192.168.77.230 tcp dport 53 counter accept",
        "fib daddr type { local, broadcast, multicast, anycast } counter drop",
        "meta nfproto ipv6 counter drop",
        "ip daddr @deny4 counter reject",
        "ip daddr @attached4 counter reject",
        "counter accept",
    ]
    positions = [next(index for index, rule in enumerate(rules) if rule.startswith(item)) for item in order]
    assert positions == sorted(positions)
    assert rules[-1].startswith("counter accept")  # the Internet is what is left


def test_the_guard_lists_every_private_range_and_the_networks_of_the_host(tmp_path):
    result = _render(tmp_path)
    deny = result.stdout.split("set deny4", 1)[1].split("}", 1)[0]
    attached = result.stdout.split("set attached4", 1)[1].split("}", 1)[0]

    for network in PRIVATE_RANGES:
        assert network in deny
    assert "192.168.77.0/24" in attached
    assert "172.17.0.0/16" in attached
    assert "accept" not in deny  # the sets name addresses; only the rules decide


def test_the_guard_refuses_a_configuration_that_could_become_a_command(tmp_path):
    configuration = tmp_path / "bad.conf"
    configuration.write_text("QDRANT_IP=192.168.77.212; nft flush ruleset\nDNS_IP=192.168.77.230\n")
    result = _render(tmp_path, AXIMEM_CI_CONF=str(configuration))

    assert result.returncode != 0
    assert "not allowed" in result.stderr
    assert result.stdout == ""


@pytest.mark.parametrize(
    ("line", "complaint"),
    [("QDRANT_IP=not-an-address", "QDRANT_IP"), ("DNS_IP=300.1.1.1", "DNS_IP"), ("QDRANT_PORT=99999", "QDRANT_PORT")],
)
def test_the_guard_refuses_an_address_or_a_port_that_is_not_one(tmp_path, line, complaint):
    configuration = tmp_path / "bad.conf"
    base = {"QDRANT_IP": "192.168.77.212", "DNS_IP": "192.168.77.230", "QDRANT_PORT": "6333"}
    base[line.split("=")[0]] = line.split("=")[1]
    configuration.write_text("".join(f"{key}={value}\n" for key, value in base.items()))
    result = _render(tmp_path, AXIMEM_CI_CONF=str(configuration))

    assert result.returncode != 0
    assert complaint in result.stderr


def test_the_guard_refuses_uid_zero_so_that_it_can_never_filter_root_instead_of_the_runner(tmp_path):
    result = _render(tmp_path, AXIMEM_CI_UID="0")

    assert result.returncode != 0
    assert "positive" in result.stderr


def test_the_guard_unit_is_restarted_with_nftables_which_flushes_the_ruleset_and_the_runner_waits_for_it():
    guard = (UNITS / "aximem-ci-guard.service").read_text(encoding="utf-8")

    assert "PartOf=nftables.service" in guard
    assert "After=nftables.service" in guard
    assert "Before=network-pre.target aximem-ci-runner.service" in guard
    assert "ExecStop=/usr/local/libexec/aximem-ci/guard.sh down" in guard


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
