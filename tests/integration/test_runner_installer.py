# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The installer of the self-hosted CI runner, run in a scratch root, and the hooks that the runner uses.

``install-runner.sh --root DIR`` writes under DIR and skips everything that needs the real system (the user, systemd, the
download of the release unless a file is given), so the whole of its logic runs here: the preconditions, the pinned
checksum, the files and their modes, the backup, running it twice, the rollback, and the way the secrets are handled.
"""

import hashlib
import os
import subprocess  # nosec B404 - bash with fixed argument lists, over files of this repository
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "scripts" / "runner"
INSTALLER = RUNNER / "install-runner.sh"
QDRANT_KEY = "fake-qdrant-key-0123456789abcdef"
TOKEN = "ABCDEFGHIJKLMNOPQRSTUVWX012345"
BASH = "/usr/bin/bash"


@pytest.fixture(name="release")
def fixture_release(tmp_path):
    """A small archive that has the shape of the runner release, and its sha256."""
    source = tmp_path / "release-source"
    for name, content in {
        "config.sh": "#!/bin/sh\n", "run.sh": "#!/bin/sh\n", "env.sh": "#!/bin/sh\n", "safe_sleep.sh": "#!/bin/sh\n",
        "run-helper.sh.template": "template\n", "bin/Runner.Listener": "listener", "externals/node/bin/node": "node",
    }.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    archive = tmp_path / "runner.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(source, arcname=".")
    return archive, hashlib.sha256(archive.read_bytes()).hexdigest()


@pytest.fixture(name="qdrant_env")
def fixture_qdrant_env(tmp_path):
    path = tmp_path / "qdrant.env"
    path.write_text(f"AXIMEM_TEST_QDRANT_URL=https://qdrant.example.lan:6333\nAXIMEM_TEST_QDRANT_API_KEY={QDRANT_KEY}\n")
    return path


def _run(arguments, release, environment=None):
    archive, digest = release
    env = {**os.environ, "AXIMEM_CI_RUNNER_SHA256": digest, **(environment or {})}
    return subprocess.run(  # nosec B603  # noqa: S603
        [BASH, str(INSTALLER), *arguments, "--runner-tarball", str(archive)],
        capture_output=True, text=True, check=False, env=env, timeout=120,
    )


@pytest.fixture(name="resolv_conf", autouse=True)
def fixture_resolv_conf(tmp_path, monkeypatch):
    """The installer reads this file instead of the one of the machine that runs the tests."""
    path = tmp_path / "resolv-default.conf"
    path.write_text("nameserver 192.168.77.230\n")
    monkeypatch.setenv("AXIMEM_CI_RESOLV_CONF", str(path))


def _install(root, release, qdrant_env, *extra):
    return _run(["install", "--root", str(root), "--qdrant-env-file", str(qdrant_env), *extra], release)


GUARD_FILES = ("etc/systemd/system/aximem-ci-guard.service", "usr/local/libexec/aximem-ci/guard.sh", "etc/aximem-ci/net.conf")


def _old_guard(root):
    """What an install from before the guard was removed left behind."""
    for name in GUARD_FILES:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"old {path.name}\n")


def _files(root):
    return sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_file())


PLACEHOLDERS = ("@SANDBOX@", "@STATE@", "@MEMORY_MAX@", "@DEVICE_ALLOW@")


def test_an_install_unpacks_the_runner_and_installs_the_helpers_root_owned_and_executable(tmp_path, release, qdrant_env):
    root = tmp_path / "root"
    result = _install(root, release, qdrant_env)

    assert result.returncode == 0, result.stderr
    assert (root / "var/lib/aximem-ci/runner/bin/Runner.Listener").read_text() == "listener"
    assert (root / "var/lib/aximem-ci/runner/.aximem-ci-version").read_text().strip() == "2.338.2"
    for name in ("run-runner.sh", "register.sh", "job-started.sh", "job-completed.sh", "check-runner.sh"):
        assert (root / "usr/local/libexec/aximem-ci" / name).stat().st_mode & 0o777 == 0o755


def test_an_install_writes_the_three_units_with_every_placeholder_filled_and_the_settings_with_their_modes(tmp_path, release, qdrant_env):
    root = tmp_path / "root"
    _install(root, release, qdrant_env)

    for unit in ("runner", "register", "check"):
        text = (root / f"etc/systemd/system/aximem-ci-{unit}.service").read_text()
        assert not [marker for marker in PLACEHOLDERS if marker in text]
    runner = (root / "etc/systemd/system/aximem-ci-runner.service").read_text()
    assert "ReadWritePaths=/var/lib/aximem-ci" in runner
    assert "MemoryMax=24G" in runner
    assert (root / "etc/aximem-ci/runner.env").stat().st_mode & 0o777 == 0o640


def test_an_install_creates_no_network_guard(tmp_path, release, qdrant_env):
    root = tmp_path / "root"
    result = _install(root, release, qdrant_env)

    assert result.returncode == 0, result.stderr
    assert [name for name in GUARD_FILES if (root / name).exists()] == []
    units = "".join((root / f"etc/systemd/system/aximem-ci-{unit}.service").read_text() for unit in ("runner", "register", "check"))
    for line in ("IPAddressAllow=", "IPAddressDeny=", "aximem-ci-guard", "guard.sh"):
        assert line not in units
    assert "removing the network guard" not in result.stdout


def test_an_install_over_a_guarded_host_removes_the_guard_in_the_order_that_keeps_the_runner_running(tmp_path, release, qdrant_env):
    """A unit that still requires the guard stops with it: the units are written and read first, the guard is stopped last."""
    root = tmp_path / "root"
    _old_guard(root)
    result = _install(root, release, qdrant_env)

    assert result.returncode == 0, result.stderr
    assert [name for name in GUARD_FILES if (root / name).exists()] == []
    steps = [
        "wrote      /etc/systemd/system/aximem-ci-runner.service",
        "would run: systemctl daemon-reload",
        "would run: systemctl set-property --runtime aximem-ci-runner.service IPAddressAllow=any",
        "would run: systemctl disable --now aximem-ci-guard.service",
        "would run: nft delete table inet aximem_ci_guard",
        "removed    /etc/systemd/system/aximem-ci-guard.service",
        "removed    /usr/local/libexec/aximem-ci/guard.sh",
        "removed    /etc/aximem-ci/net.conf",
    ]
    positions = [result.stdout.index(step) for step in steps]
    assert positions == sorted(positions)
    assert "restart" not in result.stdout


def test_a_dry_run_over_a_guarded_host_keeps_the_guard_and_rollback_brings_back_a_removed_one(tmp_path, release, qdrant_env):
    root = tmp_path / "root"
    _old_guard(root)
    dry = _install(root, release, qdrant_env, "--dry-run")

    assert dry.returncode == 0, dry.stderr
    assert "would remove /usr/local/libexec/aximem-ci/guard.sh" in dry.stdout
    assert _files(root) == sorted(GUARD_FILES)

    _install(root, release, qdrant_env)
    back = _run(["rollback", "--root", str(root)], release)

    assert back.returncode == 0, back.stderr
    assert [(root / name).read_text() for name in GUARD_FILES] == [f"old {Path(name).name}\n" for name in GUARD_FILES]


def test_the_options_that_only_fed_the_guard_are_accepted_and_ignored_with_a_message(tmp_path, release, qdrant_env):
    root = tmp_path / "root"
    result = _install(root, release, qdrant_env, "--dns", "192.168.77.230", "--qdrant-ip", "not-even-an-address")

    assert result.returncode == 0, result.stderr
    assert "--dns is ignored" in result.stdout
    assert "--qdrant-ip is ignored" in result.stdout


def test_the_key_reaches_the_environment_file_and_appears_in_no_output_and_no_other_file(tmp_path, release, qdrant_env):
    root = tmp_path / "root"
    result = _install(root, release, qdrant_env)

    assert f"AXIMEM_TEST_QDRANT_API_KEY={QDRANT_KEY}" in (root / "etc/aximem-ci/runner.env").read_text()
    assert QDRANT_KEY not in result.stdout + result.stderr
    others = [name for name in _files(root) if name != "etc/aximem-ci/runner.env"]
    leaked = [name for name in others if QDRANT_KEY in (root / name).read_text(errors="ignore")]
    assert leaked == []


def test_the_registration_token_file_is_consumed_and_the_token_is_nowhere_afterwards(tmp_path, release, qdrant_env):
    root = tmp_path / "root"
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN + "\n")
    result = _install(root, release, qdrant_env, "--token-file", str(token_file))

    assert result.returncode == 0, result.stderr
    assert not token_file.exists()
    assert TOKEN not in result.stdout + result.stderr
    assert [name for name in _files(root) if TOKEN in (root / name).read_text(errors="ignore")] == []
    assert "would register the runner pcgio-gpu with the labels self-hosted,Linux,X64,gpu" in result.stdout


def test_a_dry_run_changes_nothing_and_keeps_the_token_file(tmp_path, release, qdrant_env):
    root = tmp_path / "root"
    root.mkdir()
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN)
    result = _install(root, release, qdrant_env, "--dry-run", "--token-file", str(token_file))

    assert result.returncode == 0, result.stderr
    assert _files(root) == []
    assert token_file.read_text() == TOKEN
    assert "would write /etc/aximem-ci/runner.env (mode 0640, root:aximem-ci)" in result.stdout


def test_a_second_run_changes_nothing_and_a_changed_file_is_written_back_with_the_old_one_saved(tmp_path, release, qdrant_env):
    root = tmp_path / "root"
    _install(root, release, qdrant_env)
    second = _install(root, release, qdrant_env)
    helper = root / "usr/local/libexec/aximem-ci/run-runner.sh"
    helper.write_text(helper.read_text() + "# changed by hand\n")
    third = _install(root, release, qdrant_env)

    assert "wrote" not in second.stdout
    assert [line.split()[-1] for line in third.stdout.splitlines() if line.startswith("  wrote")] == [
        "/usr/local/libexec/aximem-ci/run-runner.sh",
    ]
    saved = list((root / "var/backups/aximem-ci").glob("*/files/usr/local/libexec/aximem-ci/run-runner.sh"))
    assert len(saved) == 1
    assert saved[0].read_text().endswith("# changed by hand\n")


def test_rollback_restores_the_last_run_and_rollback_all_removes_what_the_installer_created(tmp_path, release, qdrant_env):
    root = tmp_path / "root"
    _install(root, release, qdrant_env)
    helper = root / "usr/local/libexec/aximem-ci/run-runner.sh"
    original = helper.read_text()
    helper.write_text("# changed by hand\n")
    _install(root, release, qdrant_env)

    last = _run(["rollback", "--root", str(root)], release)
    assert last.returncode == 0, last.stderr
    assert helper.read_text() == "# changed by hand\n"
    everything = _run(["rollback", "--all", "--root", str(root)], release)
    assert everything.returncode == 0, everything.stderr
    assert not helper.exists()
    assert not (root / "etc/systemd/system/aximem-ci-runner.service").exists()
    assert original  # the installed copy is gone; the user, the state directory and the registration are kept
    assert "kept: the user aximem-ci" in everything.stdout


def test_an_archive_with_another_checksum_than_the_pinned_one_is_not_unpacked(tmp_path, release, qdrant_env):
    root = tmp_path / "root"
    result = _run(
        ["install", "--root", str(root), "--qdrant-env-file", str(qdrant_env)],
        release, {"AXIMEM_CI_RUNNER_SHA256": "0" * 64},
    )

    assert result.returncode != 0
    assert "the pinned value is" in result.stderr
    assert not (root / "var/lib/aximem-ci/runner/bin").exists()


@pytest.mark.parametrize(
    ("extra", "complaint"),
    [(["--state-dir", "/home/runner"], "must not be under /home"), (["--state-dir", "relative"], "absolute"),
     (["--repo", "not a repo"], "OWNER/REPO"), (["--memory-max", "lots"], "24G")],
)
def test_arguments_that_would_put_the_runner_somewhere_it_must_not_be_are_refused(tmp_path, release, qdrant_env, extra, complaint):
    result = _install(tmp_path / "root", release, qdrant_env, *extra)

    assert result.returncode != 0
    assert complaint in result.stderr


def test_without_qdrant_settings_the_preconditions_fail_and_name_the_missing_piece(tmp_path, release):
    result = _run(["install", "--root", str(tmp_path / "root")], release)

    assert result.returncode != 0
    assert "the preconditions are not met" in result.stderr
    assert "--qdrant-env-file" in result.stderr
    assert not (tmp_path / "root" / "etc").exists()


def test_a_host_with_only_a_loopback_resolver_is_refused_because_the_namespace_cannot_reach_it(tmp_path, release, qdrant_env):
    stub = tmp_path / "resolv.conf"
    stub.write_text("nameserver 127.0.0.53\nsearch lan\n")
    base = ["install", "--root", str(tmp_path / "root"), "--qdrant-env-file", str(qdrant_env)]

    only_the_stub = _run(base, release, {"AXIMEM_CI_RESOLV_CONF": str(stub)})
    stub.write_text("nameserver 127.0.0.53\nnameserver 192.168.77.230\n")
    with_another = _run(base, release, {"AXIMEM_CI_RESOLV_CONF": str(stub)})

    assert only_the_stub.returncode != 0
    assert "names no resolver outside loopback" in only_the_stub.stderr
    assert with_another.returncode == 0, with_another.stderr


def test_the_first_record_of_a_run_finds_its_manifest_even_before_any_file_is_written(tmp_path):
    """Creating the group and the user comes before the first file. On the real system the manifest did not exist yet and the
    run stopped right after ``groupadd`` (the first real install found it; the scratch root skips the account)."""
    functions = subprocess.run(  # nosec B603  # noqa: S603
        ["/usr/bin/sed", "-n", "/^manifest_file()/p;/^ensure_backup_dir()/,/^}/p;/^record()/,/^}/p", str(INSTALLER)],
        capture_output=True, text=True, check=True, timeout=30,
    ).stdout
    script = (
        'set -eu\np() { printf "%s" "$1"; }\n'
        f"BACKUP_ROOT={tmp_path}/backups\nRUN_STAMP=20261209T000000\nBACKUP_DIR=''\nDRY_RUN=0\n{functions}\n"
        'record "group aximem-ci"\nrecord "user aximem-ci"\n'
    )

    result = subprocess.run([BASH, "-c", script], capture_output=True, text=True, check=False, timeout=30)  # nosec B603  # noqa: S603

    assert result.returncode == 0, result.stderr
    manifest = (tmp_path / "backups" / "manifest").read_text().splitlines()
    assert manifest == ["run 20261209T000000", "group aximem-ci", "user aximem-ci"]


def _hook(name, state, environment=None):
    return subprocess.run(  # nosec B603  # noqa: S603
        [BASH, str(RUNNER / name)], capture_output=True, text=True, check=False,
        env={"PATH": os.environ["PATH"], "AXIMEM_CI_STATE": str(state), **(environment or {})}, timeout=60,
    )


def test_the_job_started_hook_passes_for_the_installed_files_and_fails_when_one_changed_or_the_disk_is_full(tmp_path):
    state = tmp_path / "state"
    (state / "runner/bin").mkdir(parents=True)
    (state / "runner/bin/Runner.Listener").write_text("listener")
    digest = hashlib.sha256(b"listener").hexdigest()
    manifest = tmp_path / "runner.sha256"
    manifest.write_text(f"{digest}  bin/Runner.Listener\n")
    environment = {"AXIMEM_CI_MANIFEST": str(manifest), "AXIMEM_CI_MIN_FREE_DISK_GIB": "1"}

    assert _hook("job-started.sh", state, environment).returncode == 0
    (state / "runner/bin/Runner.Listener").write_text("listener, changed by a job")
    changed = _hook("job-started.sh", state, environment)
    assert changed.returncode == 1
    assert "differs from the installed release" in changed.stderr
    (state / "runner/bin/Runner.Listener").write_text("listener")
    full = _hook("job-started.sh", state, {**environment, "AXIMEM_CI_MIN_FREE_DISK_GIB": "999999"})
    assert full.returncode == 1
    assert "GiB are needed" in full.stderr
    assert _hook("job-started.sh", state, {"AXIMEM_CI_MANIFEST": str(tmp_path / "missing")}).returncode == 1


def test_the_job_completed_hook_removes_the_checkout_and_keeps_the_runners_own_directories_and_the_caches(tmp_path):
    state = tmp_path / "state"
    work = state / "runner/_work"
    for name in ("aximem", "_tool", "_temp", "_actions"):
        (work / name).mkdir(parents=True)
        (work / name / "file").write_text("x")
    (state / "cache/uv").mkdir(parents=True)
    (state / "cache/uv/wheel").write_text("cached")
    # Never the real /tmp: run by this user, the hook would delete every file the user has there.
    private_tmp = tmp_path / "tmp"
    (private_tmp / "job-dir").mkdir(parents=True)
    (private_tmp / "job-file").write_text("x")
    result = _hook("job-completed.sh", state, {"AXIMEM_CI_TMP": str(private_tmp)})

    assert result.returncode == 0, result.stderr
    assert not (work / "aximem").exists()
    assert all((work / name / "file").exists() for name in ("_tool", "_temp", "_actions"))
    assert (state / "cache/uv/wheel").read_text() == "cached"
    assert private_tmp.is_dir()
    assert not any(private_tmp.iterdir())
