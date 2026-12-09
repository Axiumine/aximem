# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The installer of the self-hosted CI runner, run in a scratch root, and the hooks and the preflight that the runner uses.

``install-runner.sh --root DIR`` writes under DIR and skips everything that needs the real system (the user, systemd, the
download of the release unless a file is given), so the whole of its logic runs here: the preconditions, the pinned
checksum, the files and their modes, the backup, running it twice, the rollback, and the way the secrets are handled.
"""

import hashlib
import http.server
import os
import subprocess  # nosec B404 - bash with fixed argument lists, over files of this repository
import tarfile
import threading
from pathlib import Path

import pytest

from scripts.runner import preflight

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


def _install(root, release, qdrant_env, *extra):
    return _run(
        ["install", "--root", str(root), "--qdrant-env-file", str(qdrant_env), "--dns", "192.168.77.230",
         "--qdrant-ip", "192.168.77.212", *extra],
        release,
    )


def _files(root):
    return sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_file())


PLACEHOLDERS = ("@SANDBOX@", "@STATE@", "@QDRANT_IP@", "@DNS_IP@", "@MEMORY_MAX@", "@DEVICE_ALLOW@")


def test_an_install_unpacks_the_runner_and_installs_the_helpers_root_owned_and_executable(tmp_path, release, qdrant_env):
    root = tmp_path / "root"
    result = _install(root, release, qdrant_env)

    assert result.returncode == 0, result.stderr
    assert (root / "var/lib/aximem-ci/runner/bin/Runner.Listener").read_text() == "listener"
    assert (root / "var/lib/aximem-ci/runner/.aximem-ci-version").read_text().strip() == "2.338.2"
    for name in ("guard.sh", "run-runner.sh", "register.sh", "job-started.sh", "job-completed.sh", "check-runner.sh"):
        assert (root / "usr/local/libexec/aximem-ci" / name).stat().st_mode & 0o777 == 0o755


def test_an_install_writes_the_four_units_with_every_placeholder_filled_and_the_settings_with_their_modes(tmp_path, release, qdrant_env):
    root = tmp_path / "root"
    _install(root, release, qdrant_env)

    for unit in ("guard", "runner", "register", "check"):
        text = (root / f"etc/systemd/system/aximem-ci-{unit}.service").read_text()
        assert not [marker for marker in PLACEHOLDERS if marker in text]
    runner = (root / "etc/systemd/system/aximem-ci-runner.service").read_text()
    assert "IPAddressAllow=192.168.77.212/32" in runner
    assert "ReadWritePaths=/var/lib/aximem-ci" in runner
    assert "MemoryMax=24G" in runner
    assert (root / "etc/aximem-ci/net.conf").read_text().splitlines()[1:] == [
        "RUNNER_USER=aximem-ci",
        "QDRANT_IP=192.168.77.212",
        "QDRANT_PORT=6333",
        "DNS_IP=192.168.77.230",
    ]
    assert (root / "etc/aximem-ci/runner.env").stat().st_mode & 0o777 == 0o640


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
    assert "would register the runner pcgio-gpu with the labels self-hosted,Linux,X64,pcgio-gpu" in result.stdout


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
    guard = root / "usr/local/libexec/aximem-ci/guard.sh"
    guard.write_text(guard.read_text() + "# changed by hand\n")
    third = _install(root, release, qdrant_env)

    assert "wrote" not in second.stdout
    assert [line.split()[-1] for line in third.stdout.splitlines() if line.startswith("  wrote")] == [
        "/usr/local/libexec/aximem-ci/guard.sh",
    ]
    saved = list((root / "var/backups/aximem-ci").glob("*/files/usr/local/libexec/aximem-ci/guard.sh"))
    assert len(saved) == 1
    assert saved[0].read_text().endswith("# changed by hand\n")


def test_rollback_restores_the_last_run_and_rollback_all_removes_what_the_installer_created(tmp_path, release, qdrant_env):
    root = tmp_path / "root"
    _install(root, release, qdrant_env)
    guard = root / "usr/local/libexec/aximem-ci/guard.sh"
    original = guard.read_text()
    guard.write_text("# changed by hand\n")
    _install(root, release, qdrant_env)

    last = _run(["rollback", "--root", str(root)], release)
    assert last.returncode == 0, last.stderr
    assert guard.read_text() == "# changed by hand\n"
    everything = _run(["rollback", "--all", "--root", str(root)], release)
    assert everything.returncode == 0, everything.stderr
    assert not guard.exists()
    assert not (root / "etc/systemd/system/aximem-ci-runner.service").exists()
    assert original  # the installed copy is gone; the user, the state directory and the registration are kept
    assert "kept: the user aximem-ci" in everything.stdout


def test_an_archive_with_another_checksum_than_the_pinned_one_is_not_unpacked(tmp_path, release, qdrant_env):
    root = tmp_path / "root"
    result = _run(
        ["install", "--root", str(root), "--qdrant-env-file", str(qdrant_env), "--dns", "192.168.77.230", "--qdrant-ip", "192.168.77.212"],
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
    result = _run(["install", "--root", str(tmp_path / "root"), "--dns", "192.168.77.230", "--qdrant-ip", "192.168.77.212"], release)

    assert result.returncode != 0
    assert "the preconditions are not met" in result.stderr
    assert "--qdrant-env-file" in result.stderr
    assert not (tmp_path / "root" / "etc").exists()


def test_a_resolver_on_loopback_is_refused_because_the_namespace_cannot_reach_it(tmp_path, release, qdrant_env):
    stub = tmp_path / "resolv.conf"
    stub.write_text("nameserver 127.0.0.53\nsearch lan\n")
    base = ["install", "--root", str(tmp_path / "root"), "--qdrant-env-file", str(qdrant_env), "--qdrant-ip", "192.168.77.212"]

    from_the_file = _run(base, release, {"AXIMEM_CI_RESOLV_CONF": str(stub)})
    explicit = _run([*base, "--dns", "127.0.0.53"], release)
    lan = tmp_path / "lan.conf"
    lan.write_text("nameserver 127.0.0.53\nnameserver 192.168.77.230\n")
    skipping_the_stub = _run(base, release, {"AXIMEM_CI_RESOLV_CONF": str(lan)})

    assert from_the_file.returncode != 0
    assert "names no resolver outside loopback" in from_the_file.stderr
    assert explicit.returncode != 0
    assert "is on loopback" in explicit.stderr
    assert skipping_the_stub.returncode == 0, skipping_the_stub.stderr
    assert "DNS_IP=192.168.77.230" in (tmp_path / "root/etc/aximem-ci/net.conf").read_text()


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


# ---- preflight ------------------------------------------------------------------------------------------------------------


class _Qdrant(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # the name http.server calls
        key = self.headers.get("api-key", "")
        status = {"good-key": 200, "old-key": 403}.get(key, 401) if self.path == "/collections" else 404
        self.send_response(status)
        self.end_headers()

    def log_message(self, *_):
        return


@pytest.fixture(name="qdrant_url")
def fixture_qdrant_url():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Qdrant)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_preflight_accepts_a_node_that_answers_200_and_names_the_cause_for_a_wrong_key_a_dead_port_and_missing_settings(qdrant_url):
    good = {"AXIMEM_TEST_QDRANT_URL": qdrant_url, "AXIMEM_TEST_QDRANT_API_KEY": "good-key"}

    assert preflight.check_qdrant(good) == []
    assert "refuses the key (HTTP 403)" in preflight.check_qdrant({**good, "AXIMEM_TEST_QDRANT_API_KEY": "old-key"})[0]
    assert "refuses the key (HTTP 401)" in preflight.check_qdrant({**good, "AXIMEM_TEST_QDRANT_API_KEY": "other"})[0]
    assert "cannot be reached" in preflight.check_qdrant({**good, "AXIMEM_TEST_QDRANT_URL": "http://127.0.0.1:9"})[0]
    assert "runner.env" in preflight.check_qdrant({})[0]
    assert "good-key" not in " ".join(preflight.check_qdrant({**good, "AXIMEM_TEST_QDRANT_URL": "http://127.0.0.1:9"}))


def test_preflight_waits_for_memory_to_free_up_and_gives_up_with_the_last_reading():
    readings = iter([preflight.Gpu("card", 24000, free, 24000 - free) for free in (1600, 2000, 7000)])
    now = [0.0]
    naps = []

    def sleep(seconds):
        naps.append(seconds)
        now[0] += seconds

    enough, gpu = preflight.wait_for_memory(6144, 600, read=lambda: next(readings), sleep=sleep, clock=lambda: now[0])
    assert enough
    assert gpu.free == 7000
    assert naps == [preflight.POLL_SECONDS] * 2

    busy = preflight.Gpu("card", 24000, 1600, 22400)
    now[0] = 0.0
    enough, gpu = preflight.wait_for_memory(6144, 45, read=lambda: busy, sleep=sleep, clock=lambda: now[0])
    assert not enough
    assert gpu.free == 1600


def test_preflight_reads_the_card_from_nvidia_smi_and_reports_a_busy_card_with_who_holds_it(tmp_path, monkeypatch):
    smi = tmp_path / "nvidia-smi"
    smi.write_text(
        "#!/bin/sh\n"
        'case "$1" in\n'
        '  --query-gpu*) echo "NVIDIA RTX PRO 4000 Blackwell, 24467, 1605, 22862" ;;\n'
        '  --query-compute-apps*) echo "123, /opt/llama-server, 3698"; echo "456, python, 2726" ;;\n'
        "esac\n",
    )
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")

    assert preflight.read_gpu() == preflight.Gpu("NVIDIA RTX PRO 4000 Blackwell", 24467, 1605, 22862)
    assert preflight.holders() == ["pid 123 /opt/llama-server (3698 MiB)", "pid 456 python (2726 MiB)"]
    problems = preflight.check_gpu({"AXIMEM_CI_MIN_FREE_VRAM_MIB": "6144", "AXIMEM_CI_GPU_WAIT_SECONDS": "0"})
    assert len(problems) == 1
    assert "1605 MiB free of 24467 MiB" in problems[0]
    assert "llama-server" in problems[0]
    assert preflight.check_gpu({"AXIMEM_CI_MIN_FREE_VRAM_MIB": "1000", "AXIMEM_CI_GPU_WAIT_SECONDS": "0"}) == []


def test_preflight_main_fails_with_the_cause_and_succeeds_when_both_are_fine(tmp_path, monkeypatch, qdrant_url, capsys):
    smi = tmp_path / "nvidia-smi"
    smi.write_text('#!/bin/sh\ncase "$1" in --query-gpu*) echo "card, 24000, 20000, 4000" ;; esac\n')
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    environment = {
        "AXIMEM_TEST_QDRANT_URL": qdrant_url, "AXIMEM_TEST_QDRANT_API_KEY": "good-key", "AXIMEM_CI_GPU_WAIT_SECONDS": "0",
    }

    assert preflight.main(environment) == 0
    assert "Qdrant answers 200 and the GPU has room" in capsys.readouterr().out
    assert preflight.main({**environment, "AXIMEM_TEST_QDRANT_API_KEY": "nope"}) == 1
    assert "refuses the key" in capsys.readouterr().err
