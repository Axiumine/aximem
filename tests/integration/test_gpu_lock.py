# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The GPU lock: a gate group that loads the GPU models waits for the one before it, whoever started it.

The holder in these tests is another process (a lock is held per open file description, and the lock of a gate is held by a
whole process), so what is proved is what two worktrees see.
"""
import errno
import fcntl
import os
import subprocess  # nosec B404 - starts the python of this environment with a fixed script
import sys
import threading
import time
from contextlib import contextmanager

import pytest

from scripts.quality import cli, gpu_lock
from scripts.quality.core import Result

HOLDER = """
import fcntl, os, sys
fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o666)
fcntl.flock(fd, fcntl.LOCK_EX)
os.pwrite(fd, b"pid 4242 10:00:00 pre-push tests", 0)
print("held", flush=True)
sys.stdin.read()
"""


@pytest.fixture(name="lock_file")
def _lock_file(tmp_path, monkeypatch):
    path = tmp_path / "gpu.lock"
    monkeypatch.setenv(gpu_lock.LOCK_ENV, str(path))
    monkeypatch.delenv(gpu_lock.HELD_ENV, raising=False)
    monkeypatch.setattr(gpu_lock, "POLL_SECONDS", 0.01)
    return path


@contextmanager
def another_gate_holds(path):
    """A process that holds the lock until the block ends, as the gate of another worktree does."""
    holder = subprocess.Popen(  # nosec B603  # noqa: S603 - the python of this environment, a fixed script and a path of the test
        [sys.executable, "-I", "-c", HOLDER, str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "held"
        yield
    finally:
        holder.stdin.close()
        holder.wait(timeout=30)
        holder.stdout.close()


def can_lock_now(path) -> bool:
    fd = os.open(path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    finally:
        os.close(fd)
    return True


def test_a_free_lock_is_taken_for_the_body_and_released_after_it(lock_file):
    said = []

    with gpu_lock.gpu_lock("pre-push tests", said.append):
        held_text = lock_file.read_text(encoding="utf-8")
        held_flag = os.environ.get(gpu_lock.HELD_ENV)
        free_inside = can_lock_now(lock_file)

    assert said == []
    assert held_text.startswith(f"pid {os.getpid()} ")
    assert held_text.endswith(" pre-push tests")
    assert held_flag == "1"
    assert not free_inside
    assert gpu_lock.HELD_ENV not in os.environ
    assert lock_file.read_text(encoding="utf-8") == ""
    assert can_lock_now(lock_file)


def test_a_gate_waits_for_the_holder_and_says_who_holds_the_lock(lock_file):
    said, entered = [], threading.Event()

    def second_gate():
        with gpu_lock.gpu_lock("e2e", said.append):
            entered.set()

    with another_gate_holds(lock_file):
        waiting = threading.Thread(target=second_gate)
        waiting.start()
        assert not entered.wait(0.5), "the second gate did not wait"
        assert said == ["waiting for the GPU lock (held by pid 4242 10:00:00 pre-push tests)"]
    waiting.join(timeout=30)

    assert entered.is_set()


def test_a_gate_that_keeps_waiting_says_so_again_with_the_minutes(lock_file, monkeypatch):
    monkeypatch.setattr(gpu_lock, "REMINDER_SECONDS", 0.0)
    said, entered = [], threading.Event()

    def second_gate():
        with gpu_lock.gpu_lock("e2e", said.append):
            entered.set()

    with another_gate_holds(lock_file):
        waiting = threading.Thread(target=second_gate)
        waiting.start()
        deadline = time.monotonic() + 10
        while len(said) < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
    waiting.join(timeout=30)

    assert said[0].startswith("waiting for the GPU lock (held by pid 4242")
    assert said[1].startswith("still waiting for the GPU lock after 0 min (held by pid 4242")


def test_what_runs_inside_a_gate_does_not_wait_for_its_own_parent(lock_file, monkeypatch):
    monkeypatch.setenv(gpu_lock.HELD_ENV, "1")

    with gpu_lock.gpu_lock("a command of the gate", pytest.fail):
        pass

    assert not lock_file.exists()
    assert os.environ[gpu_lock.HELD_ENV] == "1"


def test_a_lock_that_cannot_be_opened_is_reported_and_the_gate_runs_without_it(lock_file, monkeypatch):
    monkeypatch.setenv(gpu_lock.LOCK_ENV, str(lock_file.parent))  # a directory: it cannot be opened for writing
    said, ran = [], []

    with gpu_lock.gpu_lock("tests", said.append):
        ran.append(True)

    assert ran == [True]
    assert len(said) == 1
    assert said[0].startswith(f"no GPU lock ({lock_file.parent}: ")
    assert said[0].endswith("; running without it")


def test_the_lock_file_is_open_to_every_local_user_whatever_the_umask(lock_file):
    old = os.umask(0o077)
    try:
        os.close(gpu_lock._open(lock_file))  # pylint: disable=protected-access
    finally:
        os.umask(old)

    assert lock_file.stat().st_mode & 0o777 == 0o666


def test_a_lock_file_that_exists_is_opened_without_asking_to_create_it(lock_file, monkeypatch):
    # A sticky world-writable directory (/dev/shm) refuses O_CREAT on a file of another user (fs.protected_regular)
    lock_file.write_text("", encoding="utf-8")
    flags = []
    real_open = os.open

    def recording_open(path, flag, *args, **kwargs):  # kwargs: the removal of the test directory opens with dir_fd, still patched
        flags.append(flag)
        return real_open(path, flag, *args, **kwargs)

    monkeypatch.setattr(os, "open", recording_open)
    os.close(gpu_lock._open(lock_file))  # pylint: disable=protected-access

    assert flags == [os.O_RDWR]


def test_two_gates_that_make_the_file_at_once_both_end_up_with_it(lock_file, monkeypatch):
    real_open = os.open
    calls = []

    def racing_open(path, flag, *args, **kwargs):
        calls.append(flag & os.O_CREAT)
        if len(calls) == 1:
            raise FileNotFoundError(errno.ENOENT, "gone", str(path))
        if len(calls) == 2:
            real_open(path, os.O_RDWR | os.O_CREAT, 0o666)  # the other gate made it between the two calls
            raise FileExistsError(errno.EEXIST, "exists", str(path))
        return real_open(path, flag, *args, **kwargs)

    monkeypatch.setattr(os, "open", racing_open)
    os.close(gpu_lock._open(lock_file))  # pylint: disable=protected-access

    assert calls == [0, os.O_CREAT, 0]


def test_a_file_that_keeps_vanishing_is_refused_with_the_cause(lock_file, monkeypatch):
    def vanishing_open(path, flag, *args, **kwargs):
        if flag & os.O_CREAT:
            raise FileExistsError(errno.EEXIST, "exists", str(path))
        raise FileNotFoundError(errno.ENOENT, "gone", str(path))

    monkeypatch.setattr(os, "open", vanishing_open)

    with pytest.raises(OSError, match="cannot open") as caught:
        gpu_lock._open(lock_file)  # pylint: disable=protected-access

    assert caught.value.errno == errno.EAGAIN


def test_a_holder_that_cannot_be_read_is_waited_for_without_a_name(lock_file, monkeypatch):
    def unreadable(*_args):
        raise OSError(errno.EIO, "unreadable")

    monkeypatch.setattr(os, "pread", unreadable)
    said, entered = [], threading.Event()

    def second_gate():
        with gpu_lock.gpu_lock("e2e", said.append):
            entered.set()

    with another_gate_holds(lock_file):
        waiting = threading.Thread(target=second_gate)
        waiting.start()
        assert not entered.wait(0.3)
    waiting.join(timeout=30)

    assert said == ["waiting for the GPU lock"]


def passing(name, _ctx):
    return Result(name=name, status="PASS")


@pytest.fixture(name="locks")
def _locks(monkeypatch):
    taken = []

    @contextmanager
    def recording_lock(what):
        taken.append(what)
        yield

    monkeypatch.setattr(cli, "gpu_lock", recording_lock)
    monkeypatch.setattr(cli, "run_gate", passing)
    return taken


def test_a_group_with_a_gate_that_loads_the_models_takes_the_lock(locks):
    results = cli.run_group(["ruff", "tests-fast", "mutation"], cli.Ctx(stage="pre-push", files=None))

    assert [r.status for r in results] == ["PASS"] * 3
    assert locks == ["pre-push tests-fast, mutation"]


def test_a_group_of_gates_that_never_touch_the_gpu_does_not_wait_for_it(locks):
    cli.run_group(["ruff", "mypy", "coverage"], cli.Ctx(stage="pre-commit", files=None))

    assert locks == []


def test_one_gate_run_by_hand_takes_the_lock_only_when_it_loads_the_models(locks):
    assert cli.run_single("memray", "all", []) == 0
    assert cli.run_single("ruff", "all", []) == 0

    assert locks == ["gate memray"]
