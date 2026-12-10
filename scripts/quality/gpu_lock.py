# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""One machine-wide lock for the gates that load the GPU models, so two of them never run at once.

Every pytest process of a GPU gate loads the TensorRT embedder and reranker. The preflight of the tests waits for free
GPU memory, but two processes that start at the same moment both find it free and both load: the second runs out of
memory and a gate fails for a reason that is not in the code. A gate group that holds the GPU takes this lock first and a
second one waits for it, whichever worktree, session or runner job it comes from. The lock is an ``flock`` on a file that
every local user can open, so it is gone with the process that holds it, however that ends.

The file is in ``/dev/shm`` by default (``AXIMEM_GPU_LOCK`` names another one). A lock that cannot be opened (a read-only
directory, a hardened service) is reported and the gate runs without it: the lock keeps gates from colliding, and a
gate that is refused for it would be worse than the collision.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path

DEFAULT_LOCK = "/dev/shm/aximem-gpu.lock"  # nosec B108  # noqa: S108 - a lock every local user opens, which is the point
LOCK_ENV = "AXIMEM_GPU_LOCK"
# Set while this process (or the gate that started it) holds the lock: what runs inside must not ask for it again.
HELD_ENV = "AXIMEM_GPU_LOCK_HELD"
# How often a waiting gate says that it still waits
REMINDER_SECONDS = 600.0
POLL_SECONDS = 1.0


def lock_path() -> Path:
    """The lock file: ``AXIMEM_GPU_LOCK`` when it is set, else the default."""
    return Path(os.environ.get(LOCK_ENV) or DEFAULT_LOCK)


def _open(path: Path) -> int:
    """Open the lock file for every user. An existing file is opened without ``O_CREAT``: a sticky, world-writable
    directory (``/dev/shm``) refuses ``O_CREAT`` on a file of another user (``fs.protected_regular``)."""
    for _ in range(3):
        try:
            return os.open(path, os.O_RDWR)
        except FileNotFoundError:
            pass
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o666)
        except FileExistsError:
            continue  # another gate made it first
        with contextlib.suppress(OSError):
            # the umask took the group and others off; every local user has to be able to open it. The file holds a pid and a label.
            os.fchmod(fd, 0o666)  # nosec B103  # nosemgrep: python.lang.security.audit.insecure-file-permissions.insecure-file-permissions
        return fd
    raise OSError(errno.EAGAIN, f"cannot open {path}")


def _holder(fd: int) -> str:
    """What the holder wrote (its pid, its start and what it runs), or an empty string."""
    try:
        return os.pread(fd, 300, 0).decode("utf-8", "replace").strip()
    except OSError:
        return ""


def _say_whose(fd: int, wait: Callable[[str], None], waited: float, first: bool) -> None:
    held_by = _holder(fd)
    suffix = f" (held by {held_by})" if held_by else ""
    wait(f"waiting for the GPU lock{suffix}" if first else f"still waiting for the GPU lock after {waited / 60:.0f} min{suffix}")


def _acquire(fd: int, wait: Callable[[str], None]) -> None:
    started = time.monotonic()
    reminded = started
    first = True
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            now = time.monotonic()
            if first or now - reminded >= REMINDER_SECONDS:
                _say_whose(fd, wait, now - started, first)
                first, reminded = False, now
            time.sleep(POLL_SECONDS)
        else:
            return


@contextlib.contextmanager
def gpu_lock(what: str, wait: Callable[[str], None] = print) -> Iterator[None]:
    """Hold the GPU lock for the body, waiting for whoever holds it. ``what`` says what runs (it is written in the file, so
    a waiting gate can tell the holder). Inside the body ``AXIMEM_GPU_LOCK_HELD`` is set, so a command started from it that
    asks for the lock again does not wait for its own parent."""
    if os.environ.get(HELD_ENV):
        yield
        return
    path = lock_path()
    try:
        fd = _open(path)
    except OSError as error:
        wait(f"no GPU lock ({path}: {error.strerror or error}); running without it")
        yield
        return
    try:
        _acquire(fd, wait)
        with contextlib.suppress(OSError):
            os.ftruncate(fd, 0)
            os.pwrite(fd, f"pid {os.getpid()} {time.strftime('%H:%M:%S')} {what}".encode(), 0)
        os.environ[HELD_ENV] = "1"
        try:
            yield
        finally:
            del os.environ[HELD_ENV]
            with contextlib.suppress(OSError):
                os.ftruncate(fd, 0)
    finally:
        os.close(fd)  # the lock goes with the descriptor
