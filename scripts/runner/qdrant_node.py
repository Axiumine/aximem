# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""A throwaway Qdrant node for one job of the runner: a pinned release binary, on loopback, with a key of its own.

The suites need a Qdrant node on which they may take snapshots, restore them and stop at any time. A Qdrant cluster behind one
address cannot do that (a snapshot belongs to one node and the address answers from any), and the gates must not touch the
cluster of the maintainer's LAN anyway. A developer machine gets such a node from Docker; the runner has no Docker and no right
to use it, so a job starts the same version of the server as a plain process of its own and stops it at the end.

The binary is the static (musl) build of the release that ``tests/qdrant_support.py`` pins as an image, downloaded from GitHub
over https, checked against a SHA-256 that is pinned here and unpacked without a single file owner (the job is root of a user
namespace that cannot map owners). The node listens on loopback only, with a random port and a random API key that exist for the
length of the job; the key is masked in the log and never leaves the job's environment file. Its data lives in memory (``/dev/shm``)
as the Docker node of a developer machine does (``--tmpfs``): the suites create and drop a set of collections for every test, and
on a disk the creation of a collection and its payload indexes takes seconds, which made a run 40 times slower (a first run on
the runner took hours instead of minutes). ``start`` writes
``AXIMEM_TEST_QDRANT_URL`` and ``AXIMEM_TEST_QDRANT_API_KEY`` to ``$GITHUB_ENV``, which is how the quality gates learn that "a server
that already runs" is there; ``stop`` ends the process and removes its directory.

It uses the standard library only, because it runs before the environment of the repository is installed:
``python3 -m scripts.runner.qdrant_node start|stop`` from the repository root.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import os
import secrets
import shutil
import signal
import socket
import ssl
import subprocess  # nosec B404 - the pinned binary, started with a fixed argument list
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from scripts.runner import preflight

VERSION = "1.20.3"
ARCHIVE = "qdrant-x86_64-unknown-linux-musl.tar.gz"
# The digest that GitHub shows for the asset of the release (``gh api repos/qdrant/qdrant/releases/tags/v1.20.3``).
SHA256 = "3d0dc4b50492afa37fb4657a605211e86c8e4c9ba53f31161f72ed5c60fc24a2"
URL = f"https://github.com/qdrant/qdrant/releases/download/v{VERSION}/{ARCHIVE}"
BINARY = "qdrant"
REDIRECTS = (301, 302, 303, 307, 308)
MAX_REDIRECTS = 5
HTTP_OK = 200
DOWNLOAD_TIMEOUT_SECONDS = 120
CHUNK_BYTES = 1 << 20
READY_SECONDS = 90
STOP_SECONDS = 15
LOG_TAIL_LINES = 20
URL_NAME = "AXIMEM_TEST_QDRANT_URL"
KEY_NAME = "AXIMEM_TEST_QDRANT_API_KEY"
MEMORY_DISK = Path("/dev/shm")  # nosec B108  # noqa: S108 - a tmpfs that every user may write: the node makes a directory of its own


def node_directory() -> Path:
    """Where the node lives: under the temporary directory of the job, which the runner empties after it."""
    return Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "aximem-qdrant-node"


def download(url: str, target: Path, expected_sha256: str) -> None:
    """Fetch ``url`` over https (following redirects) into ``target`` and fail unless its SHA-256 is ``expected_sha256``."""
    for _ in range(MAX_REDIRECTS):
        parts = urlsplit(url)
        if parts.scheme != "https" or not parts.hostname:
            raise RuntimeError(f"{url!r} is not an https URL")
        path = parts.path + (f"?{parts.query}" if parts.query else "")
        # nosemgrep: python.lang.security.audit.httpsconnection-detected.httpsconnection-detected - verified context, stdlib only
        connection = http.client.HTTPSConnection(
            parts.hostname, parts.port, timeout=DOWNLOAD_TIMEOUT_SECONDS, context=ssl.create_default_context(),
        )
        try:
            connection.request("GET", path, headers={"User-Agent": "aximem-ci"})
            response = connection.getresponse()
            if response.status in REDIRECTS:
                url = urljoin(url, response.getheader("Location") or "")
                continue
            if response.status != HTTP_OK:
                raise RuntimeError(f"{parts.hostname} answered HTTP {response.status} for the Qdrant archive")
            digest = hashlib.sha256()
            with target.open("wb") as out:
                while chunk := response.read(CHUNK_BYTES):
                    digest.update(chunk)
                    out.write(chunk)
        finally:
            connection.close()
        if digest.hexdigest() != expected_sha256:
            target.unlink(missing_ok=True)
            raise RuntimeError(f"the Qdrant archive has SHA-256 {digest.hexdigest()}, not the pinned {expected_sha256}")
        return
    raise RuntimeError(f"more than {MAX_REDIRECTS} redirects while fetching the Qdrant archive")


def unpack(archive: Path, directory: Path) -> Path:
    """The binary of the archive, written into ``directory`` with the owner of this process (the ``data`` filter sets none)."""
    with tarfile.open(archive) as tar:
        tar.extract(tar.getmember(BINARY), path=directory, filter="data")
    binary = directory / BINARY
    binary.chmod(0o700)
    return binary


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def data_directory(directory: Path) -> Path:
    """Where the node keeps its data: a directory of its own in memory when ``/dev/shm`` can be written, else beside the node."""
    if MEMORY_DISK.is_dir() and os.access(MEMORY_DISK, os.W_OK):
        return Path(tempfile.mkdtemp(prefix="aximem-qdrant-", dir=MEMORY_DISK))  # mode 0700
    print(f"qdrant_node: {MEMORY_DISK} cannot be written: the node keeps its data on disk, and the suites will be much slower")
    return directory


def node_environment(directory: Path, http_port: int, grpc_port: int, key: str) -> dict[str, str]:
    """The settings of the node, as ``QDRANT__`` variables, and nothing else of the environment of the job."""
    tracked = {"RUNNER_TRACKING_ID": os.environ["RUNNER_TRACKING_ID"]} if "RUNNER_TRACKING_ID" in os.environ else {}
    return {
        **tracked,  # the runner ends every process of a job that carries this variable, a node that a cancelled job left included
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "QDRANT__SERVICE__HOST": "127.0.0.1",
        "QDRANT__SERVICE__HTTP_PORT": str(http_port),
        "QDRANT__SERVICE__GRPC_PORT": str(grpc_port),
        "QDRANT__SERVICE__API_KEY": key,
        "QDRANT__STORAGE__STORAGE_PATH": str(directory / "storage"),  # ``directory`` is where ``data_directory`` said
        "QDRANT__STORAGE__SNAPSHOTS_PATH": str(directory / "snapshots"),
        "QDRANT__TELEMETRY_DISABLED": "true",
        "QDRANT__LOG_LEVEL": "WARN",
    }


def log_tail(directory: Path) -> str:
    log = directory / "qdrant.log"
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines() if log.exists() else []
    return "\n".join(lines[-LOG_TAIL_LINES:])


def wait_until_ready(process: subprocess.Popen[bytes], url: str, key: str, seconds: int) -> bool:
    """True once the node answers 200 on ``/collections`` with the key; False when the process ends or time runs out."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        try:
            if preflight.qdrant_status(url, key, timeout=2) == HTTP_OK:
                return True
        except OSError:
            pass
        time.sleep(0.5)
    return False


def export(url: str, key: str) -> None:
    """Tell the next steps of the job where the node is: the key is masked before it is written anywhere."""
    print(f"::add-mask::{key}")
    github_env = os.environ.get("GITHUB_ENV")
    if not github_env:
        print(f"qdrant_node: GITHUB_ENV is not set; the node is at {url} (the key is not printed)")
        return
    with Path(github_env).open("a", encoding="utf-8") as env_file:
        env_file.write(f"{URL_NAME}={url}\n{KEY_NAME}={key}\n")


def start() -> int:
    directory = node_directory()
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(mode=0o700, parents=True)
    try:
        archive = directory / ARCHIVE
        download(URL, archive, SHA256)
        binary = unpack(archive, directory)
    except (OSError, RuntimeError, tarfile.TarError, KeyError) as error:
        print(f"qdrant_node: cannot get the Qdrant {VERSION} binary: {error}", file=sys.stderr)
        return 1
    archive.unlink()
    http_port, grpc_port, key = free_port(), free_port(), secrets.token_urlsafe(32)
    url = f"http://127.0.0.1:{http_port}"
    data = data_directory(directory)
    (directory / "data").write_text(str(data), encoding="utf-8")  # where stop finds it again
    with (directory / "qdrant.log").open("wb") as log:
        # The node outlives this step on purpose: the next steps use it and ``stop`` ends it, so no ``with`` closes it here.
        process = subprocess.Popen(  # nosec B603  # noqa: S603  # pylint: disable=consider-using-with
            [str(binary)],
            cwd=directory,
            env=node_environment(data, http_port, grpc_port, key),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    (directory / "pid").write_text(str(process.pid), encoding="utf-8")
    if not wait_until_ready(process, url, key, READY_SECONDS):
        print(f"qdrant_node: the node did not answer within {READY_SECONDS} s; its log ends:\n{log_tail(directory)}", file=sys.stderr)
        process.kill()
        process.wait()
        stop()
        return 1
    export(url, key)
    print(f"qdrant_node: Qdrant {VERSION} answers 200 at {url}")
    return 0


def process_gone(pid: int) -> bool:
    """True once ``pid`` no longer runs: it is not there, or it is a zombie that nobody has reaped yet.

    A node that this very process started is its child and is reaped here; one that an earlier step started is an orphan of the
    runner's init, which may leave the zombie as it is.
    """
    try:
        if os.waitpid(pid, os.WNOHANG)[0] == pid:
            return True
    except ChildProcessError:
        pass  # not a child of this process
    try:
        state = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return True
    return state in {"Z", "X"}


def stop() -> int:
    """End the node of this job, if there is one, and remove its directory. It succeeds when there is nothing to end."""
    directory = node_directory()
    pid_file = directory / "pid"
    if pid_file.exists():
        pid = int(pid_file.read_text(encoding="utf-8"))
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + STOP_SECONDS
        while not process_gone(pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        if not process_gone(pid):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
    data_file = directory / "data"
    if data_file.exists():
        data = Path(data_file.read_text(encoding="utf-8"))
        if data != directory and data.parent == MEMORY_DISK:
            shutil.rmtree(data, ignore_errors=True)
    shutil.rmtree(directory, ignore_errors=True)
    print("qdrant_node: stopped")
    return 0


def main(arguments: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if arguments is None else arguments
    if arguments == ["start"]:
        return start()
    if arguments == ["stop"]:
        return stop()
    print("usage: python3 -m scripts.runner.qdrant_node start|stop", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
