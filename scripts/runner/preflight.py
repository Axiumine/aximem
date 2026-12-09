# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""What a GPU job checks before it starts the heavy gates: the Qdrant settings, the Qdrant node and free GPU memory.

The runner shares one NVIDIA card with the live Aximem service and with other processes of the PC, and the test suites cannot
run in a card that is full (a TensorRT engine needs about 4.5 GiB per process). This step waits a while for the card to free
up and then fails with the cause, instead of letting a test fail with an out-of-memory error somewhere inside a suite.

It uses the standard library only, because it runs before the environment of the repository is installed, and it never prints
the Qdrant key. ``python3 -m scripts.runner.preflight`` from the repository root.
"""

from __future__ import annotations

import http.client
import os
import ssl
import subprocess  # nosec B404 - nvidia-smi with a fixed argument list
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

HTTP_OK = 200
HTTP_REFUSED_KEY = (401, 403)
GPU_FIELDS = 4
APP_FIELDS = 3
DEFAULT_MIN_FREE_MIB = 6144
DEFAULT_WAIT_SECONDS = 600
POLL_SECONDS = 15
QDRANT_TIMEOUT_SECONDS = 15
GPU_QUERY = "--query-gpu=name,memory.total,memory.free,memory.used"
APPS_QUERY = "--query-compute-apps=pid,process_name,used_memory"
NVIDIA_SMI = "nvidia-smi"


@dataclass(frozen=True)
class Gpu:
    """Memory of the card, in MiB."""

    name: str
    total: int
    free: int
    used: int


def _smi(*arguments: str) -> str:
    result = subprocess.run(  # nosec B603  # noqa: S603 - fixed argument list, no shell
        [NVIDIA_SMI, *arguments, "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if result.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed ({result.returncode}): {(result.stderr or result.stdout).strip()}")
    return result.stdout


def parse_gpu(text: str) -> Gpu:
    """The first card of the output of ``nvidia-smi --query-gpu=name,memory.total,memory.free,memory.used``."""
    line = next((line for line in text.splitlines() if line.strip()), "")
    parts = [part.strip() for part in line.split(",")]
    if len(parts) != GPU_FIELDS:
        raise RuntimeError(f"nvidia-smi printed no GPU line: {text.strip()!r}")
    return Gpu(parts[0], int(parts[1]), int(parts[2]), int(parts[3]))


def read_gpu() -> Gpu:
    return parse_gpu(_smi(GPU_QUERY))


def holders() -> list[str]:
    """The processes that hold GPU memory, as far as this process may see them (a sandbox can hide other users')."""
    try:
        text = _smi(APPS_QUERY)
    except (RuntimeError, OSError, subprocess.TimeoutExpired):
        return []
    return [f"pid {pid} {name} ({used} MiB)" for pid, name, used in (_apps(line) for line in text.splitlines()) if pid]


def _apps(line: str) -> tuple[str, str, str]:
    parts = [part.strip() for part in line.split(",")]
    return (parts[0], parts[1], parts[2]) if len(parts) == APP_FIELDS else ("", "", "")


def wait_for_memory(
    minimum: int,
    wait_seconds: int,
    read: Callable[[], Gpu] = read_gpu,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[bool, Gpu]:
    """Poll the card until ``minimum`` MiB are free or ``wait_seconds`` have passed; the last reading either way."""
    deadline = clock() + wait_seconds
    gpu = read()
    while gpu.free < minimum and clock() < deadline:
        sleep(POLL_SECONDS)
        gpu = read()
    return gpu.free >= minimum, gpu


def qdrant_status(url: str, key: str, timeout: float = QDRANT_TIMEOUT_SECONDS) -> int:
    """The HTTP status of ``GET <url>/collections`` with the key; raises OSError when the node cannot be reached.

    ``http.client`` and not ``urllib``: a URL setting must never be able to name a ``file:`` address.
    """
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise OSError(f"{url!r} is not an http or https URL")
    connection: http.client.HTTPConnection
    if parts.scheme == "https":
        # nosemgrep: python.lang.security.audit.httpsconnection-detected.httpsconnection-detected - verified context, stdlib only
        connection = http.client.HTTPSConnection(parts.hostname, parts.port, timeout=timeout, context=ssl.create_default_context())
    else:
        connection = http.client.HTTPConnection(parts.hostname, parts.port, timeout=timeout)
    try:
        connection.request("GET", parts.path.rstrip("/") + "/collections", headers={"api-key": key})
        return int(connection.getresponse().status)
    except (OSError, http.client.HTTPException) as error:
        raise OSError(str(error)) from error
    finally:
        connection.close()


def check_qdrant(environment: Mapping[str, str]) -> list[str]:
    """The problems with the Qdrant settings and node, empty when the node answers 200 with the key."""
    url = environment.get("AXIMEM_TEST_QDRANT_URL", "")
    key = environment.get("AXIMEM_TEST_QDRANT_API_KEY", "")
    if not url or not key:
        missing = "AXIMEM_TEST_QDRANT_URL or AXIMEM_TEST_QDRANT_API_KEY is not set: /etc/aximem-ci/runner.env is incomplete"
        return [missing]
    try:
        status = qdrant_status(url, key)
    except OSError as error:
        return [f"Qdrant at {url} cannot be reached ({error}): check the egress guard of the runner and the node"]
    if status == HTTP_OK:
        return []
    if status in HTTP_REFUSED_KEY:
        return [f"Qdrant at {url} refuses the key (HTTP {status}): the key in /etc/aximem-ci/runner.env is wrong or rotated"]
    return [f"Qdrant at {url} answered HTTP {status} on /collections, not 200"]


def check_gpu(environment: Mapping[str, str]) -> list[str]:
    """The problems with the card: none when enough memory is free, within the time the job may wait for it."""
    minimum = int(environment.get("AXIMEM_CI_MIN_FREE_VRAM_MIB", DEFAULT_MIN_FREE_MIB))
    wait_seconds = int(environment.get("AXIMEM_CI_GPU_WAIT_SECONDS", DEFAULT_WAIT_SECONDS))
    try:
        enough, gpu = wait_for_memory(minimum, wait_seconds)
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
        return [f"the GPU cannot be read: {error}"]
    print(f"GPU {gpu.name}: {gpu.free} MiB free of {gpu.total} MiB ({gpu.used} MiB used)")
    if enough:
        return []
    held = "; ".join(holders()) or "no process is visible from this sandbox"
    busy = (
        f"the GPU is busy: {gpu.free} MiB free of {gpu.total} MiB, a run needs {minimum} MiB, and it waited {wait_seconds} s. "
        f"Held by: {held}. The live Aximem service (about 2.7 GiB) and other jobs share this card."
    )
    return [busy]


def main(environment: Mapping[str, str] | None = None) -> int:
    environment = os.environ if environment is None else environment
    problems = [*check_qdrant(environment), *check_gpu(environment)]
    for problem in problems:
        print(f"preflight: {problem}", file=sys.stderr)
    if not problems:
        print("preflight: Qdrant answers 200 and the GPU has room")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
