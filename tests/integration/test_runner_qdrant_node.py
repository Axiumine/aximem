# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The throwaway Qdrant node of a job on the runner (``scripts/runner/qdrant_node.py``), with a fake binary that really serves.

The real binary is a pinned release of 35 MB; these tests give the module a small program that listens where the node is told
to listen and answers like the node does (200 with the key, 401 without), so that start, export and stop run for real.
"""

import hashlib
import io
import os
import re
import sys
import tarfile
from pathlib import Path
from typing import ClassVar

import pytest

from scripts.runner import qdrant_node

FAKE_NODE = f"""#!{sys.executable}
import http.server, os, sys

KEY = os.environ["QDRANT__SERVICE__API_KEY"]
if os.environ.get("FAKE_NODE_DIES"):
    sys.exit("the fake node dies: its settings are wrong")


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.headers.get("api-key") == KEY else 401)
        self.end_headers()

    def log_message(self, *_):
        return


http.server.HTTPServer((os.environ["QDRANT__SERVICE__HOST"], int(os.environ["QDRANT__SERVICE__HTTP_PORT"])), Handler).serve_forever()
"""


def archive_of(program: str, owner: int = 1001) -> bytes:
    """A tar.gz that holds ``program`` as ``qdrant``, owned by a user that this machine does not know."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        member = tarfile.TarInfo(qdrant_node.BINARY)
        data = program.encode()
        member.size, member.mode, member.uid, member.gid = len(data), 0o755, owner, owner
        tar.addfile(member, io.BytesIO(data))
    return buffer.getvalue()


@pytest.fixture(name="job")
def fixture_job(tmp_path, monkeypatch):
    """A job's environment: its temporary directory, its environment file, and a runner key that must not reach the node."""
    github_env = tmp_path / "github_env"
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path / "temp"))
    monkeypatch.setenv("GITHUB_ENV", str(github_env))
    monkeypatch.setenv("AXIMEM_TEST_QDRANT_API_KEY", "the-key-of-the-lan-cluster")
    monkeypatch.delenv("FAKE_NODE_DIES", raising=False)
    (tmp_path / "temp").mkdir()
    return github_env


def serve_archive(monkeypatch, content: bytes):
    """Make the download of the module write ``content`` and skip the network."""
    def download(_url, target, _sha256):
        target.write_bytes(content)

    monkeypatch.setattr(qdrant_node, "download", download)


def test_the_node_gets_its_own_settings_and_nothing_of_the_environment_of_the_job(tmp_path, monkeypatch):
    monkeypatch.setenv("AXIMEM_TEST_QDRANT_API_KEY", "the-key-of-the-lan-cluster")
    monkeypatch.setenv("RUNNER_TRACKING_ID", "github_1234")

    environment = qdrant_node.node_environment(tmp_path, 6333, 6334, "node-key")

    assert environment["QDRANT__SERVICE__HOST"] == "127.0.0.1"
    assert environment["QDRANT__SERVICE__API_KEY"] == "node-key"
    assert environment["RUNNER_TRACKING_ID"] == "github_1234"  # the runner ends the node with the job
    assert environment["QDRANT__STORAGE__STORAGE_PATH"] == str(tmp_path / "storage")
    assert "the-key-of-the-lan-cluster" not in " ".join(environment.values())
    assert not [name for name in environment if name.startswith("AXIMEM_")]


def test_the_data_of_the_node_is_in_memory_when_it_can_be_and_beside_the_node_when_it_cannot(tmp_path, monkeypatch, capsys):
    memory = tmp_path / "shm"
    memory.mkdir()
    monkeypatch.setattr(qdrant_node, "MEMORY_DISK", memory)

    data = qdrant_node.data_directory(tmp_path / "node")

    assert data.parent == memory
    assert data.stat().st_mode & 0o777 == 0o700
    monkeypatch.setattr(qdrant_node, "MEMORY_DISK", tmp_path / "no-such-directory")
    assert qdrant_node.data_directory(tmp_path / "node") == tmp_path / "node"
    assert "much slower" in capsys.readouterr().out


def test_the_binary_is_unpacked_without_the_owner_that_the_archive_names(tmp_path):
    archive = tmp_path / "q.tgz"
    archive.write_bytes(archive_of("#!/bin/sh\n", owner=1001))

    binary = qdrant_node.unpack(archive, tmp_path)

    assert binary == tmp_path / "qdrant"
    assert binary.stat().st_uid == os.getuid()  # the 'data' filter sets no owner: a tar that chowns fails in the job's namespace
    assert binary.stat().st_mode & 0o777 == 0o700


def test_an_archive_with_no_binary_is_refused_with_the_cause(tmp_path, monkeypatch, job, capsys):
    del job
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        tar.addfile(tarfile.TarInfo("something-else"), io.BytesIO())
    serve_archive(monkeypatch, buffer.getvalue())

    assert qdrant_node.start() == 1
    assert "cannot get the Qdrant" in capsys.readouterr().err


class FakeConnection:
    """The few calls of ``http.client.HTTPSConnection`` that the download makes, over a script of answers."""

    answers: ClassVar[list[tuple[int, dict[str, str], bytes]]] = []
    requested: ClassVar[list[str]] = []

    def __init__(self, host, port=None, **_):
        self.host = host

    def request(self, _method, path, headers=None):
        del headers
        self.requested.append(f"{self.host}{path}")

    def getresponse(self):
        status, headers, body = self.answers.pop(0)
        stream = io.BytesIO(body)
        stream.status = status  # type: ignore[attr-defined]
        stream.getheader = headers.get  # type: ignore[attr-defined]
        return stream

    def close(self):
        return


def test_the_download_follows_a_redirect_and_checks_the_digest(tmp_path, monkeypatch):
    body = b"the archive"
    monkeypatch.setattr(qdrant_node.http.client, "HTTPSConnection", FakeConnection)
    FakeConnection.requested = []
    FakeConnection.answers = [(302, {"Location": "https://objects.example/asset?sig=1"}, b""), (200, {}, body)]
    target = tmp_path / "a.tgz"

    qdrant_node.download("https://github.com/qdrant/qdrant/releases/x.tgz", target, hashlib.sha256(body).hexdigest())

    assert target.read_bytes() == body
    assert FakeConnection.requested == ["github.com/qdrant/qdrant/releases/x.tgz", "objects.example/asset?sig=1"]


def test_a_download_with_another_digest_or_over_plain_http_is_refused_and_leaves_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr(qdrant_node.http.client, "HTTPSConnection", FakeConnection)
    FakeConnection.answers = [(200, {}, b"not the archive")]
    target = tmp_path / "a.tgz"

    with pytest.raises(RuntimeError, match="not the pinned"):
        qdrant_node.download("https://github.com/x.tgz", target, "0" * 64)
    assert not target.exists()
    with pytest.raises(RuntimeError, match="not an https URL"):
        qdrant_node.download("http://github.com/x.tgz", target, "0" * 64)


@pytest.fixture(name="memory")
def fixture_memory(tmp_path, monkeypatch):
    """A stand-in for /dev/shm that the test can look into."""
    memory = tmp_path / "shm"
    memory.mkdir()
    monkeypatch.setattr(qdrant_node, "MEMORY_DISK", memory)
    return memory


# The module leaves the node running on purpose when ``start`` returns: dropping the handle of a running process is its design.
@pytest.mark.filterwarnings("ignore::ResourceWarning", "ignore::pytest.PytestUnraisableExceptionWarning")
def test_start_runs_the_node_and_hands_the_next_steps_its_url_and_a_masked_key(job, memory, monkeypatch, capsys):
    serve_archive(monkeypatch, archive_of(FAKE_NODE))

    assert qdrant_node.start() == 0

    out = capsys.readouterr().out
    exported = dict(line.split("=", 1) for line in job.read_text().splitlines())
    key = exported[qdrant_node.KEY_NAME]
    assert re.fullmatch(r"http://127\.0\.0\.1:\d+", exported[qdrant_node.URL_NAME])
    assert f"::add-mask::{key}" in out
    assert key not in out.replace(f"::add-mask::{key}", "")  # printed once, to be masked, and nowhere else
    assert "the-key-of-the-lan-cluster" not in job.read_text()
    os.kill(int((qdrant_node.node_directory() / "pid").read_text()), 0)  # it runs
    assert len(list(memory.iterdir())) == 1  # its data directory, in memory
    qdrant_node.stop()


@pytest.mark.filterwarnings("ignore::ResourceWarning", "ignore::pytest.PytestUnraisableExceptionWarning")
def test_stop_ends_the_node_and_removes_its_directory_and_its_data(job, memory, monkeypatch):
    del job
    serve_archive(monkeypatch, archive_of(FAKE_NODE))
    assert qdrant_node.start() == 0
    pid = int((qdrant_node.node_directory() / "pid").read_text())

    assert qdrant_node.stop() == 0

    assert not qdrant_node.node_directory().exists()
    assert not list(memory.iterdir())  # the data of the node is gone with it
    assert qdrant_node.process_gone(pid)


def test_a_node_that_dies_at_start_fails_the_step_with_the_end_of_its_log(job, monkeypatch, capsys):
    monkeypatch.setenv("FAKE_NODE_DIES", "1")
    monkeypatch.setattr(qdrant_node, "node_environment", lambda *a: {**os.environ, "QDRANT__SERVICE__API_KEY": "k"})
    serve_archive(monkeypatch, archive_of(FAKE_NODE))

    assert qdrant_node.start() == 1

    assert "the fake node dies" in capsys.readouterr().err
    assert not job.exists()  # nothing was exported
    assert not qdrant_node.node_directory().exists()


def test_stop_succeeds_when_there_is_no_node(job):
    del job

    assert qdrant_node.stop() == 0


def test_the_pinned_version_is_the_one_of_the_image_of_the_suites():
    support = (Path(__file__).resolve().parents[1] / "qdrant_support.py").read_text(encoding="utf-8")

    assert f"qdrant/qdrant:v{qdrant_node.VERSION}" in support
