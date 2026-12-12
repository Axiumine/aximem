# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""E2E tests: the throwaway server boots and takes writes whatever the host looks like.

Boots the real `aximem-admin serve` console script as an OS subprocess (the test Qdrant node,
AUTH_MODE=none) from hosts that used to break the harness: a shell or user-config dotenv file
restricting the instance's scopes, and an un-activated venv with a proxy configured for
every non-loopback request. A write tool call (create_memory) is the canary - it needs
the write scopes and a working harness-to-server connection.
"""
import httpx
import pytest

from test_harness.server import ThrowawayAximem, _ephemeral_port

TITLE = "harness-canary"


async def _boot_and_write(run_dir) -> str:
    server = ThrowawayAximem(run_dir=run_dir)
    server.start()
    try:
        created = await server.execute("create_memory", {
            "title": TITLE,
            "content": "Written by the harness canary",
            "context": "Harness canary",
            "keywords": ["harness"],
            "tags": ["e2e"],
            "importance": 5,
        })
        stored = await server.execute("get_memory", {"memory_id": created["id"]})
    finally:
        server.stop()
    return stored["title"]


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    path = tmp_path / "run"
    path.mkdir()
    return path


@pytest.mark.asyncio
async def test_scopes_exported_in_the_shell_do_not_restrict_the_instance(
    run_dir, monkeypatch,
):
    # Arrange: a developer shell with a read-only instance ceiling exported
    monkeypatch.setenv("AXIMEM_SCOPES", "read")

    # Act
    written = await _boot_and_write(run_dir)

    # Assert: create_memory needs a write scope, so the instance is unrestricted
    assert written == TITLE


@pytest.mark.asyncio
async def test_scopes_in_the_user_config_do_not_restrict_the_instance(
    run_dir, tmp_path, monkeypatch,
):
    # Arrange: <config dir>/aximem/.env is read by Settings whatever the cwd;
    # XDG_CONFIG_HOME stands in for ~/.config so the real one is never touched
    config_home = tmp_path / "xdg"
    (config_home / "aximem").mkdir(parents=True)
    (config_home / "aximem" / ".env").write_text("AXIMEM_SCOPES=read\n")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))
    monkeypatch.delenv("AXIMEM_SCOPES", raising=False)

    # Act
    written = await _boot_and_write(run_dir)

    # Assert
    assert written == TITLE


@pytest.mark.asyncio
async def test_boots_and_takes_writes_from_an_unactivated_venv_behind_a_proxy(
    run_dir, monkeypatch,
):
    # Arrange: no venv bin dir on PATH (`.venv/bin/python -m pytest`), and a proxy that
    # cannot serve anything - loopback traffic that went through it would fail
    dead_proxy = f"http://127.0.0.1:{_ephemeral_port()}"
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    for var in ("NO_PROXY", "no_proxy", "ALL_PROXY", "all_proxy",
                "HTTPS_PROXY", "https_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HTTP_PROXY", dead_proxy)
    monkeypatch.setenv("http_proxy", dead_proxy)

    # Act
    written = await _boot_and_write(run_dir)

    # Assert
    assert written == TITLE


@pytest.mark.asyncio
async def test_the_credential_free_server_answers_the_sandbox_container_and_nobody_else(run_dir):
    """The container reaches the host as ``host.docker.internal``; a rebound page's host name is refused."""
    server = ThrowawayAximem(run_dir=run_dir)
    server.start()
    try:
        async with httpx.AsyncClient(base_url=server.url, trust_env=False) as client:
            own = await client.get("/health")
            container = await client.get("/health", headers={"Host": f"host.docker.internal:{server.port}"})
            rebound = await client.get("/health", headers={"Host": f"rebind.evil.example:{server.port}"})
            page = await client.get("/health", headers={"Origin": "https://evil.example"})
    finally:
        server.stop()

    assert [own.status_code, container.status_code] == [200, 200]
    assert rebound.status_code == 421
    assert page.status_code == 403
