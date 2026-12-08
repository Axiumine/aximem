# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Secret settings from Infisical: the real SDK against a loopback server that stands in for the instance."""
import argparse
import asyncio
import hashlib
import json
import logging
import threading

import infisical_sdk
import infisical_sdk.infisical_requests
import pytest
from pydantic import SecretStr

import main
from app import bootstrap
from app.config.settings import SECRET_SETTINGS, settings
from app.exceptions import SecretsUnavailableError
from app.middleware.static_token import StaticTokenVerifier
from app.routes.cli import operator_commands
from tests.infisical_support import (
    ACCESS_TOKEN,
    CLIENT_ID,
    CLIENT_SECRET,
    SERVER_TEXT,
    FakeInfisical,
    secret,
)

CONNECTION_SETTINGS = (
    "INFISICAL_URL", "INFISICAL_CLIENT_ID", "INFISICAL_CLIENT_SECRET", "INFISICAL_PROJECT_ID",
    "INFISICAL_ENVIRONMENT", "INFISICAL_SECRET_PATH", "INFISICAL_TIMEOUT_SECONDS",
)
OLD_HASH = hashlib.sha256(b"old-token").hexdigest()
NEW_HASH = hashlib.sha256(b"new-token").hexdigest()


@pytest.fixture
def infisical(monkeypatch):
    """A fake instance and the settings that name it; every setting it may change is restored afterwards."""
    for name in (*SECRET_SETTINGS, *CONNECTION_SETTINGS):
        monkeypatch.setattr(settings, name, getattr(settings, name))
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    # the SDK sleeps between its retries of a network error
    monkeypatch.setattr(infisical_sdk.infisical_requests.time, "sleep", lambda seconds: None)
    bootstrap._take_infisical_secrets.cache_clear()
    with FakeInfisical() as server:
        settings.INFISICAL_URL = server.url
        settings.INFISICAL_CLIENT_ID = CLIENT_ID
        settings.INFISICAL_CLIENT_SECRET = SecretStr(CLIENT_SECRET)
        settings.INFISICAL_PROJECT_ID = "project-id"
        settings.INFISICAL_ENVIRONMENT = "dev"
        settings.INFISICAL_SECRET_PATH = "/aximem"
        settings.INFISICAL_TIMEOUT_SECONDS = 10.0
        yield server
    bootstrap._take_infisical_secrets.cache_clear()


def _refusal() -> str:
    with pytest.raises(SecretsUnavailableError) as caught:
        bootstrap.load_secrets()
    message = str(caught.value)
    for private in (CLIENT_SECRET, SERVER_TEXT, ACCESS_TOKEN, "127.0.0.1"):
        assert private not in message
    return message


def test_without_the_connection_settings_infisical_is_not_contacted(infisical):
    settings.INFISICAL_URL = settings.INFISICAL_CLIENT_ID = settings.INFISICAL_PROJECT_ID = ""
    settings.INFISICAL_CLIENT_SECRET = SecretStr("")
    settings.QDRANT_API_KEY = SecretStr("from-the-environment")

    assert bootstrap.load_secrets() is False

    assert infisical.logins == []
    assert settings.QDRANT_API_KEY.get_secret_value() == "from-the-environment"


def test_a_value_of_infisical_wins_and_only_secret_settings_are_taken(infisical):
    settings.QDRANT_API_KEY = SecretStr("from-the-environment")
    settings.OPENAI_API_KEY = "from-the-environment"
    settings.AZURE_API_KEY = "kept"
    settings.AUTH_STATIC_TOKEN_HASHES = {"old": OLD_HASH}
    url = settings.QDRANT_URL
    infisical.secrets = [
        secret("QDRANT_API_KEY", "from-infisical"),
        secret("OPENAI_API_KEY", "   "),  # blank: no value, so nothing wins
        secret("AUTH_STATIC_TOKEN_HASHES", json.dumps({"acme": NEW_HASH})),
        secret("QDRANT_URL", "http://elsewhere.invalid"),  # not a secret setting
    ]

    assert bootstrap.load_secrets() is True

    assert settings.QDRANT_API_KEY.get_secret_value() == "from-infisical"
    assert settings.OPENAI_API_KEY == "from-the-environment"
    assert settings.AZURE_API_KEY == "kept"
    assert settings.AUTH_STATIC_TOKEN_HASHES == {"acme": NEW_HASH}  # replaced, not merged
    assert url == settings.QDRANT_URL
    assert infisical.logins == [{"clientId": CLIENT_ID, "clientSecret": CLIENT_SECRET}]
    (listing,) = infisical.listings
    assert (listing["workspaceId"], listing["environment"], listing["secretPath"]) == ("project-id", "dev", "/aximem")
    assert listing["authorization"] == f"Bearer {ACCESS_TOKEN}"


def test_the_folder_wins_over_its_imports_and_a_later_import_over_an_earlier_one(infisical):
    infisical.imports = [
        [secret("QDRANT_API_KEY", "first-import"), secret("OPENAI_API_KEY", "first-import")],
        [secret("QDRANT_API_KEY", "second-import"), secret("OPENAI_API_KEY", "second-import")],
    ]
    infisical.secrets = [secret("OPENAI_API_KEY", "folder")]

    bootstrap.load_secrets()

    assert settings.QDRANT_API_KEY.get_secret_value() == "second-import"
    assert settings.OPENAI_API_KEY == "folder"


def test_the_sdk_keeps_no_copy_of_the_secrets(infisical, monkeypatch):
    clients = []
    construct = infisical_sdk.InfisicalSDKClient.__init__

    def remember(client, *args, **kwargs):
        construct(client, *args, **kwargs)
        clients.append(client)

    monkeypatch.setattr(infisical_sdk.InfisicalSDKClient, "__init__", remember)

    bootstrap.load_secrets()

    assert [client.cache.enabled for client in clients] == [False]


def test_infisical_is_asked_once_and_a_blank_folder_path_means_the_root(infisical):
    settings.INFISICAL_SECRET_PATH = " "

    assert bootstrap.load_secrets() is True
    assert bootstrap.load_secrets() is True

    assert [listing["secretPath"] for listing in infisical.listings] == ["/"]


def test_the_log_names_the_settings_taken_and_never_a_value(infisical, caplog):
    infisical.secrets = [secret("QDRANT_API_KEY", "value-one"), secret("OPENAI_API_KEY", "value-two")]

    with caplog.at_level(logging.INFO, logger="app.bootstrap"):
        bootstrap.load_secrets()

    assert "Settings taken from Infisical: OPENAI_API_KEY, QDRANT_API_KEY" in caplog.text
    assert "value-one" not in caplog.text
    assert "value-two" not in caplog.text


def test_a_folder_without_secret_settings_is_said_so(infisical, caplog):
    with caplog.at_level(logging.WARNING, logger="app.bootstrap"):
        bootstrap.load_secrets()

    assert "holds none of the secret settings" in caplog.text


def test_a_partly_configured_connection_names_what_is_missing(infisical):
    settings.INFISICAL_CLIENT_ID = settings.INFISICAL_ENVIRONMENT = ""

    message = _refusal()

    assert message == "Infisical is only partly configured: set INFISICAL_CLIENT_ID, INFISICAL_ENVIRONMENT as well"
    assert infisical.logins == []


@pytest.mark.parametrize(("status", "cause"), [
    (401, "refused the client ID and client secret"),
    (403, "add the identity to the project"),
    (404, "does not know the project, environment or folder"),
    (500, "answered with status 500"),
])
def test_a_refusal_of_the_server_is_told_by_its_status(infisical, status, cause):
    infisical.status = status

    assert cause in _refusal()


def test_an_answer_that_cannot_be_read_is_refused(infisical):
    infisical.body = b"<html>not Infisical</html>"

    assert _refusal() == "Infisical gave an answer that cannot be used (InfisicalError)"


def test_an_instance_that_does_not_listen_is_refused(infisical):
    with FakeInfisical() as gone:
        url = gone.url
    settings.INFISICAL_URL = url

    assert _refusal() == "Infisical cannot be reached (ConnectionError)"


def test_an_instance_that_does_not_answer_in_time_is_refused(infisical):
    infisical.stall = True
    settings.INFISICAL_TIMEOUT_SECONDS = 0.2

    assert _refusal() == "Infisical did not answer within 0.2 seconds"

    # the request that is left behind must not keep the process alive after the refusal
    (left_behind,) = [thread for thread in threading.enumerate() if thread.name == "infisical"]
    assert left_behind.daemon


def test_a_failed_tls_handshake_points_at_the_certificate_bundle(infisical):
    settings.INFISICAL_URL = infisical.url.replace("http://", "https://")

    assert _refusal() == (
        "Infisical failed the TLS handshake (SSLError): for a private certificate authority set REQUESTS_CA_BUNDLE "
        "in the process environment"
    )


@pytest.mark.parametrize("url", [
    "http://infisical.example.com", "http://localhost:8080", "ftp://127.0.0.1", "https://", "http://[",
    "infisical.example.com",
])
def test_the_client_secret_is_not_sent_in_clear_text(infisical, url):
    settings.INFISICAL_URL = url

    assert _refusal() == (
        "Infisical is not contacted: INFISICAL_URL must be an https:// URL (http:// only for a loopback address)"
    )
    assert infisical.logins == []


def test_a_value_the_identity_may_not_read_is_refused(infisical):
    infisical.secrets = [
        secret("QDRANT_API_KEY", "<hidden-by-infisical>", hidden=True),
        secret("OPENAI_API_KEY", "<hidden-by-infisical>", hidden=True),
    ]

    assert _refusal() == (
        "Infisical hides the value of OPENAI_API_KEY, QDRANT_API_KEY from the machine identity: let it read secret values"
    )


@pytest.mark.parametrize(("text", "cause"), [
    ("not json at all", "AUTH_STATIC_TOKEN_HASHES is not valid JSON"),
    (json.dumps({"acme": "plain-token-pasted-here"}), "AUTH_STATIC_TOKEN_HASHES values must be"),
])
def test_a_secret_that_does_not_validate_is_named_and_not_repeated(infisical, text, cause):
    infisical.secrets = [secret("AUTH_STATIC_TOKEN_HASHES", text)]

    message = _refusal()

    assert cause in message
    assert text not in message
    assert "plain-token-pasted-here" not in message


def test_a_failure_is_not_remembered(infisical):
    infisical.status = 500
    _refusal()
    infisical.status = 200
    infisical.secrets = [secret("RERANKING_API_KEY", "now-there")]

    bootstrap.load_secrets()

    assert settings.RERANKING_API_KEY == "now-there"


async def test_the_runtime_and_the_commands_refuse_before_they_build_anything(infisical, monkeypatch, capsys):
    infisical.status = 401
    monkeypatch.setattr(bootstrap, "create_qdrant_stack", lambda: pytest.fail("Qdrant was opened without its key"))
    monkeypatch.setattr(bootstrap, "get_embedding_adapter", lambda: pytest.fail("an adapter was built"))

    with pytest.raises(SecretsUnavailableError) as caught:
        await bootstrap.build_runtime()
    assert "refused the client ID" in bootstrap.operator_failure(caught.value)

    assert await operator_commands.check() == 1
    with pytest.raises(SystemExit) as exit_info:
        await main._run_reembed(argparse.Namespace(batch_size=20, dry_run=True))
    assert exit_info.value.code == 1
    errors = capsys.readouterr().err
    assert errors.count("Error: Infisical refused the client ID") == 2


def test_serve_refuses_with_one_line_when_infisical_cannot_answer(infisical, monkeypatch, capsys):
    infisical.status = 403
    monkeypatch.setattr(main, "_run_server", lambda *args: pytest.fail("the server was started"))

    assert main._serve("stdio", "127.0.0.1", 8020) == 1

    assert "Error: Infisical does not let the machine identity read the project" in capsys.readouterr().err


def test_the_auth_provider_is_built_again_with_the_token_hashes_of_infisical(infisical, monkeypatch):
    monkeypatch.setattr(settings, "AUTH_MODE", "static")
    settings.AUTH_STATIC_TOKEN_HASHES = {}
    provider, refusal = main._auth_provider_or_refusal()
    assert provider is None
    monkeypatch.setattr(main.mcp, "auth", provider)
    monkeypatch.setattr(main, "_auth_refusal", refusal)
    infisical.secrets = [secret("AUTH_STATIC_TOKEN_HASHES", json.dumps({"acme": NEW_HASH}))]

    assert main._infisical_refusal() is None

    assert isinstance(main.mcp.auth, StaticTokenVerifier)
    assert main._auth_refusal is None


def test_the_qdrant_key_of_infisical_opens_qdrant_although_the_environment_holds_a_wrong_one(infisical, qdrant_env):
    right = settings.QDRANT_API_KEY.get_secret_value()
    settings.QDRANT_API_KEY = SecretStr("a-wrong-key-from-the-environment")
    infisical.secrets = [secret("QDRANT_API_KEY", right)]

    async def reach() -> None:
        stack = bootstrap.create_qdrant_stack()
        try:
            await stack.schema.ensure()
        finally:
            await stack.close()

    bootstrap.load_secrets()

    asyncio.run(reach())
