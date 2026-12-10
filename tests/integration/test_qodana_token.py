# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Where the ``qodana`` gate gets its token: Infisical first, the environment or ``.env`` after it, and never in a message.

The Infisical server is the one of ``tests/infisical_support.py``, reached through the real SDK.
"""
import os
import subprocess  # nosec B404 - git with fixed argument lists, in a repository of the test
import tarfile

import pytest

from scripts.quality import core, qodana_token, security
from tests.infisical_support import (
    CLIENT_ID,
    CLIENT_SECRET,
    SERVER_TEXT,
    FakeInfisical,
    secret,
)

CONNECTION = ("INFISICAL_URL", "INFISICAL_CLIENT_ID", "INFISICAL_CLIENT_SECRET", "INFISICAL_PROJECT_ID", "INFISICAL_ENVIRONMENT")


@pytest.fixture(autouse=True)
def alone(tmp_path, monkeypatch):
    """A tree of its own with no ``.env``, and an environment that names neither Infisical nor a token."""
    monkeypatch.setattr(core, "ROOT", tmp_path)
    for name in (*CONNECTION, "INFISICAL_SECRET_PATH", "INFISICAL_TIMEOUT_SECONDS", "QODANA_TOKEN"):
        monkeypatch.delenv(name, raising=False)


def connect(monkeypatch, fake: FakeInfisical) -> None:
    for name, value in zip(CONNECTION, (fake.url, CLIENT_ID, CLIENT_SECRET, "project", "dev"), strict=True):
        monkeypatch.setenv(name, value)


def test_infisical_wins_over_the_environment_and_only_the_token_is_asked_for(monkeypatch):
    monkeypatch.setenv("QODANA_TOKEN", "token-of-the-environment")
    with FakeInfisical() as fake:
        fake.secrets = [secret("QODANA_TOKEN", "token-of-infisical"), secret("QDRANT_API_KEY", "another-secret")]
        connect(monkeypatch, fake)

        token = qodana_token.qodana_token()

    assert (token.value, token.source, token.notes) == ("token-of-infisical", "Infisical", ())
    assert qodana_token.environment_of(token) == {"QODANA_TOKEN": "token-of-infisical"}


def test_without_the_connection_the_environment_and_then_the_dotenv_file_give_the_token(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("QODANA_TOKEN='token-of-the-file'\n", encoding="utf-8")

    assert qodana_token.qodana_token() == qodana_token.QodanaToken("token-of-the-file", "the environment or .env", ())
    monkeypatch.setenv("QODANA_TOKEN", "token-of-the-environment")
    assert qodana_token.qodana_token().value == "token-of-the-environment"


def test_a_connection_that_is_only_partly_there_fails_the_gate_and_names_the_gap_without_using_the_environment(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("QODANA_TOKEN=token-of-the-file\n", encoding="utf-8")
    monkeypatch.setenv("INFISICAL_URL", "https://infisical.example")

    token = qodana_token.qodana_token()

    assert token.value is None
    assert "only partly configured" in token.failure
    assert "INFISICAL_CLIENT_ID" in token.failure
    assert "INFISICAL_URL" not in token.failure.split("set ")[1]  # the setting that is there is not asked for
    assert "token-of-the-file" not in qodana_token.missing_message(token)


def test_an_infisical_that_refuses_the_identity_fails_the_gate_with_the_cause_and_never_falls_back(monkeypatch):
    monkeypatch.setenv("QODANA_TOKEN", "token-of-the-environment")
    with FakeInfisical() as fake:
        fake.status = 403
        connect(monkeypatch, fake)

        token = qodana_token.qodana_token()

    assert token.value is None
    assert "does not let the machine identity read the project" in token.failure
    message = qodana_token.missing_message(token)
    assert SERVER_TEXT not in message
    assert CLIENT_SECRET not in message
    assert "token-of-the-environment" not in message
    assert qodana_token.environment_of(token) == {}


def test_an_infisical_that_cannot_be_reached_fails_the_gate_with_the_cause(monkeypatch):
    monkeypatch.setenv("QODANA_TOKEN", "token-of-the-environment")
    with FakeInfisical() as fake:
        connect(monkeypatch, fake)
    # the server is gone: the port answers nothing

    token = qodana_token.qodana_token()

    assert token.value is None
    assert "cannot be reached" in token.failure


@pytest.mark.parametrize("held", [[], [secret("QODANA_TOKEN", "   ")], [secret("OTHER", "value")]], ids=["empty", "blank", "other secret"])
def test_a_folder_without_a_usable_token_falls_back_and_says_so(monkeypatch, held):
    monkeypatch.setenv("QODANA_TOKEN", "token-of-the-environment")
    with FakeInfisical() as fake:
        fake.secrets = held
        connect(monkeypatch, fake)

        token = qodana_token.qodana_token()

    assert token.value == "token-of-the-environment"
    assert token.notes == ("Infisical holds no QODANA_TOKEN in that folder",)


def test_with_no_token_anywhere_the_message_says_where_to_put_it(monkeypatch):
    with FakeInfisical() as fake:
        connect(monkeypatch, fake)

        token = qodana_token.qodana_token()

    assert token.value is None
    assert qodana_token.environment_of(token) == {}
    message = qodana_token.missing_message(token)
    assert "QODANA_TOKEN is not set" in message
    assert "Infisical holds no QODANA_TOKEN in that folder" in message


def test_the_gate_fails_with_the_cause_when_infisical_is_configured_and_unusable(monkeypatch):
    monkeypatch.setattr(security.shutil, "which", lambda _name: "/usr/bin/qodana")
    monkeypatch.setenv("QODANA_TOKEN", "token-of-the-environment")
    with FakeInfisical() as fake:
        fake.status = 401
        connect(monkeypatch, fake)

        ok, message = security.gate_qodana(core.Ctx(stage="pre-push", files=None))

    assert not ok
    assert "refused the client ID and client secret" in message
    assert "token-of-the-environment" not in message


def git(*arguments, cwd):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *arguments], cwd=cwd, check=True, capture_output=True)  # noqa: S603, S607


def test_a_worktree_finds_the_connection_in_the_dotenv_file_of_the_main_tree(tmp_path, monkeypatch):
    main = tmp_path / "main"
    main.mkdir()
    git("init", "-q", cwd=main)
    git("commit", "-q", "--allow-empty", "-m", "start", cwd=main)
    git("worktree", "add", "-q", "-b", "other", str(tmp_path / "other"), cwd=main)
    monkeypatch.setattr(core, "ROOT", tmp_path / "other")
    with FakeInfisical() as fake:
        fake.secrets = [secret("QODANA_TOKEN", "token-of-infisical")]
        lines = [f"{name}={value}" for name, value in zip(CONNECTION, (fake.url, CLIENT_ID, CLIENT_SECRET, "project", "dev"), strict=True)]
        (main / ".env").write_text("\n".join(lines) + "\n", encoding="utf-8")

        token = qodana_token.qodana_token()

    assert token.value == "token-of-infisical"
    assert qodana_token.main_tree_dotenv() == main / ".env"


def test_the_main_tree_has_no_other_dotenv_file_to_look_in(tmp_path, monkeypatch):
    git("init", "-q", cwd=tmp_path)
    (tmp_path / ".env").write_text("X=1\n", encoding="utf-8")
    monkeypatch.setattr(core, "ROOT", tmp_path)

    assert qodana_token.main_tree_dotenv() is None


def test_the_gate_gives_the_token_to_qodana_through_its_environment_and_never_on_a_command_line(monkeypatch):
    seen = {}

    def fake_run(argv, **_):  # the export of HEAD: an empty archive is a source tree with nothing in it
        with tarfile.open(argv[argv.index("-o") + 1], "w"):
            pass
        return 0, ""

    def fake_check(argv, **kwargs):
        seen.update(argv=argv, env=kwargs["env"])
        return True, ""

    monkeypatch.setattr(security.shutil, "which", lambda _name: "/usr/bin/qodana")
    monkeypatch.setattr(security, "run", fake_run)
    monkeypatch.setattr(security, "check", fake_check)
    monkeypatch.setenv("QODANA_TOKEN", "token-of-the-environment")

    assert security.gate_qodana(core.Ctx(stage="pre-push", files=None)) == (True, "")
    assert seen["env"] == {"QODANA_TOKEN": "token-of-the-environment"}
    assert not any("token-of-the-environment" in part for part in seen["argv"])


def test_the_gate_fails_with_the_message_that_names_the_places_when_there_is_no_token(monkeypatch):
    monkeypatch.setattr(security.shutil, "which", lambda _name: "/usr/bin/qodana")

    ok, message = security.gate_qodana(core.Ctx(stage="pre-push", files=None))

    assert not ok
    assert "QODANA_TOKEN is not set" in message
    assert "Infisical" in message


def test_the_sdk_trusts_the_authorities_of_the_machine_only_while_infisical_is_asked(monkeypatch):
    from app.repositories import infisical_secrets

    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)
    monkeypatch.setattr(qodana_token, "system_ca_bundle", lambda: "/etc/ssl/the-bundle.crt")
    seen = []
    monkeypatch.setattr(
        infisical_secrets, "read_secrets", lambda *_: seen.append(os.environ.get("REQUESTS_CA_BUNDLE")) or {"QODANA_TOKEN": "t"},
    )
    for name, value in zip(CONNECTION, ("https://infisical.example", "id", "secret", "project", "dev"), strict=True):
        monkeypatch.setenv(name, value)

    assert qodana_token.qodana_token().value == "t"

    assert seen == ["/etc/ssl/the-bundle.crt"]
    assert "REQUESTS_CA_BUNDLE" not in os.environ
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "/the/bundle/of/the/owner.pem")
    qodana_token.qodana_token()
    assert seen[-1] == "/the/bundle/of/the/owner.pem"  # what the environment names is kept
    assert os.environ["REQUESTS_CA_BUNDLE"] == "/the/bundle/of/the/owner.pem"


def test_a_machine_with_no_bundle_leaves_the_environment_as_it_is(monkeypatch):
    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)
    monkeypatch.setattr(qodana_token, "system_ca_bundle", lambda: "")

    with qodana_token.system_certificate_authorities():
        assert "REQUESTS_CA_BUNDLE" not in os.environ
