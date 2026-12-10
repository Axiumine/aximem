# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The token of the ``qodana`` gate: from Infisical when this machine is set up for it, else from the environment or ``.env``.

Infisical is used for this one secret and for nothing else of the quality gates. A machine that has the connection of an
Infisical machine identity (the ``INFISICAL_*`` settings that the server reads too) asks the folder for ``QODANA_TOKEN`` and
that answer wins. With no ``INFISICAL_*`` setting at all, or when the folder answers and holds no such secret, the token comes
from the process environment, then from the git-ignored ``.env`` as before. A connection that is set but cannot be used (only
part of it, an unreachable server, a refused identity) fails the gate with the cause: it never falls back without saying so.
A worktree has no ``.env`` of its own, so the connection is also looked up in the ``.env`` of the main working tree, and no
token has to be copied into a worktree.

No message of this module holds the token, the client secret or what Infisical answered: the adapter that asks (the one
``app.repositories.infisical_secrets`` module of the server) words its failures from the kind of the failure alone.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from . import core
from .testing import system_ca_bundle

TOKEN_NAME = "QODANA_TOKEN"  # nosec B105  # noqa: S105 - the name of a setting, not a secret
CONNECTION_SETTINGS = (
    "INFISICAL_URL", "INFISICAL_CLIENT_ID", "INFISICAL_CLIENT_SECRET", "INFISICAL_PROJECT_ID", "INFISICAL_ENVIRONMENT",
)
OPTIONAL_SETTINGS = ("INFISICAL_SECRET_PATH", "INFISICAL_TIMEOUT_SECONDS")
DEFAULT_TIMEOUT_SECONDS = 30.0
SOURCE_INFISICAL = "Infisical"
SOURCE_DOTENV = "the environment or .env"


@dataclass(frozen=True)
class QodanaToken:
    """The token (``None`` when there is none), where it came from, and why the gate cannot go on (never secret).

    ``failure`` is set when Infisical is configured and cannot be used; ``notes`` hold what is worth saying when there is no
    token at all (the folder answered and holds none).
    """

    value: str | None
    source: str
    notes: tuple[str, ...]
    failure: str = ""


def main_tree_dotenv() -> Path | None:
    """The ``.env`` of the main working tree of this repository when this is another worktree of it, else ``None``."""
    common = core.git_lines("rev-parse", "--path-format=absolute", "--git-common-dir")
    if not common:
        return None
    candidate = Path(common[0]).parent / ".env"
    return candidate if candidate != core.ROOT / ".env" and candidate.is_file() else None


def connection_settings() -> dict[str, str]:
    """The ``INFISICAL_*`` settings: the process environment, this tree's ``.env``, then the ``.env`` of the main tree."""
    names = (*CONNECTION_SETTINGS, *OPTIONAL_SETTINGS)
    found = core.load_dotenv_values(names)
    main_dotenv = main_tree_dotenv()
    if main_dotenv is not None and len(found) < len(names):
        found = {**core.dotenv_values(main_dotenv, names), **found}
    return found


def _from_infisical(settings: dict[str, str]) -> str | None:
    """The token that Infisical holds, or ``None`` when its folder has none; raises ``SecretsUnavailableError``."""
    from app.repositories.infisical_secrets import InfisicalConnection, read_secrets

    connection = InfisicalConnection(
        url=settings["INFISICAL_URL"],
        client_id=settings["INFISICAL_CLIENT_ID"],
        client_secret=settings["INFISICAL_CLIENT_SECRET"],
        project_id=settings["INFISICAL_PROJECT_ID"],
        environment=settings["INFISICAL_ENVIRONMENT"],
        secret_path=settings.get("INFISICAL_SECRET_PATH", "").strip() or "/",
    )
    try:
        timeout = float(settings.get("INFISICAL_TIMEOUT_SECONDS", "") or DEFAULT_TIMEOUT_SECONDS)
    except ValueError:
        timeout = DEFAULT_TIMEOUT_SECONDS
    with system_certificate_authorities():
        return read_secrets(connection, (TOKEN_NAME,), timeout).get(TOKEN_NAME)


@contextlib.contextmanager
def system_certificate_authorities() -> Iterator[None]:
    """Let the SDK (``requests``) trust the certificate authorities of the machine while Infisical is asked.

    ``requests`` reads the bundle of certifi, and an Infisical server behind a certificate of the owner's own authority (the
    usual case on a LAN) fails the handshake without ``REQUESTS_CA_BUNDLE``. A value that the environment already names is
    kept, and the variable is gone again when the call is over; verification stays on.
    """
    bundle = system_ca_bundle()
    if os.environ.get("REQUESTS_CA_BUNDLE") or not bundle:
        yield
        return
    os.environ["REQUESTS_CA_BUNDLE"] = bundle
    try:
        yield
    finally:
        del os.environ["REQUESTS_CA_BUNDLE"]


def qodana_token() -> QodanaToken:
    """The token of the gate: Infisical when it is configured, else the environment or ``.env``.

    A connection that is set but cannot be used is a failure with its cause, and the environment is not asked then: a
    refused identity must be seen and mended, not hidden by an old token that happens to be in the ``.env``.
    """
    from app.exceptions import SecretsUnavailableError

    settings = connection_settings()
    notes: list[str] = []
    if any(name in settings for name in CONNECTION_SETTINGS):
        missing = [name for name in CONNECTION_SETTINGS if name not in settings]
        if missing:
            return QodanaToken(None, "", (), f"Infisical is only partly configured: set {', '.join(missing)} as well (or none of them)")
        try:
            value = _from_infisical(settings)
        except SecretsUnavailableError as error:
            return QodanaToken(None, "", (), f"{error}")
        if value:
            return QodanaToken(value, SOURCE_INFISICAL, ())
        notes.append(f"Infisical holds no {TOKEN_NAME} in that folder")
    local = core.load_dotenv_values((TOKEN_NAME,)).get(TOKEN_NAME)
    return QodanaToken(local, SOURCE_DOTENV if local else "", tuple(notes))


def missing_message(token: QodanaToken) -> str:
    """What to tell the person when the gate has no token: why Infisical failed, or where to put the token."""
    if token.failure:
        return (
            f"{token.failure}\n(the {TOKEN_NAME} of the environment or .env is not used while Infisical is configured: "
            "mend the connection or unset the INFISICAL_* settings)"
        )
    first = (
        f"{TOKEN_NAME} is not set: put it in the Infisical folder named by the INFISICAL_* settings, "
        "or in the environment, or in the git-ignored .env"
    )
    return "\n".join([first, *token.notes])


def environment_of(token: QodanaToken) -> dict[str, str]:
    """The environment that the ``qodana`` command gets: the token alone, never a command-line argument."""
    return {TOKEN_NAME: token.value} if token.value else {}

