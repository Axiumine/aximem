# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Secret settings read from Infisical with its Python SDK, as a machine identity with Universal Auth.

The only module that imports ``infisical_sdk``, and only when it is called, so a server without Infisical never
loads it. No message of this module repeats the URL, a credential, a secret or what the server answered.
"""
import ipaddress
import threading
from collections.abc import Collection
from concurrent.futures import Future, wait
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from app.exceptions import SecretsUnavailableError

_STATUS_CAUSES = {
    401: "refused the client ID and client secret (INFISICAL_CLIENT_ID, INFISICAL_CLIENT_SECRET)",
    403: "does not let the machine identity read the project (INFISICAL_PROJECT_ID): add the identity to the project",
    404: "does not know the project, environment or folder "
         "(INFISICAL_PROJECT_ID, INFISICAL_ENVIRONMENT, INFISICAL_SECRET_PATH)",
}


@dataclass(frozen=True)
class InfisicalConnection:
    url: str
    client_id: str
    client_secret: str = field(repr=False)
    project_id: str
    environment: str
    secret_path: str


def _require_encrypted(url: str) -> None:
    """Refuse a URL that would send the client secret in clear text beyond this machine."""
    try:
        parts = urlsplit(url)
        if parts.scheme == "https" and parts.hostname:
            return
        if parts.scheme == "http" and ipaddress.ip_address(parts.hostname or "").is_loopback:
            return
    except ValueError:
        pass  # not a URL, or a host name where plain HTTP needs a loopback address
    raise SecretsUnavailableError(
        "Infisical is not contacted: INFISICAL_URL must be an https:// URL (http:// only for a loopback address)",
    )


def _fetch(connection: InfisicalConnection, names: Collection[str]) -> dict[str, str]:
    from infisical_sdk import InfisicalSDKClient

    client = InfisicalSDKClient(host=connection.url, cache_ttl=None)
    client.auth.universal_auth.login(client_id=connection.client_id, client_secret=connection.client_secret)
    listed = client.secrets.list_secrets(
        project_id=connection.project_id,
        environment_slug=connection.environment,
        secret_path=connection.secret_path,
    )
    return _usable_values(_wanted(listed, names))


def _wanted(listed: Any, names: Collection[str]) -> dict[str, Any]:
    """The secret of each asked name: the folder itself wins over its imports, a later import over an earlier one."""
    from infisical_sdk import BaseSecret

    # SDK 1.4.1 leaves the secrets of an import as the plain objects of the answer
    imports = [[BaseSecret.from_dict(raw) for raw in imported.secrets] for imported in listed.imports]
    held: dict[str, Any] = {}
    for group in [*imports, listed.secrets]:
        held.update({secret.secretKey: secret for secret in group if secret.secretKey in names})
    return held


def _usable_values(held: dict[str, Any]) -> dict[str, str]:
    """The values that are not blank; a value the identity may not read is a refusal, never taken for the value."""
    hidden = sorted(name for name, secret in held.items() if secret.secretValueHidden)
    if hidden:
        raise SecretsUnavailableError(
            f"Infisical hides the value of {', '.join(hidden)} from the machine identity: let it read secret values",
        )
    return {name: str(secret.secretValue) for name, secret in held.items() if str(secret.secretValue).strip()}


def _cause(exc: BaseException) -> str:
    """What went wrong, from the kind of the failure alone: the text of the SDK can quote the server's answer."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return _STATUS_CAUSES.get(status, f"answered with status {status}")
    if type(exc).__name__ == "SSLError":
        return (
            "failed the TLS handshake (SSLError): for a private certificate authority set REQUESTS_CA_BUNDLE "
            "in the process environment"
        )
    if isinstance(exc, OSError):
        return f"cannot be reached ({type(exc).__name__})"
    return f"gave an answer that cannot be used ({type(exc).__name__})"


def read_secrets(connection: InfisicalConnection, names: Collection[str], timeout_seconds: float) -> dict[str, str]:
    """``{name: value}`` of those ``names`` that the folder holds with a value that is not blank.

    Raises ``SecretsUnavailableError`` when Infisical cannot answer within ``timeout_seconds``. The SDK sets no
    timeout on its requests, so they run in a daemon thread that is left behind when the time is up.
    """
    _require_encrypted(connection.url)
    answer: Future[dict[str, str]] = Future()

    def ask() -> None:
        try:
            answer.set_result(_fetch(connection, names))
        except Exception as exc:  # noqa: BLE001 - handed to the waiting thread
            answer.set_exception(exc)

    threading.Thread(target=ask, daemon=True, name="infisical").start()
    if not wait([answer], timeout=timeout_seconds).done:
        raise SecretsUnavailableError(f"Infisical did not answer within {timeout_seconds:g} seconds")
    failure = answer.exception()
    if failure is None:
        return answer.result()
    if isinstance(failure, SecretsUnavailableError):
        raise failure
    raise SecretsUnavailableError(f"Infisical {_cause(failure)}")
