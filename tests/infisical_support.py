# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""An Infisical server on loopback that speaks the two endpoints Aximem calls through the real SDK."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Self
from urllib.parse import parse_qs, urlsplit

CLIENT_ID = "machine-identity-client-id"
CLIENT_SECRET = "machine-identity-client-secret-value"  # nosec B105 - a value of the test server only
ACCESS_TOKEN = "short-lived-access-token"  # nosec B105
# What the server puts in an error answer: no message of Aximem may repeat it
SERVER_TEXT = "server-text-that-must-not-be-repeated"


def secret(name: str, value: str, *, hidden: bool = False) -> dict:
    return {
        "id": name, "_id": name, "workspace": "project", "environment": "dev", "version": 1, "type": "shared",
        "secretKey": name, "secretValue": value, "secretComment": "", "createdAt": "", "updatedAt": "",
        "secretValueHidden": hidden,
    }


class FakeInfisical:
    """Set ``secrets``, ``imports``, ``status``, ``body`` or ``stall``; read ``logins`` and ``listings``."""

    def __init__(self) -> None:
        self.secrets: list[dict] = []
        self.imports: list[list[dict]] = []
        self.status = 200
        self.body: bytes | None = None
        self.stall = False
        self.logins: list[dict] = []
        self.listings: list[dict] = []
        self._released = threading.Event()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # keep the test output quiet
                pass

            def _answer(self, payload: dict) -> None:
                if fake.stall:
                    fake._released.wait(30)
                body = fake.body
                if fake.status != 200:
                    payload = {"message": SERVER_TEXT}
                if body is None:
                    body = json.dumps(payload).encode()
                self.send_response(fake.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                fake.logins.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self._answer({"accessToken": ACCESS_TOKEN, "expiresIn": 60, "accessTokenMaxTTL": 60, "tokenType": "Bearer"})

            def do_GET(self) -> None:
                query = {name: values[0] for name, values in parse_qs(urlsplit(self.path).query).items()}
                fake.listings.append({**query, "authorization": self.headers["Authorization"]})
                imports = [{"secretPath": "/shared", "environment": "dev", "secrets": group} for group in fake.imports]
                self._answer({"secrets": fake.secrets, "imports": imports})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.handle_error = lambda *args: None  # a client that gives up (TLS, timeout) is part of the tests
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"

    def __enter__(self) -> Self:
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc_info) -> None:
        self._released.set()
        self._server.shutdown()
        self._server.server_close()
